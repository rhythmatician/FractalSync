import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdir, mkdtemp, readFile, readdir, rm, stat, symlink, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {randomUUID} from 'node:crypto';
import {ProjectWorkspace, startServer} from './serve.mjs';
import {fingerprint, runProcess} from './project-files.mjs';

async function workspace(t) {
  const directory = await mkdtemp(join(tmpdir(), 'fractalsync-workflow-'));
  const workspace = await new ProjectWorkspace(directory).initialize();
  t.after(async () => { workspace.close(); await rm(directory, {recursive:true,force:true}); });
  return workspace;
}

function source(id) {
  return {id,label:id,port:{kind:'control',semantic:'normalized_level',unit:'normalized_amplitude',bounds:{min:0,max:1}},clock:{kind:'song_seconds'},provenance:{kind:'unknown'}};
}

function route(id, sourceId, depth, bypassed=false) {
  return {id,label:id,source_id:sourceId,parameter_id:'camera.zoom',depth:{parameter_id:`${id}.depth`,label:'Depth',unit:'unitless',bounds:{min:-0.9,max:1},authored:{kind:'constant',value:depth}},bypassed};
}

function authored(project) {
  const candidate = structuredClone(project);
  candidate.duration_seconds = 1;
  candidate.routing.parameters[0].authored = {kind:'envelope',interpolation:'septic',keys:[{id:'zoom-start',time:0,value:1},{id:'zoom-end',time:1,value:2}]};
  candidate.routing.sources.push(source('pulse'));
  candidate.source_bindings.push({source_id:'pulse',provider:{kind:'authored',value:{kind:'constant',value:0.5}}});
  candidate.routing.routes.push(route('pulse-zoom', 'pulse', 0.4), route('zero-route', 'pulse', 0), route('bypassed-route', 'pulse', 0.9, true));
  candidate.markers.push({id:'middle',label:'Middle',time_seconds:0.5});
  candidate.workspace = {pinned:['pulse-zoom.depth'],selection:'zoom-end'};
  return candidate;
}

async function addBytes(workspace, bytes, name='fixture.wav') {
  const path = join(workspace.directory, '.tmp', `upload-${name}`);
  await writeFile(path, bytes);
  return (await workspace.addAsset({path,sha256:await fingerprint(path),byte_length:bytes.length},name)).asset;
}

function corruptStoredMedia(bytes) {
  const corrupted = Buffer.from(bytes);
  let offset = 0;
  while (offset + 30 <= corrupted.length && corrupted.readUInt32LE(offset) === 0x04034b50) {
    const size = corrupted.readUInt32LE(offset + 18);
    const nameLength = corrupted.readUInt16LE(offset + 26);
    const extraLength = corrupted.readUInt16LE(offset + 28);
    const name = corrupted.subarray(offset + 30, offset + 30 + nameLength).toString('utf8');
    const start = offset + 30 + nameLength + extraLength;
    if (name.startsWith('media/') && size) {
      corrupted[start] ^= 0xff;
      return corrupted;
    }
    offset = start + size;
  }
  throw Error('fixture ZIP did not contain stored media');
}

test('new, save, reopen and performance export retain IDs and the Rust evaluation', async t => {
  const ws = await workspace(t);
  await ws.create({title:'Authored song',duration_seconds:1});
  await ws.update({project:authored(ws.project),revision:ws.revision});
  const expected = structuredClone(ws.project);
  const frame = await ws.frame({revision:ws.revision,time_seconds:0.5});
  assert(Math.abs(frame.parameters['camera.zoom'] - 1.8) < 1e-12);
  await ws.save({name:'Authored song',revision:ws.revision});
  assert.equal(ws.dirty, false);
  const saved = JSON.parse(await readFile(join(ws.directory, 'Authored song.fractalsync'), 'utf8'));
  assert.deepEqual(saved, expected);
  const id = ws.project.id;
  await ws.create({title:'Other song',duration_seconds:1});
  assert.notEqual(ws.project.id, id);
  await ws.openSaved('Authored song');
  assert.deepEqual(ws.project, expected);
  assert.deepEqual(await ws.frame({revision:ws.revision,time_seconds:0.5}), frame);
  assert.deepEqual(ws.project.routing.routes.map(r => [r.id,r.depth.authored.value,r.bypassed]), [
    ['pulse-zoom',0.4,false],['zero-route',0,false],['bypassed-route',0.9,true],
  ]);
  const output = await ws.export('performance', {fps:4});
  const performance = JSON.parse(await readFile(output, 'utf8'));
  assert.equal(performance.format, 'fractalsync-performance');
  assert.equal(performance.frames.length, 4);
  assert.deepEqual(performance.frames[2], frame);
  assert.deepEqual(performance.project.workspace, {});
  assert.deepEqual(ws.project.workspace, expected.workspace);
});

test('malformed imports, invalid edits and stale revisions preserve the active document', async t => {
  const ws = await workspace(t);
  await ws.update({project:authored(ws.project),revision:ws.revision});
  const project = structuredClone(ws.project), revision = ws.revision;
  const frame = await ws.frame({revision,time_seconds:0.5});
  for (const bytes of ['{', JSON.stringify({...project,version:999}), JSON.stringify({...project,unknown_field:true})]) {
    const path = join(ws.directory,'.tmp','invalid-project');
    await writeFile(path, bytes);
    await assert.rejects(ws.importFile(path));
    assert.deepEqual(ws.project, project);
    assert.equal(ws.revision, revision);
    assert.equal(ws.dirty, true);
    assert.deepEqual(await ws.frame({revision,time_seconds:0.5}), frame);
  }
  const invalid = structuredClone(project);
  invalid.routing.routes[0].source_id = 'missing';
  await assert.rejects(ws.update({project:invalid,revision}), /dangling/);
  await assert.rejects(ws.update({project,revision:revision - 1}), /changed/);
  assert.deepEqual(ws.project, project);
  assert.deepEqual(await ws.frame({revision,time_seconds:0.5}), frame);
});

test('failed and externally conflicted saves retain dirty state and previous content', async t => {
  const ws = await workspace(t);
  await ws.create({title:'Save failure',duration_seconds:1});
  await ws.save({name:'Song',revision:ws.revision});
  await ws.update({project:authored(ws.project),revision:ws.revision});
  const candidate = structuredClone(ws.project), revision = ws.revision;
  const path = join(ws.directory, 'Song.fractalsync');
  await writeFile(path, 'changed externally');
  await assert.rejects(ws.save({revision}), /changed on disk/);
  assert.equal(await readFile(path,'utf8'), 'changed externally');
  assert.equal(ws.dirty, true);
  assert.deepEqual(ws.project, candidate);
  await mkdir(join(ws.directory, 'Blocked.fractalsync'));
  await assert.rejects(ws.save({name:'Blocked',revision}));
  assert.equal(ws.dirty, true);
  assert.equal(ws.file_name, 'Song.fractalsync');
  await ws.save({name:'Song copy',revision});
  assert.equal(ws.dirty, false);
  assert.deepEqual(JSON.parse(await readFile(join(ws.directory,'Song copy.fractalsync'),'utf8')), candidate);
});

test('cleanup failures report warnings after a successful save or installation', async t => {
  const ws = await workspace(t);
  await ws.create({title:'Committed save',duration_seconds:1});
  const recovery = join(ws.directory,'.recovery.json');
  await rm(recovery);
  await mkdir(recovery);
  await writeFile(join(recovery,'keep'), 'do not erase this directory');
  const saved = await ws.save({name:'Committed',revision:ws.revision});
  assert.equal(saved.dirty,false);
  assert.equal(saved.file_name,'Committed.fractalsync');
  assert.match(saved.warning,/completed.*cleanup failed/i);
  assert.deepEqual(JSON.parse(await readFile(join(ws.directory,saved.file_name),'utf8')),ws.project);
  assert.equal(await readFile(join(recovery,'keep'),'utf8'),'do not erase this directory');

  const archive = await ws.export('portable');
  await ws.importFile(archive);
  await rm(archive);
  await mkdir(archive);
  await writeFile(join(archive,'keep'),'old archive path cannot be removed');
  const replacement = {...ws.project,id:randomUUID(),title:'Installed replacement'};
  const installed = await ws.install(replacement);
  assert.deepEqual(installed.project,replacement);
  assert.equal(installed.dirty,false);
  assert.match(installed.warning,/completed.*cleanup failed/i);
  assert.equal((await ws.frame({revision:ws.revision,time_seconds:0.5})).authored['camera.zoom'],1.35);
  assert.equal(await readFile(join(archive,'keep'),'utf8'),'old archive path cannot be removed');
});

test('asset import refuses a managed media directory pointing outside the project', async t => {
  const ws = await workspace(t);
  const outside = await mkdtemp(join(tmpdir(),'fractalsync-outside-'));
  t.after(() => rm(outside,{recursive:true,force:true}));
  await symlink(outside,join(ws.directory,'media'),process.platform==='win32'?'junction':'dir');
  const path = join(ws.directory,'.tmp','media-upload');
  const bytes = Buffer.from('new audio bytes');
  await writeFile(path,bytes);
  const before = structuredClone(ws.project), revision = ws.revision;
  await assert.rejects(ws.addAsset({path,sha256:await fingerprint(path),byte_length:bytes.length},'audio.wav'),/outside the project/);
  assert.deepEqual(await readdir(outside),[]);
  assert.deepEqual(await readFile(path),bytes);
  assert.deepEqual(ws.project,before);
  assert.equal(ws.revision,revision);
});

test('portable open is lazy and validates media when materialized', async t => {
  const original = await workspace(t);
  await original.update({project:authored(original.project),revision:original.revision});
  const asset = await addBytes(original, Buffer.from('bound media fixture'));
  await original.update({project:{...original.project,assets:[asset]},revision:original.revision});
  const path = await original.export('portable');
  const archiveBytes = await readFile(path);

  const restored = await workspace(t);
  const upload = join(restored.directory,'.tmp','portable-upload');
  await writeFile(upload, archiveBytes);
  await restored.importFile(upload);
  assert.deepEqual(restored.project, original.project);
  assert.equal((await restored.session()).assets[0].status, 'bundled');
  await assert.rejects(stat(join(restored.directory,'media')), {code:'ENOENT'});
  assert.deepEqual(await restored.frame({revision:restored.revision,time_seconds:0.5}), await original.frame({revision:original.revision,time_seconds:0.5}));
  await restored.materialize();
  assert.equal(await fingerprint(join(restored.directory,restored.project.assets[0].location)), asset.sha256);
  await restored.save({name:'Restored',revision:restored.revision});
  await restored.openSaved('Restored');
  assert.equal(restored.project.id, original.project.id);

  const corrupt = await workspace(t);
  const corruptedUpload = join(corrupt.directory,'.tmp','corrupt-portable');
  await writeFile(corruptedUpload, corruptStoredMedia(archiveBytes));
  await corrupt.importFile(corruptedUpload); // Metadata remains usable without reading the media.
  const before = structuredClone(corrupt.project);
  await assert.rejects(corrupt.materialize(), /hash|checksum|CRC|invalid/i);
  assert.deepEqual(corrupt.project, before);
  assert.equal((await corrupt.session()).assets[0].status, 'bundled');
  assert.deepEqual(await readdir(join(corrupt.directory,'media')), []);
});

test('portable export refuses conflicting asset identities at one location', async t => {
  const ws = await workspace(t);
  const asset = await addBytes(ws, Buffer.from('same physical file'));
  const conflicting = {...asset,id:'conflicting-alias',sha256:'b'.repeat(64)};
  await assert.rejects(async () => {
    await ws.update({project:{...ws.project,assets:[asset,conflicting]},revision:ws.revision});
    await ws.export('portable');
  }, /asset|hash|location/i);
});

test('portable export canonicalizes asset locations without a manifest-name collision', async t => {
  const ws = await workspace(t);
  const bytes = Buffer.from('asset bytes at the otherwise reserved manifest name');
  const sourcePath = join(ws.directory,'project.fractalsync');
  await writeFile(sourcePath,bytes);
  const asset = {id:'unusual-media',name:'fixture.wav',media_type:'audio/wav',sha256:await fingerprint(sourcePath),byte_length:bytes.length,location:'project.fractalsync'};
  await ws.update({project:{...ws.project,assets:[asset,{...asset,id:'same-bytes-alias'}]},revision:ws.revision});
  const portable = await ws.export('portable');
  const manifest = await ws.engine.request({op:'read',path:portable});
  assert.deepEqual(manifest.assets.map(a=>a.id),['unusual-media','same-bytes-alias']);
  assert(manifest.assets.every(a=>a.location===`media/${asset.sha256}`));
  assert(ws.project.assets.every(a=>a.location==='project.fractalsync'));
  assert.deepEqual(await readFile(sourcePath),bytes);
  const restored = await workspace(t);
  const upload = join(restored.directory,'.tmp',randomUUID());
  await writeFile(upload,await readFile(portable));
  await restored.importFile(upload);
  await restored.materialize();
  assert.equal(await fingerprint(join(restored.directory,`media/${asset.sha256}`)),asset.sha256);
  assert.deepEqual(restored.project.assets.map(a=>a.id),manifest.assets.map(a=>a.id));
});

test('audio preparation is reusable and export refuses changed source media', async t => {
  const ws = await workspace(t);
  if (!ws.capabilities.audio_decode) return t.skip('FFmpeg/ffprobe are not installed');
  await ws.create({title:'Audio test',duration_seconds:0.5});
  const wav = join(ws.directory,'.tmp','tone.wav');
  await runProcess('ffmpeg',['-v','error','-f','lavfi','-i','sine=frequency=90:sample_rate=44100:duration=0.5','-c:a','pcm_s16le','-y',wav]);
  const asset = await addBytes(ws, await readFile(wav), 'tiny-tone.wav');
  const project = structuredClone(ws.project);
  project.assets.push(asset);
  project.routing.sources.push(source('low-rms'));
  project.source_bindings.push({source_id:'low-rms',provider:{kind:'audio_rms',asset_id:asset.id,band:'low',low_hz:180,high_hz:1600,rms_window_seconds:0.045,normalization_gain:2}});
  project.routing.routes.push(route('audio-zoom','low-rms',0.5));
  await ws.update({project,revision:ws.revision});
  await assert.rejects(ws.frame({revision:ws.revision,time_seconds:0.25}), /missing|unavailable|prepared|source/i);
  const prepared = await ws.prepare(ws.revision);
  assert.equal(prepared.sources[0].cache_hit, false);
  const first = await ws.frame({revision:ws.revision,time_seconds:0.25});
  assert(first.parameters['camera.zoom'] > 1.35);
  await ws.update({project:{...ws.project,title:'Renamed'},revision:ws.revision});
  const reused = await ws.prepare(ws.revision);
  assert.equal(reused.session.prepared, true);
  assert.deepEqual(reused.sources, []); // The title edit retains the installed analysis.
  assert.deepEqual(await ws.frame({revision:ws.revision,time_seconds:0.25}), first);
  await ws.save({name:'Audio',revision:ws.revision});
  await ws.create({title:'Other',duration_seconds:1});
  await ws.openSaved('Audio');
  const cached = await ws.prepare(ws.revision);
  assert.equal(cached.sources[0].cache_hit, true);
  const exported = JSON.parse(await readFile(await ws.export('performance',{fps:4}),'utf8'));
  assert.deepEqual(exported.frames[1], first);
  const assetPath = join(ws.directory,asset.location), bytes = await readFile(assetPath);
  bytes[bytes.length - 1] ^= 0xff;
  await writeFile(assetPath, bytes);
  await assert.rejects(ws.export('performance',{fps:4}), /content mismatch/);
  assert.equal(ws.dirty, false);
});

test('crash recovery retains a lazy portable archive and survives later materialization', async t => {
  const original = await workspace(t);
  if (!original.capabilities.audio_decode) return t.skip('FFmpeg/ffprobe are not installed');
  await original.create({title:'Portable audio',duration_seconds:0.5});
  const wav = join(original.directory,'.tmp','recovery-tone.wav');
  await runProcess('ffmpeg',['-v','error','-f','lavfi','-i','sine=frequency=90:sample_rate=44100:duration=0.5','-c:a','pcm_s16le','-y',wav]);
  const asset = await addBytes(original, await readFile(wav), 'recovery-tone.wav');
  const project = structuredClone(original.project);
  project.assets.push(asset);
  project.routing.sources.push(source('low-rms'));
  project.source_bindings.push({source_id:'low-rms',provider:{kind:'audio_rms',asset_id:asset.id,band:'low',low_hz:180,high_hz:1600,rms_window_seconds:0.045,normalization_gain:2}});
  project.routing.routes.push(route('audio-zoom','low-rms',0.5));
  await original.update({project,revision:original.revision});
  const archive = await original.export('portable');

  const directory = await mkdtemp(join(tmpdir(),'fractalsync-recovery-'));
  let active = await new ProjectWorkspace(directory).initialize();
  t.after(async () => { active.close(); await rm(directory,{recursive:true,force:true}); });
  const upload = join(directory,'.tmp',randomUUID());
  await writeFile(upload, await readFile(archive));
  await active.importFile(upload);
  const edited = structuredClone(active.project);
  edited.title = 'Recovered portable edit';
  edited.routing.parameters[0].authored.value = 1.6;
  await active.update({project:edited,revision:active.revision});
  await assert.rejects(stat(join(directory,'media')), {code:'ENOENT'});

  // Simulate a host restart without a successful explicit Save.
  active.close();
  active = await new ProjectWorkspace(directory).initialize();
  assert.equal((await active.session()).recovery_available,true);
  await active.recover();
  assert.deepEqual(active.project,edited);
  assert.equal(active.dirty,true);
  assert.equal((await active.session()).assets[0].status,'bundled');
  await active.prepare(active.revision);
  const frame = await active.frame({revision:active.revision,time_seconds:0.25});
  assert(frame.parameters['camera.zoom'] > 1.6);
  assert.equal(await fingerprint(join(directory,active.project.assets[0].location)),asset.sha256);
  await assert.rejects(stat(upload),{code:'ENOENT'});

  // The recovery record still refers to the now-consumed archive. Matching
  // materialized bytes must remain resolvable after a second restart.
  active.close();
  active = await new ProjectWorkspace(directory).initialize();
  await active.recover();
  assert.equal(active.project.title,edited.title);
  assert.equal(active.project.id,edited.id);
  const prepared = await active.prepare(active.revision);
  assert.equal(prepared.sources[0].cache_hit,true);
  assert.deepEqual(await active.frame({revision:active.revision,time_seconds:0.25}),frame);
});

test('HTTP rejects cross-origin writes and exposes only supported static paths', async t => {
  const directory = await mkdtemp(join(tmpdir(),'fractalsync-http-'));
  const {server,origin} = await startServer({directory,port:0});
  t.after(async () => { await new Promise(resolve=>server.close(resolve)); await rm(directory,{recursive:true,force:true}); });
  const before = await (await fetch(`${origin}/api/session`)).json();
  const rejected = await fetch(`${origin}/api/new`, {method:'POST',headers:{'Content-Type':'application/json',Origin:'https://unrelated.example'},body:JSON.stringify({title:'Do not install'})});
  assert.equal(rejected.status,400);
  const after = await (await fetch(`${origin}/api/session`)).json();
  assert.deepEqual(after.project,before.project);
  assert.equal(after.revision,before.revision);
  assert.equal((await fetch(`${origin}/runtime-core/src/lib.rs`)).status,404);
});
