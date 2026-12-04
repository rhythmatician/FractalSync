import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp, readFile, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {ProjectWorkspace, startServer} from './serve.mjs';
import {fingerprint, runProcess} from './project-files.mjs';

async function workspace(t) {
  const directory = await mkdtemp(join(tmpdir(), 'fractalsync-advanced-'));
  const ws = await new ProjectWorkspace(directory).initialize();
  t.after(async () => { ws.close(); await rm(directory, {recursive:true,force:true}); });
  return ws;
}

function source(id) {
  return {id,label:id,port:{kind:'control',semantic:'normalized_level',unit:'normalized_amplitude',bounds:{min:0,max:1}},clock:{kind:'song_seconds'},provenance:{kind:'unknown'}};
}

function route(id, sourceId) {
  return {id,label:id,source_id:sourceId,parameter_id:'camera.zoom',depth:{parameter_id:`${id}.depth`,label:'Depth',unit:'unitless',bounds:{min:-0.9,max:1},authored:{kind:'constant',value:0.4}},bypassed:false};
}

function node(id, time, value, velocity=0, acceleration=0, jerk=0) {
  return {id,time,value,velocity,acceleration,jerk};
}

function scoreSpline(nodes) {
  return {kind:'spline',spline:{time_coordinate:'score_quarter_notes',coordinate:'linear',continuation:'hold',nodes}};
}

function near(actual, expected) {
  assert(Math.abs(actual-expected) <= 1e-11*Math.max(1,Math.abs(expected)), `Expected ${expected}, got ${actual}`);
}

async function addBytes(ws, bytes, name) {
  const path = join(ws.directory,'.tmp','uploaded-audio');
  await writeFile(path,bytes);
  return (await ws.addAsset({path,sha256:await fingerprint(path),byte_length:bytes.length},name)).asset;
}

function addAudioSource(project, asset) {
  project.assets.push(asset);
  project.routing.sources.push(source('low-rms'));
  project.source_bindings.push({source_id:'low-rms',provider:{kind:'audio_rms',asset_id:asset.id,band:'low',low_hz:180,high_hz:1600,rms_window_seconds:0.045,normalization_gain:1}});
  project.routing.routes.push(route('low-rms-zoom','low-rms'));
}

test('HTTP transport and authoring queries return Rust projections and validated drafts without changing the session', async t => {
  const directory = await mkdtemp(join(tmpdir(),'fractalsync-advanced-http-'));
  const {server,origin} = await startServer({directory,port:0});
  t.after(async () => { await new Promise(resolve=>server.close(resolve)); await rm(directory,{recursive:true,force:true}); });
  const session = async () => (await fetch(`${origin}/api/session`)).json();
  const post = async (path,body,status=200) => {
    const response = await fetch(`${origin}${path}`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const result = await response.json();
    assert.equal(response.status,status,JSON.stringify(result));
    return result;
  };
  const initial = await post('/api/new',{title:'Score authoring',duration_seconds:4});
  const position = await post('/api/transport',{revision:initial.revision,time_seconds:1.25});
  assert.deepEqual(position,{seconds:1.25,quarter_notes:2.5,bar:1,beat:3.5,beats_per_bar:4,beat_note:4,quarter_notes_per_minute:120});
  const scorePosition = await post('/api/transport',{revision:initial.revision,quarter_notes:4});
  assert.equal(scorePosition.seconds,2);
  assert.equal(scorePosition.bar,2);
  assert.equal(scorePosition.beat,1);
  const frame = await post('/api/frame',{revision:initial.revision,time_seconds:2});
  assert.deepEqual(frame.musical_position,scorePosition);

  assert.deepEqual(await post('/api/authoring',{revision:initial.revision,authored_id:'camera.zoom',action:'inspect'}),{nodes:[]});
  const draft = await post('/api/authoring',{
    revision:initial.revision,authored_id:'camera.zoom',action:'convert',
    clock:'score_quarter_notes',coordinate:'natural_log',continuation:'hold',id_prefix:'zoom-draft',
  });
  assert.equal(draft.kind,'spline');
  assert.equal(draft.spline.time_coordinate,'score_quarter_notes');
  assert.equal(draft.spline.coordinate,'natural_log');
  assert.deepEqual(draft.spline.nodes.map(n=>[n.id,n.time]),[['zoom-draft.0',0],['zoom-draft.1',8]]);
  const afterDraft = await session();
  assert.equal(afterDraft.revision,initial.revision);
  assert.deepEqual(afterDraft.project,initial.project);
  assert.deepEqual(await post('/api/authoring',{revision:initial.revision,authored_id:'camera.zoom',action:'inspect'}),{nodes:[]});

  const candidate = structuredClone(initial.project);
  candidate.routing.parameters.find(p=>p.id==='camera.zoom').authored = draft;
  const installed = await post('/api/update',{revision:initial.revision,project:candidate});
  const inspected = await post('/api/authoring',{revision:installed.revision,authored_id:'camera.zoom',action:'inspect'});
  assert.deepEqual(inspected.nodes.map(n=>[n.time,n.time_seconds]),[[0,0],[8,4]]);
  inspected.nodes.forEach(n=>near(n.physical_value,1.35));
  const moved = await post('/api/authoring',{
    revision:installed.revision,authored_id:'camera.zoom',action:'move',
    nodes:[{id:'zoom-draft.1',time_seconds:3,physical_value:2}],
  });
  assert.equal(moved.spline.nodes[1].time,6);
  assert.deepEqual(moved.spline.nodes.map(n=>[n.velocity,n.acceleration,n.jerk]),[[0,0,0],[0,0,0]]);
  assert.deepEqual((await session()).project,installed.project);
  assert.equal((await session()).revision,installed.revision);
  assert.equal((await post('/api/authoring',{revision:installed.revision,authored_id:'camera.zoom',action:'inspect'})).nodes[1].time_seconds,4);

  const movedProject = structuredClone(installed.project);
  movedProject.routing.parameters.find(p=>p.id==='camera.zoom').authored = moved;
  const accepted = await post('/api/update',{revision:installed.revision,project:movedProject});
  near((await post('/api/frame',{revision:accepted.revision,time_seconds:3})).parameters['camera.zoom'],2);
  const stale = await post('/api/transport',{revision:installed.revision,time_seconds:2},400);
  assert.match(stale.error,/changed/);
  const rejected = await post('/api/authoring',{
    revision:accepted.revision,authored_id:'camera.zoom',action:'move',
    nodes:[{id:'zoom-draft.1',time_seconds:3,physical_value:-1}],
  },400);
  assert.match(rejected.error,/positive|log/i);
  assert.deepEqual((await session()).project,accepted.project);
  assert.equal((await session()).revision,accepted.revision);
});

test('session registry exposes executable instrument and per-source DSP capability metadata', async t => {
  const ws = await workspace(t);
  const candidate = structuredClone(ws.project);
  addAudioSource(candidate,{id:'unresolved-audio',name:'fixture.wav',media_type:'audio/wav',sha256:'1'.repeat(64),byte_length:16});
  const installed = await ws.update({project:candidate,revision:ws.revision});
  const registry = new Map(installed.registry.map(descriptor=>[descriptor.id,descriptor]));
  assert.equal(registry.size,installed.registry.length);
  assert.equal(registry.size,14);
  assert.equal(registry.get('map.shore_permeability').edit_coordinate,'natural_log');
  assert.equal(registry.get('map.shore_permeability').target.kind,'map_geometry');
  assert.equal(registry.get('map.shore_permeability').rate,'preparation');
  assert.deepEqual([...registry.values()].filter(d=>['instrument','map_geometry'].includes(d.target.kind)).map(d=>d.id),ws.project.routing.parameters.map(p=>p.id));
  const zoom = registry.get('camera.zoom');
  assert.equal(zoom.unit,'zoom_factor');
  assert.equal(zoom.composition,'multiply_one_plus');
  assert.equal(zoom.edit_coordinate,'natural_log');
  assert.equal(zoom.rate,'render_time');
  assert.equal(zoom.target.binding,'camera_zoom');
  assert.deepEqual(zoom.authoring_forms,['constant','septic_envelope','septic_hermite','bezier']);
  assert.equal(registry.get('camera.rotation').unit,'radians');
  assert.equal(registry.get('color.palette_phase').unit,'turns');
  assert.equal(registry.get('camera.center_real').unit,'complex_coordinate');
  assert.equal(registry.has('julia.seed_real'),false);
  assert.equal(registry.has('julia.seed_imag'),false);
  for (const id of ['julia.scale','julia.twist']) {
    assert.equal(registry.get(id).target.kind,'map_projection');
    assert.equal(registry.get(id).automation_eligible,true);
    assert.equal(registry.get(id).modulation_eligible,true);
    assert.deepEqual(registry.get(id).authoring_forms,['constant','map_path']);
    assert.equal(installed.project.routing.parameters.some(p=>p.id===id),false);
  }
  for (const setting of ['low_hz','high_hz']) {
    const descriptor = registry.get(`low-rms.dsp.${setting}`);
    assert.equal(descriptor.unit,'hertz');
    assert.equal(descriptor.rate,'canonical_audio_sample');
    assert.equal(descriptor.automation_eligible,true);
    assert.equal(descriptor.modulation_eligible,false);
    assert.deepEqual(descriptor.target,{kind:'audio_rms',setting});
  }
  const gain = registry.get('low-rms.dsp.normalization_gain');
  assert.equal(gain.unit,'linear_gain');
  assert.equal(gain.rate,'audio_observation');
  assert.equal(gain.automation_eligible,true);
  const window = registry.get('low-rms.dsp.rms_window_seconds');
  assert.equal(window.unit,'seconds');
  assert.equal(window.rate,'preparation');
  assert.equal(window.automation_eligible,false);
  assert.deepEqual(window.authoring_forms,['constant']);
  assert.deepEqual(await ws.query('authoring',{revision:ws.revision,authored_id:gain.id,action:'inspect'}),{nodes:[]});
});

test('v1 files migrate to v7 without resampling legacy curves and save/reopen with their persistent identities', async t => {
  const ws = await workspace(t);
  const legacy = structuredClone(ws.project);
  legacy.version = 1;
  legacy.engine_version = 'fractalsync-project/1';
  legacy.title = 'Legacy song';
  legacy.duration_seconds = 4;
  legacy.instrument = {julia_seed:[-0.8,0.156]};
  delete legacy.transport;
  legacy.routing.version = 1;
  legacy.routing.parameters = legacy.routing.parameters.filter(p=>['camera.zoom','color.brightness'].includes(p.id));
  legacy.routing.parameters.find(p=>p.id==='camera.zoom').authored = {
    kind:'envelope',interpolation:'septic',keys:[{id:'legacy-start',time:0,value:1.25},{id:'legacy-end',time:4,value:3.25}],
  };
  legacy.routing.sources.push(source('legacy-source'));
  legacy.source_bindings.push({source_id:'legacy-source',provider:{kind:'authored',value:{kind:'constant',value:0.25}}});
  legacy.routing.routes.push(route('legacy-route','legacy-source'));
  legacy.markers.push({id:'legacy-cue',label:'Existing cue',time_seconds:1.5});
  legacy.workspace = {selected:{kind:'parameter',id:'camera.zoom'},timeline:{start_seconds:0,end_seconds:4}};
  const originalPath = join(ws.directory,'Legacy original.fractalsync');
  const originalBytes = `${JSON.stringify(legacy,null,2)}\n`;
  await writeFile(originalPath,originalBytes);
  const opened = await ws.openSaved('Legacy original');
  assert.equal(opened.project.version,7);
  assert.equal(opened.project.engine_version,'fractalsync-project/7');
  assert(!opened.project.routing.parameters.some(p=>p.id==='map.shore_permeability'));
  assert.equal(opened.project.instrument.c_path,undefined);
  assert.equal(opened.project.routing.version,2);
  assert.equal(opened.project.id,legacy.id);
  assert.deepEqual(opened.project.routing.parameters.slice(0,2),legacy.routing.parameters);
  assert.deepEqual(opened.project.routing.sources,legacy.routing.sources);
  assert.deepEqual(opened.project.routing.routes,legacy.routing.routes);
  assert.deepEqual(opened.project.markers,legacy.markers);
  assert.deepEqual(opened.project.workspace,legacy.workspace);
  assert.equal(opened.project.transport.version,'project-transport/1');
  assert.equal(opened.project.routing.parameters.find(p=>p.id==='julia.seed_real').authored.value,-0.8);
  assert.equal(opened.project.routing.parameters.find(p=>p.id==='julia.seed_imag').authored.value,0.156);
  assert.equal(await readFile(originalPath,'utf8'),originalBytes);
  const frame = await ws.frame({revision:ws.revision,time_seconds:2});
  near(frame.authored['camera.zoom'],2.25);
  near(frame.parameters['camera.zoom'],2.475);
  const migrated = structuredClone(ws.project);
  await ws.save({name:'Migrated',revision:ws.revision});
  assert.deepEqual(JSON.parse(await readFile(join(ws.directory,'Migrated.fractalsync'),'utf8')),migrated);
  await ws.create({title:'Other project',duration_seconds:1});
  await ws.openSaved('Migrated');
  assert.deepEqual(ws.project,migrated);
  assert.deepEqual(await ws.frame({revision:ws.revision,time_seconds:2}),frame);
});

test('unsafe tempo edits reject atomically while zero-jet score boundaries retain deterministic musical positioning', async t => {
  const ws = await workspace(t);
  await ws.create({title:'Tempo boundary',duration_seconds:6});
  const project = structuredClone(ws.project);
  project.routing.parameters.find(p=>p.id==='camera.zoom').authored = scoreSpline([
    node('score-start',0,1),node('score-boundary',4,2,0.1,0.01),node('score-end',8,1.5),
  ]);
  await ws.update({project,revision:ws.revision});
  const before = structuredClone(ws.project), revision = ws.revision;
  const frame = await ws.frame({revision,time_seconds:2});
  const invalid = structuredClone(before);
  invalid.transport.tempo_changes.push({quarter_notes:4,quarter_notes_per_minute:90});
  await assert.rejects(ws.update({project:invalid,revision}),/tempo|zero.derivative|C³/i);
  assert.equal(ws.revision,revision);
  assert.equal(ws.dirty,true);
  assert.deepEqual(ws.project,before);
  assert.deepEqual(await ws.frame({revision,time_seconds:2}),frame);
  const safe = structuredClone(invalid);
  const boundary = safe.routing.parameters.find(p=>p.id==='camera.zoom').authored.spline.nodes[1];
  boundary.velocity = boundary.acceleration = boundary.jerk = 0;
  safe.transport.meter_changes.push({quarter_notes:4,beats_per_bar:7,beat_note:8});
  await ws.update({project:safe,revision});
  const atBoundary = await ws.query('transport',{revision:ws.revision,quarter_notes:4});
  assert.equal(atBoundary.seconds,2);
  assert.deepEqual([atBoundary.bar,atBoundary.beat,atBoundary.beats_per_bar,atBoundary.beat_note],[2,1,7,8]);
  const later = await ws.query('transport',{revision:ws.revision,quarter_notes:8});
  near(later.seconds,14/3);
  const fromSeconds = await ws.query('transport',{revision:ws.revision,time_seconds:later.seconds});
  near(fromSeconds.quarter_notes,8);
  near((await ws.frame({revision:ws.revision,time_seconds:later.seconds})).parameters['camera.zoom'],1.5);
});

test('prepared audio keys include transport, duration and DSP automation while workspace edits retain the analysis', async t => {
  const ws = await workspace(t);
  if (!ws.capabilities.audio_decode) return t.skip('FFmpeg/ffprobe are not installed');
  await ws.create({title:'DSP cache dependencies',duration_seconds:0.5});
  const wav = join(ws.directory,'.tmp','source.wav');
  await runProcess('ffmpeg',['-v','error','-f','lavfi','-i','sine=frequency=90:sample_rate=44100:duration=0.5','-c:a','pcm_s16le','-y',wav]);
  const asset = await addBytes(ws,await readFile(wav),'source.wav');
  const project = structuredClone(ws.project);
  addAudioSource(project,asset);
  project.source_bindings[0].provider.automation = {
    normalization_gain:{bounds:{min:0,max:4},authored:scoreSpline([node('gain-start',0,1),node('gain-end',0.25,2)])},
  };
  await ws.update({project,revision:ws.revision});
  const key = async () => (await ws.query('audio_key',{revision:ws.revision,source_id:'low-rms'})).key;
  let previousKey = await key();
  assert.match(previousKey,/^[a-f0-9]{64}$/);
  assert.equal((await ws.prepare(ws.revision)).sources[0].cache_hit,false);
  const originalFrame = await ws.frame({revision:ws.revision,time_seconds:0.2});
  const workspaceEdit = structuredClone(ws.project);
  workspaceEdit.workspace = {selected:{kind:'source',id:'low-rms'},timeline:{start_seconds:0,end_seconds:0.5},collapsed:['transport']};
  const afterWorkspace = await ws.update({project:workspaceEdit,revision:ws.revision});
  assert.equal(await key(),previousKey);
  assert.equal(afterWorkspace.prepared,true);
  assert.deepEqual((await ws.prepare(ws.revision)).sources,[]);
  assert.deepEqual(await ws.frame({revision:ws.revision,time_seconds:0.2}),originalFrame);

  const dependencyChanges = [
    candidate => { candidate.transport.tempo_changes[0].quarter_notes_per_minute = 90; },
    candidate => { candidate.duration_seconds = 0.75; },
    candidate => { candidate.source_bindings[0].provider.automation.normalization_gain.authored.spline.nodes[1].value = 2.5; },
  ];
  for (const change of dependencyChanges) {
    const candidate = structuredClone(ws.project);
    change(candidate);
    const installed = await ws.update({project:candidate,revision:ws.revision});
    const changedKey = await key();
    assert.notEqual(changedKey,previousKey);
    assert.equal(installed.prepared,false);
    await assert.rejects(ws.frame({revision:ws.revision,time_seconds:0.2}),/missing|unavailable|prepared|source/i);
    const prepared = await ws.prepare(ws.revision);
    assert.equal(prepared.sources[0].cache_hit,false);
    assert.equal(prepared.session.prepared,true);
    const frame = await ws.frame({revision:ws.revision,time_seconds:0.2});
    assert(frame.sources['low-rms'].value > 0);
    previousKey = changedKey;
  }
});
