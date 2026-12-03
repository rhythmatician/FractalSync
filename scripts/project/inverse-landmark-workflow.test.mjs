import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp, readFile, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
import {ProjectWorkspace} from './serve.mjs';

async function workspace(t) {
  const directory = await mkdtemp(join(tmpdir(), 'fractalsync-inverse-landmark-'));
  const ws = await new ProjectWorkspace(directory).initialize();
  t.after(async () => { ws.close(); await rm(directory, {recursive:true,force:true}); });
  await ws.create({title:'Inverse landmark study', duration_seconds:4});
  return ws;
}

const query = (ws, action, time_seconds, args={}) => ws.query('landmark_authoring', {
  revision:ws.revision, action, time_seconds, ...args,
});
const frame = (ws, time_seconds) => ws.frame({revision:ws.revision, time_seconds});
const complexParameter = f => [f.parameters['julia.seed_real'], f.parameters['julia.seed_imag']];

async function catalog(ws, time_seconds=0.25) {
  const result = await query(ws, 'candidates', time_seconds, {
    include_inverse:true, viewport_width:1280, viewport_height:720,
  });
  assert(result.candidates.some(c => c.landmark.id === 'marked_fixed_point'));
  assert(result.inverse_catalog.candidates.length > 0);
  assert(result.inverse_catalog.candidates.length <= 40);
  return result.inverse_catalog.candidates;
}

const latch = (ws, branch, args={}) => query(ws, 'latch', 0.25, {
  event_id:'inverse-latch', transition_seconds:0.25, inverse_branch:branch, ...args,
});

async function installDraft(ws, draft) {
  const project = structuredClone(ws.project);
  project.landmark_camera = draft.landmark_camera;
  return ws.update({project, revision:ws.revision});
}

function sampled(report, start, end) {
  assert.equal(report.method, 'sampled');
  assert.equal(report.start_seconds, start);
  assert.equal(report.end_seconds, end);
  assert(report.sample_count >= 2);
  assert(report.max_gap_seconds > 0 && report.max_gap_seconds <= 1/120 + 1e-12);
}

function source(id) {
  return {id,label:id,port:{kind:'control',semantic:'normalized_level',unit:'normalized_amplitude',bounds:{min:0,max:1}},clock:{kind:'song_seconds'},provenance:{kind:'unknown'}};
}

function twistRoute(sourceId, depth) {
  return {
    id:'twist-pulse', label:'Twist pulse', source_id:sourceId, parameter_id:'julia.twist',
    depth:{parameter_id:'twist-pulse.depth',label:'Depth',unit:'radians',bounds:{min:-0.2,max:0.2},authored:{kind:'constant',value:depth}},
    bypassed:false,
  };
}

function pathFailure(error) {
  assert.match(error.message, /inverse|landmark/i);
  assert.match(error.message, /disk|guard|repelling|critical/i);
  assert.match(error.message, /(?:at|time).*\d/i, 'A failed trajectory check should identify its failing sample time.');
  return true;
}

test('inverse drafts preserve branch identity through seeking, save/reopen and performance export', async t => {
  const ws = await workspace(t);
  const before = structuredClone(ws.project), revision = ws.revision;
  const picked = (await catalog(ws))[0];
  const draft = await latch(ws, picked.branch);
  sampled(draft.validation, 0.25, 4);
  assert.deepEqual(ws.project, before);
  assert.equal(ws.revision, revision);
  const target = draft.landmark_camera.events[0].target;
  assert.deepEqual(target, {kind:'inverse_branch',branch:picked.branch});
  assert.equal(Object.hasOwn(target, 'position'), false, 'A rounded position is not a saved branch identity.');
  await installDraft(ws, draft);
  assert.deepEqual((await frame(ws, 0.25)).camera_tracking.center, [0,0]);
  const atOne = await frame(ws, 1);
  assert.deepEqual(atOne.camera_tracking.reference, target);
  assert.deepEqual(atOne.camera_tracking.center, picked.position);
  await frame(ws, 3.75);
  await frame(ws, 0);
  assert.deepEqual(await frame(ws, 1), atOne);
  sampled((await query(ws, 'validate_path', 0.25)).validation, 0.25, 4);

  // An independently authored release accepts inverse references and captures
  // the current offset. It does not replace the saved branch with its endpoint.
  const released = await query(ws, 'release', 2, {event_id:'inverse-release',transition_seconds:0.25});
  await installDraft(ws, released);
  assert.deepEqual(ws.project.landmark_camera.events[0].target, target);
  const final = await frame(ws, 3);
  assert.equal(final.camera_tracking.reference.kind, 'fixed');
  assert.deepEqual(final.camera_tracking.center, picked.position);

  const saved = structuredClone(ws.project);
  await ws.save({name:'Inverse landmark',revision:ws.revision});
  const bytes = JSON.parse(await readFile(join(ws.directory,'Inverse landmark.fractalsync'),'utf8'));
  assert.deepEqual(bytes, saved);
  assert.equal(Object.hasOwn(bytes.landmark_camera, 'validation'), false);
  await ws.create({title:'Other',duration_seconds:4});
  await ws.openSaved('Inverse landmark');
  assert.deepEqual(ws.project, saved);
  assert.deepEqual(await frame(ws, 1), atOne);
  assert.deepEqual(await frame(ws, 3), final);
  const performance = JSON.parse(await readFile(await ws.export('performance',{fps:4}), 'utf8'));
  assert.deepEqual(performance.project.landmark_camera, saved.landmark_camera);
  assert.deepEqual(performance.frames[4], atOne);
  assert.deepEqual(performance.frames[12], final);
});

test('a planned inverse release is one nonmutating draft and bounds validation through its transition', async t => {
  const ws = await workspace(t);
  const picked = (await catalog(ws))[0], before = structuredClone(ws.project);
  const draft = await latch(ws, picked.branch, {release_time_seconds:1.25,release_event_id:'planned-release'});
  sampled(draft.validation, 0.25, 1.5);
  assert.deepEqual(ws.project, before);
  assert.deepEqual(draft.landmark_camera.events.map(e => [e.id,e.time_seconds,e.target.kind]), [
    ['inverse-latch',0.25,'inverse_branch'], ['planned-release',1.25,'fixed'],
  ]);
  assert.deepEqual(draft.landmark_camera.events[1].target.offset, picked.position);
  await installDraft(ws, draft);
  assert.equal((await frame(ws, 1.375)).camera_tracking.transitioning, true);
  assert.equal((await frame(ws, 1.5)).camera_tracking.transitioning, false);
  assert.equal((await frame(ws, 3)).camera_tracking.reference.kind, 'fixed');

  const untouched = structuredClone(ws.project), revision = ws.revision;
  await assert.rejects(query(ws, 'latch', 2, {
    event_id:'bad-release',transition_seconds:0.25,inverse_branch:picked.branch,
    release_time_seconds:2.1,release_event_id:'overlapping-release',
  }), /release|overlap|transition/i);
  assert.deepEqual(ws.project, untouched);
  assert.equal(ws.revision, revision);
});

test('inverse authoring rejects ambiguous, malformed and stale candidate identities atomically', async t => {
  const ws = await workspace(t);
  const picked = (await catalog(ws))[0], before = structuredClone(ws.project), revision = ws.revision;
  await assert.rejects(latch(ws, picked.branch, {landmark:'marked_fixed_point'}), /one|both|ambiguous|exclusive/i);
  await assert.rejects(latch(ws, {...picked.branch,word:2**picked.branch.depth}), /word|invalid/i);
  await assert.rejects(latch(ws, {...picked.branch,depth:0}), /depth|invalid/i);
  await assert.rejects(latch(ws, {...picked.branch,anchor:'rehearsal_period_two'}), /anchor|invalid/i);
  const staleOrigin = structuredClone(picked.branch);
  staleOrigin.initial_c[0] += 1e-7;
  await assert.rejects(latch(ws, staleOrigin), /initial|current|resolved|stale|select/i);
  await assert.rejects(query(ws, 'candidates', 0.25, {include_inverse:true,viewport_width:0,viewport_height:720}), /viewport/i);
  await assert.rejects(latch(ws, picked.branch, {release_time_seconds:3.9,release_event_id:'outside-release'}), /release|transition|duration/i);
  assert.deepEqual(ws.project, before);
  assert.equal(ws.revision, revision);
  await ws.update({project:{...ws.project,title:'A newer revision'},revision});
  await assert.rejects(ws.query('landmark_authoring', {
    revision,action:'latch',time_seconds:0.25,event_id:'stale-latch',transition_seconds:0.25,inverse_branch:picked.branch,
  }), /changed.*pending/i);
  assert.equal(ws.project.landmark_camera, undefined);
});

test('trajectory validation rejects an interior Drive excursion even when the interval endpoints agree', async t => {
  const ws = await workspace(t);
  const project = structuredClone(ws.project);
  project.routing.sources.push(source('gesture'));
  project.source_bindings.push({source_id:'gesture',provider:{kind:'authored',value:{
    kind:'envelope',interpolation:'septic',keys:[
      {id:'pulse-start',time:0,value:0}, {id:'pulse-rise',time:0.75,value:0},
      {id:'pulse-peak',time:1.5,value:1}, {id:'pulse-fall',time:2.5,value:0},
      {id:'pulse-end',time:4,value:0},
    ],
  }}});
  project.routing.routes.push(twistRoute('gesture', 0.1));
  await ws.update({project,revision:ws.revision});
  const initial = await frame(ws, 0.25), middle = await frame(ws, 1.5), end = await frame(ws, 4);
  assert.deepEqual(complexParameter(initial), complexParameter(end));
  assert.notDeepEqual(complexParameter(initial), complexParameter(middle));
  const picked = (await catalog(ws))[0], revision = ws.revision;
  await assert.rejects(latch(ws, picked.branch), pathFailure);
  assert.equal(ws.revision, revision);
  assert.equal(ws.project.landmark_camera, undefined);
  assert.deepEqual(await frame(ws, 1.5), middle);
  // A user can schedule the release before that excursion; it remains one
  // atomic draft, so a rejected all-song latch does not strand their workflow.
  const bounded = await latch(ws, picked.branch, {release_time_seconds:0.5,release_event_id:'early-release'});
  sampled(bounded.validation, 0.25, 0.75);
  await installDraft(ws, bounded);
  assert.equal((await frame(ws, 1.5)).camera_tracking.reference.kind, 'fixed');
});

test('inverse checks consume prepared crossover RMS and never substitute the authored baseline', async t => {
  const ws = await workspace(t);
  // Exercise the native decoded-PCM boundary directly. No optional media
  // decoder is needed for this regression, and Rust computes the crossover,
  // RMS reconstruction, source samples and Scale/Twist response.
  const sampleRate = 12000, pcm = Buffer.alloc(sampleRate * 4 * 4);
  for (let i=0; i<sampleRate*4; i++) {
    const time = i/sampleRate;
    pcm.writeFloatLE(time >= 1 && time < 2 ? 0.8*Math.sin(2*Math.PI*90*time) : 0, i*4);
  }
  const pcmPath = join(ws.directory,'.tmp','pulse.f32');
  await writeFile(pcmPath, pcm);
  const project = structuredClone(ws.project);
  project.assets.push({id:'recording',name:'pulse.pcm',media_type:'audio/pcm',
    sha256:createHash('sha256').update(pcm).digest('hex'),byte_length:pcm.length});
  project.routing.sources.push(source('low-rms'));
  project.source_bindings.push({source_id:'low-rms',provider:{kind:'audio_rms',asset_id:'recording',
    band:'low',low_hz:180,high_hz:1600,rms_window_seconds:0.045,normalization_gain:1}});
  project.routing.routes.push(twistRoute('low-rms',0.1));
  await ws.update({project,revision:ws.revision});
  await assert.rejects(query(ws, 'candidates', 0.25, {
    include_inverse:true,viewport_width:1280,viewport_height:720,
  }), /missing|invalid|prepared|source/i);
  const prepared = await ws.engine.request({op:'audio',source_id:'low-rms',pcm_path:pcmPath,sample_rate:sampleRate});
  assert(prepared.sample_count > 100);
  const initial = await frame(ws, 0.25), peak = await frame(ws, 1.5);
  assert.notDeepEqual(complexParameter(initial), complexParameter(peak));
  assert.deepEqual(initial.c_projection.authored, peak.c_projection.authored);
  const atPeak = (await catalog(ws, 1.5))[0];
  assert.deepEqual(atPeak.branch.initial_c, complexParameter(peak));
  assert.notDeepEqual(atPeak.branch.initial_c, peak.c_projection.authored);
  const picked = (await catalog(ws))[0];
  assert.deepEqual(picked.branch.initial_c, complexParameter(initial));
  await assert.rejects(latch(ws, picked.branch), pathFailure);
  assert.equal(ws.project.landmark_camera, undefined);

  // Changing route depth retains the same prepared source recipe. A sufficiently
  // small moving trajectory is accepted and seeks replay the identical branch.
  const gentle = structuredClone(ws.project);
  gentle.routing.routes[0].depth.authored.value = 0.0001;
  await ws.update({project:gentle,revision:ws.revision});
  const chosen = (await catalog(ws))[0], draft = await latch(ws, chosen.branch);
  sampled(draft.validation, 0.25, 4);
  await installDraft(ws, draft);
  const moving = await frame(ws, 1.5), quiet = await frame(ws, 0.75);
  assert.notDeepEqual(moving.camera_tracking.center, quiet.camera_tracking.center);
  assert.deepEqual(moving.camera_tracking.reference, quiet.camera_tracking.reference);
  await frame(ws, 3.5);
  assert.deepEqual(await frame(ws, 1.5), moving);
  sampled((await query(ws, 'validate_path', 0.25)).validation, 0.25, 4);

  const changed = structuredClone(ws.project);
  changed.routing.routes[0].depth.authored.value = 0.1;
  await ws.update({project:changed,revision:ws.revision});
  await assert.rejects(query(ws, 'validate_path', 0.25), pathFailure);
  await assert.rejects(frame(ws, 1.5), /inverse|landmark|repelling|critical/i);
  assert.deepEqual(ws.project.landmark_camera, draft.landmark_camera,
    'A failed recheck preserves identity; it must not silently choose another landmark.');
});
