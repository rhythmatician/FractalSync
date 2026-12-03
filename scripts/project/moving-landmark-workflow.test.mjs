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




test('moving atlas extends beyond a fixed chart and retains deterministic seeks', async t=>{
  const ws=await workspace(t);
  const project=structuredClone(ws.project);
  project.routing.sources.push(source('gesture'));
  project.source_bindings.push({source_id:'gesture',provider:{kind:'authored',value:{
    kind:'envelope',interpolation:'septic',keys:[
      {id:'a',time:0,value:0},{id:'b',time:.75,value:0},{id:'c',time:1.5,value:1},{id:'d',time:2.5,value:0},{id:'e',time:4,value:0},
    ],
  }}});
  project.routing.routes.push(twistRoute('gesture',0.1));
  await ws.update({project,revision:ws.revision});
  const candidates=await catalog(ws);
  let selected,draft;
  // This fixture selects a candidate for which the fixed-center sufficient
  // test rejects but the actual path can be continued across moving disks.
  for(const candidate of candidates) {
    try { await latch(ws,candidate.branch); continue; } catch {}
    try { draft=await latch(ws,candidate.branch,{moving_chart:true});selected=candidate;break; } catch {}
  }
  assert(selected && draft,'expected a moving-chart extension of a rejected fixed chart');
  assert.equal(draft.landmark_camera.version,'landmark-camera/3');
  assert.equal(draft.landmark_camera.events[0].target.kind,'moving_inverse');
  assert.equal(draft.landmark_camera.events[0].target.branch.word.bits.length,32);
  assert(draft.atlas_reports[0].charts>1);
  sampled(draft.validation,.25,4);
  await installDraft(ws,draft);
  const mid=await frame(ws,1.5), before=await frame(ws,.75);
  assert.notDeepEqual(mid.camera_tracking.center,before.camera_tracking.center);
  await frame(ws,3.75);
  assert.deepEqual(await frame(ws,1.5),mid);
  const saved=structuredClone(ws.project);
  assert(!Object.hasOwn(saved.landmark_camera,'atlas'));
  await ws.save({name:'Moving landmark',revision:ws.revision});
  await ws.create({title:'Other project',duration_seconds:4});
  await ws.openSaved('Moving landmark');
  assert.deepEqual(ws.project,saved);
  assert.deepEqual(await frame(ws,1.5),mid);
  const perf=JSON.parse(await readFile(await ws.export('performance',{fps:4}),'utf8'));
  assert.deepEqual(perf.frames[6],mid);
  // Change the bound initial parameter; the saved branch must not be
  // silently rebound even if the new c remains near the old one.
  const changed=structuredClone(ws.project);
  changed.source_bindings[0].provider.value.keys[0].value=.01;
  changed.source_bindings[0].provider.value.keys[1].value=.01;
  await ws.update({project:changed,revision:ws.revision});
  await assert.rejects(frame(ws,1.5),/initialization changed|reselect/i);
});

test('moving planned release and mixed named/fixed-chart tracks remain compatible', async t=>{
  const ws=await workspace(t),picked=(await catalog(ws))[0];
  const draft=await latch(ws,picked.branch,{moving_chart:true,release_time_seconds:1.25,release_event_id:'release'});
  assert.equal(draft.atlas_reports.length,1);
  assert.equal(draft.atlas_reports[0].end_seconds,1.5);
  assert.equal(draft.landmark_camera.events[1].target.kind,'fixed');
  await installDraft(ws,draft);
  const before=await frame(ws,1),after=await frame(ws,2);
  assert.deepEqual(before.camera_tracking.center,after.camera_tracking.center);
  assert.equal(after.camera_tracking.reference.kind,'fixed');
  assert.equal((await query(ws,'validate_path',0)).atlas_reports.length,1);
});

test('moving charts use prepared crossover RMS and invalidate on route edits and preparation',async t=>{
  const ws=await workspace(t);
  const sampleRate=12000,pcm=Buffer.alloc(sampleRate*4*4);
  for(let i=0;i<sampleRate*4;i++){
    const time=i/sampleRate;
    pcm.writeFloatLE(time>=1&&time<2?0.8*Math.sin(2*Math.PI*90*time):0,i*4);
  }
  const pcmPath=join(ws.directory,'.tmp','moving-pulse.f32');
  await writeFile(pcmPath,pcm);
  const project=structuredClone(ws.project);
  project.assets.push({id:'recording',name:'pulse.pcm',media_type:'audio/pcm',
    sha256:createHash('sha256').update(pcm).digest('hex'),byte_length:pcm.length});
  project.routing.sources.push(source('low-rms'));
  project.source_bindings.push({source_id:'low-rms',provider:{kind:'audio_rms',asset_id:'recording',
    band:'low',low_hz:180,high_hz:1600,rms_window_seconds:0.045,normalization_gain:1}});
  project.routing.routes.push(twistRoute('low-rms',0.02));
  await ws.update({project,revision:ws.revision});
  const prepare=()=>ws.engine.request({op:'audio',source_id:'low-rms',pcm_path:pcmPath,sample_rate:sampleRate});
  await assert.rejects(query(ws,'candidates',.25,{include_inverse:true,viewport_width:1280,viewport_height:720}),/missing|invalid|prepared|source/i);
  assert((await prepare()).sample_count>100);
  const initial=await frame(ws,.25),peak=await frame(ws,1.5);
  assert.notDeepEqual(complexParameter(initial),complexParameter(peak));
  const chosen=(await catalog(ws))[0];
  const draft=await latch(ws,chosen.branch,{moving_chart:true});
  assert(draft.atlas_reports[0].charts>1);
  await installDraft(ws,draft);
  const before=await frame(ws,.75),moving=await frame(ws,1.5);
  assert.notDeepEqual(moving.camera_tracking.center,before.camera_tracking.center);
  assert.deepEqual(moving.camera_tracking.reference,before.camera_tracking.reference);
  await frame(ws,3.8);
  assert.deepEqual(await frame(ws,1.5),moving);
  await prepare();
  assert.deepEqual(await frame(ws,1.5),moving);
  const edited=structuredClone(ws.project);
  edited.routing.routes[0].depth.authored.value=.01;
  await ws.update({project:edited,revision:ws.revision});
  const changed=await frame(ws,1.5);
  assert.deepEqual(changed.camera_tracking.reference,moving.camera_tracking.reference);
  assert.notDeepEqual(changed.camera_tracking.center,moving.camera_tracking.center);
  assert((await query(ws,'validate_path',0)).atlas_reports.length===1);
});
