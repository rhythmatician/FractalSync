import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,rm} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {ProjectWorkspace,startServer} from './serve.mjs';
import {legacyMapFixture} from './legacy-map-fixture.mjs';

const source = id => ({id,label:id,port:{kind:'control',semantic:'normalized_level',unit:'normalized_amplitude',bounds:{min:0,max:1}},clock:{kind:'song_seconds'},provenance:{kind:'unknown'}});
const route = (id,axis,amount) => ({id,label:id,source_id:'gesture',parameter_id:`julia.${axis}`,depth:{parameter_id:`${id}.depth`,label:'Depth',unit:'complex_coordinate',bounds:{min:-.1,max:.1},authored:{kind:'constant',value:amount}},bypassed:false});
const near = (a,b) => assert(Math.abs(a-b)<1e-12,`${a} != ${b}`);

async function workspace(t) {
  const directory = await mkdtemp(join(tmpdir(),'fractalsync-map-'));
  const ws = await new ProjectWorkspace(directory).initialize();
  t.after(async()=>{ws.close();await rm(directory,{recursive:true,force:true});});
  await ws.create({title:'Map study',duration_seconds:4});
  await ws.update({revision:ws.revision,project:legacyMapFixture(ws.project)});
  return ws;
}

async function addPath(ws) {
  const draft = await ws.query('map_authoring',{revision:ws.revision,action:'convert',axis:'real',id_prefix:'path'});
  draft.project.instrument.c_path.nodes[1].c=[-.746,.187];
  draft.project.instrument.c_path.nodes[1].incoming.c=[-.746,.187];
  return ws.update({revision:ws.revision,project:draft.project});
}

test('HTTP Map drafts share nodes, preview actual Rust frames, and preserve the installed revision',async t=>{
  const directory=await mkdtemp(join(tmpdir(),'fractalsync-map-http-'));
  const {server,origin}=await startServer({directory,port:0});
  t.after(async()=>{await new Promise(resolve=>server.close(resolve));await rm(directory,{recursive:true,force:true});});
  const post=async(path,body,status=200)=>{
    const response=await fetch(`${origin}/api/${path}`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const result=await response.json();assert.equal(response.status,status,JSON.stringify(result));return result;
  };
  let session=await post('new',{title:'Shared c',duration_seconds:4});
  session=await post('update',{revision:session.revision,project:legacyMapFixture(session.project)});
  assert.equal((await fetch(`${origin}/editor-map.mjs`)).status,200);
  const heldPreview=await post('map-preview',{revision:session.revision,start_seconds:2,end_seconds:3,points:3,include_image:false});
  assert.equal(heldPreview.samples[0].time_seconds,2);
  assert.equal(heldPreview.samples.at(-1).time_seconds,3);
  const converted=await post('map-authoring',{revision:session.revision,axis:'real',action:'convert',id_prefix:'map'});
  converted.project.instrument.c_path.nodes[1].c=[-.746,.187];
  converted.project.instrument.c_path.nodes[1].incoming.c=[-.746,.187];
  converted.project.routing.sources.push(source('gesture'));
  converted.project.source_bindings.push({source_id:'gesture',provider:{kind:'authored',value:{kind:'constant',value:.5}}});
  converted.project.routing.routes.push(route('a-scale','scale',.02),route('b-turn','turn',-.01));
  session=await post('update',{revision:session.revision,project:converted.project});
  const original=structuredClone(session.project),revision=session.revision;
  const inspected=await post('map-authoring',{revision,axis:'imag',action:'inspect'});
  assert.deepEqual(inspected.nodes.map(n=>n.id),original.instrument.c_path.nodes.map(n=>n.id));
  assert.deepEqual(inspected.nodes.map(n=>n.physical_value),[.186,.187]);
  const moved=await post('map-authoring',{revision,axis:'real',action:'move',nodes:[{id:inspected.nodes[1].id,time_seconds:3.5,physical_value:-.7458}]});
  assert.equal(moved.c_path.nodes[1].c[1],.187);
  assert.equal(moved.c_path.nodes[1].time,3.5);
  const preview=await post('map-preview',{revision,axis:'real',c_path:moved.c_path,selected_node_ids:[inspected.nodes[1].id],start_seconds:0,end_seconds:4,points:9});
  assert.equal(preview.image.rgba.length,320*200*4);
  assert.equal(preview.frames.length,9);
  assert(preview.diagnostics.every(d=>d.endpoint_error<=d.tolerance&&d.dense_output_error<=d.tolerance));
  const still=await (await fetch(`${origin}/api/session`)).json();
  assert.equal(still.revision,revision);assert.deepEqual(still.project,original);
  const repeated=await post('map-preview',{revision,c_path:moved.c_path,selected_node_ids:[inspected.nodes[1].id],viewport:preview.viewport,include_image:false,points:9});
  assert.equal(repeated.image,null);assert.deepEqual(repeated.viewport,preview.viewport);
  assert.deepEqual(repeated.frames,preview.frames);
  session=await post('update',{revision,project:moved.project});
  for (const frame of preview.frames) {
    assert.deepEqual(await post('frame',{revision:session.revision,time_seconds:frame.time_seconds}),frame);
    const projection=frame.c_projection;
    near(projection.contributions[0].lower[0],projection.authored[0]);
    near(projection.contributions.at(-1).upper[1],projection.resolved[1]);
    assert.deepEqual(projection.contributions.map(c=>c.route_id),['a-scale','b-turn']);
  }
  const stale=await post('map-preview',{revision,points:9},400);assert.match(stale.error,/changed/);
  const failed=await post('map-authoring',{revision:session.revision,axis:'real',action:'move',nodes:[{id:inspected.nodes[1].id,time_seconds:3.5,physical_value:9}]},400);
  assert.match(failed.error,/domain|outside/);
  const badViewport=await post('map-preview',{revision:session.revision,include_image:false,viewport:{min_re:0,max_re:0,min_im:-1,max_im:1}},400);
  assert.match(badViewport.error,/positive finite spans/);
  assert.deepEqual((await (await fetch(`${origin}/api/session`)).json()).project,session.project);
});

test('Map save, reopen, portable and performance export retain authority without saved chart layers',async t=>{
  const ws=await workspace(t);await addPath(ws);
  const expected=structuredClone(ws.project);
  const frame=await ws.frame({revision:ws.revision,time_seconds:2});
  await ws.save({revision:ws.revision,name:'Map study'});
  const saved=JSON.parse(await readFile(join(ws.directory,'Map study.fractalsync'),'utf8'));
  assert.deepEqual(saved,expected);
  assert(!JSON.stringify(saved).includes('c_projection'));
  assert.equal(saved.routing.parameters.some(p=>p.id==='julia.seed_real'),false);
  await ws.create({title:'Other',duration_seconds:4});await ws.openSaved('Map study');
  assert.deepEqual(ws.project,expected);
  assert.deepEqual(await ws.frame({revision:ws.revision,time_seconds:2}),frame);
  const performance=JSON.parse(await readFile(await ws.export('performance',{fps:2}),'utf8'));
  assert.deepEqual(performance.frames[4],frame);
  const packed=await ws.export('portable');
  await ws.importFile(packed);
  assert.deepEqual(ws.project.instrument.c_path,expected.instrument.c_path);
  assert.deepEqual(await ws.frame({revision:ws.revision,time_seconds:2}),frame);
});

test('Map clock edits enforce hard-tempo zero jets and invalid candidates never replace a valid path',async t=>{
  const ws=await workspace(t);await addPath(ws);
  let candidate=structuredClone(ws.project);
  candidate.transport.tempo_changes.push({quarter_notes:4,quarter_notes_per_minute:90});
  await ws.update({revision:ws.revision,project:candidate});
  const prior=structuredClone(ws.project);
  await assert.rejects(ws.query('map_authoring',{revision:ws.revision,action:'convert',axis:'real',clock:'score_quarter_notes',id_prefix:'score'}),/zero-jet anchor/);
  assert.deepEqual(ws.project,prior);
  const inserted=await ws.query('map_authoring',{revision:ws.revision,action:'insert',axis:'real',node_id:'tempo.anchor',time_seconds:2});
  await ws.update({revision:ws.revision,project:inserted.project});
  // Free-jet insertion samples the moving path; the hard tempo boundary needs
  // an explicit authored stop before switching the path into score time.
  const stopped=await ws.query('map_authoring',{revision:ws.revision,action:'stop',axis:'real',node_id:'tempo.anchor'});
  await ws.update({revision:ws.revision,project:stopped.project});
  const score=await ws.query('map_authoring',{revision:ws.revision,action:'convert',axis:'real',clock:'score_quarter_notes',id_prefix:'score'});
  assert.deepEqual(score.c_path.nodes.map(n=>n.time),[0,4,7]);
  await ws.update({revision:ws.revision,project:score.project});
  const real=await ws.query('map_authoring',{revision:ws.revision,action:'inspect',axis:'real'});
  const imag=await ws.query('map_authoring',{revision:ws.revision,action:'inspect',axis:'imag'});
  assert.deepEqual(real.nodes.map(n=>[n.id,n.time_seconds]),imag.nodes.map(n=>[n.id,n.time_seconds]));
  const held=await ws.query('map_authoring',{revision:ws.revision,action:'constant',axis:'real',value:-.7455,time_seconds:2});
  assert.equal(held.c_path.nodes.length,1);
  const before=await ws.frame({revision:ws.revision,time_seconds:2});
  near(held.c_path.nodes[0].c[1],before.c_projection.authored[1]);
});
