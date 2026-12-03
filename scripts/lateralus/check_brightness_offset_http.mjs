import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3252';
const [score,meta]=await Promise.all(['/__rehearsal.json','/__choreography-metadata'].map(p=>fetch(base+p).then(r=>r.json())));
const legacy={parameter:'brightness',interpolation:'linear',keyframes:[{time:297,value:.02},{time:305,value:.04}],reference_keyframes:[{time:297,value:.01},{time:305,value:.01}]};
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:[{start:297,end:305,lanes:[legacy]}]};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());const reference=await r.json();
r=await send({...plan,brightness_offset:{interpolation:'linear',keyframes:[]}});assert.ok(r.ok,await r.clone().text());assert.deepEqual((await r.json()).frames,reference.frames,'empty offset preserves legacy evaluation exactly');
const lane={interpolation:'linear',keyframes:[{id:'a',time:290,value:0},{id:'b',time:310,value:.1}]};r=await send({...plan,brightness_offset:lane});assert.ok(r.ok,await r.clone().text());const edited=await r.json();
for(const t of [289,290,297,300,305,310,320]){const i=Math.round(t*score.fps),delta=t<=290?0:t>=310?.1:(t-290)/20*.1;assert.ok(Math.abs(edited.frames[i][7]-reference.frames[i][7]-delta)<1e-12,`offset at ${t}`);assert.deepEqual(edited.frames[i].filter((_,j)=>j!==7),reference.frames[i].filter((_,j)=>j!==7));}
const invalid=structuredClone(lane);invalid.keyframes[1].id='a';r=await send({...plan,brightness_offset:invalid});assert.equal(r.ok,false,'duplicate IDs reject');
console.log('Continuous brightness offset HTTP: exact legacy no-op, cross-cue interpolation, holds, isolation and duplicate-ID guard passed.');
