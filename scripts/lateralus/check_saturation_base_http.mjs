import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3342';
const [score,meta]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json())]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]}))};
const request=value=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({...plan,saturation_base:{value,reference_value:.78}})});
let r=await request(.78);assert.ok(r.ok,await r.clone().text());assert.deepEqual((await r.json()).frames,score.frames);
r=await request(.6);assert.ok(r.ok,await r.clone().text());const frames=(await r.json()).frames;for(let i=0;i<frames.length;i++)for(const j of [0,1,2,3,4,5,7,8,9])assert.equal(frames[i][j],score.frames[i][j]);
assert.ok(Math.abs(frames[0][6]-.6)<1e-14);assert.equal(frames[175*60][6],score.frames[175*60][6]);assert.ok(Math.abs(frames[399*60][6]-score.frames[399*60][6]*(.6/.78))<1e-12);assert.ok(Math.abs(frames[550*60][6]-.6)<1e-14);
r=await request(.4);assert.ok(!r.ok);console.log('Saturation baseline HTTP: exact default, broad source propagation, override and Human fade preserved, other channels unchanged.');
