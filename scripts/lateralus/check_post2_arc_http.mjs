import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3334';
const [score,meta]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json())]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]}))};
const request=extra=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({...plan,post2_arc:extra})});
let r=await request({power:2.1,reference_power:2.1});assert.ok(r.ok,await r.clone().text());assert.deepEqual((await r.json()).frames,score.frames);
r=await request({power:3,reference_power:2.1,end_angle:.35,reference_end_angle:.18});assert.ok(r.ok,await r.clone().text());const out=(await r.json()).frames;let changed=0;
for(let i=0;i<out.length;i++)for(let j=0;j<10;j++){if(i>=16896&&i<=17339&&j<2){if(out[i][j]!==score.frames[i][j])changed++;}else assert.equal(out[i][j],score.frames[i][j]);}
assert.ok(changed>100);for(let j=0;j<2;j++)assert.ok(Math.abs(out[17339][j]-score.frames[17339][j]-(out[17338][j]-score.frames[17338][j])*.5)<1e-14);assert.deepEqual(out[17340],score.frames[17340]);
r=await request({power:3,reference_power:2.1,end_angle:.05,reference_end_angle:.18});assert.ok(!r.ok,'exterior check must reject unsafe endpoint');
console.log(`Post2 arc HTTP: exact default, ${changed} changed coordinates, recomputed snap, bridge target preserved and exterior rejection.`);
