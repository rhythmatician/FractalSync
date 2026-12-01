import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3287';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__post1-orbit-gain.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),post1_orbit_gain:{gain:.09,reference_gain:.09}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.post1_orbit_gain.gain=.18;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
for(let i=0;i<score.frames.length;i++){
 for(let axis=0;axis<2;axis++){const delta=e.contribution[i-e.first_frame]?.[axis]??0;assert.ok(Math.abs(result.frames[i][axis]-score.frames[i][axis]-delta)<1e-12,`seed ${axis} ${i}`)}
 assert.deepEqual(result.frames[i].slice(2),score.frames[i].slice(2));
}
plan.post1_orbit_gain.reference_gain=0;r=await send(plan);assert.equal(r.status,409);
console.log('Post 1 orbit HTTP: exact default, source-matched gain through both handoffs, unchanged other channels, reference guard passed.');
