import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3292';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__pinch-seed-high.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),pinch_seed_high:{gain:.003,reference_gain:.003}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.pinch_seed_high.gain=.006;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const signals=Object.fromEntries(e.signals.map(s=>[s.id,s.values])),first=Math.round(e.start_seconds*e.sample_rate_hz);
for(let i=0;i<score.frames.length;i++){
 for(let axis=0;axis<2;axis++){const suffix=axis?'im':'re';const delta=i>=first&&i<31902?signals['high_'+suffix][i-first]:0;assert.ok(Math.abs(result.frames[i][axis]-score.frames[i][axis]-delta)<1e-12,`seed ${axis} ${i}`)}
 assert.deepEqual(result.frames[i].slice(2),score.frames[i].slice(2));
}
plan.pinch_seed_high={gain:.003,reference_gain:.003,interpolation:'linear',keyframes:[{time:518,value:.001},{time:531,value:.006}]};
r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
for(let i=first;i<31902;i++){
 const gain=.001+.005*Math.max(0,Math.min(1,(i/60-518)/13));
 for(let axis=0;axis<2;axis++){const suffix=axis?'im':'re';const delta=(gain/.003-1)*signals['high_'+suffix][i-first];assert.ok(Math.abs(result.frames[i][axis]-score.frames[i][axis]-delta)<1e-12,`automated seed ${i}`)}
}
plan.pinch_seed_high.keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);
plan.pinch_seed_high.reference_gain=0;r=await send(plan);assert.equal(r.status,409);
console.log('Pinch seed high HTTP: exact default, source-matched gain and held-chord handoff, unchanged other channels, reference guard passed.');
