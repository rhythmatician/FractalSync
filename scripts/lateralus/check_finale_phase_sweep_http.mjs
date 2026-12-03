import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3283';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__finale-phase-sweep.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),finale_phase_sweep:{cycles:1,reference_cycles:1}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.finale_phase_sweep.cycles=1.5;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
for(let i=0;i<score.frames.length;i++){
 const expected=i<e.first_frame?0:i<e.end_frame_exclusive?.5*e.sweep[i-e.first_frame]:.5;
 assert.ok(Math.abs(result.frames[i][5]-score.frames[i][5]-expected)<1e-12,`phase ${i}`);
 assert.deepEqual(result.frames[i].filter((_,j)=>j!==5),score.frames[i].filter((_,j)=>j!==5));
}
plan.finale_phase_sweep.reference_cycles=0;r=await send(plan);assert.equal(r.status,409);
console.log('Finale phase sweep HTTP: exact default, source-matched sweep, held tail, other channels and reference guard passed.');
