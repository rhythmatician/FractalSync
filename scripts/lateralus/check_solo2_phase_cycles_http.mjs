import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3284';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__solo2-phase-cycles.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),solo2_phase_cycles:{cycles:10,reference_cycles:10}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.solo2_phase_cycles.cycles=11;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
for(let i=0;i<score.frames.length;i++){
 const expected=i<e.first_frame?0:i<e.first_frame+e.unit_response.length?e.unit_response[i-e.first_frame]:1;
 assert.ok(Math.abs(result.frames[i][5]-score.frames[i][5]-expected)<1e-12,`phase ${i}`);
 assert.deepEqual(result.frames[i].filter((_,j)=>j!==5),score.frames[i].filter((_,j)=>j!==5));
}
plan.solo2_phase_cycles.reference_cycles=0;r=await send(plan);assert.equal(r.status,409);
console.log('Solo 2 phase HTTP: exact default, source-matched edit and carried tail, unchanged other channels, reference guard passed.');
