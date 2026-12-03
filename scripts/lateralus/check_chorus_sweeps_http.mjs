import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3310';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__chorus-sweep-source.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),chorus_sweeps:{cycles:[2.5,2.5,2.5],reference_cycles:[2.5,2.5,2.5]}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.chorus_sweeps.cycles=[2.87,2.0,3.7];r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const ease=x=>{x=Math.max(0,Math.min(1,x));return x**4*(35+x*(-84+x*(70-20*x)))};
for(let i=0;i<score.frames.length;i++){
 const t=i/60,delta=e.sweeps.reduce((sum,s,j)=>sum+(plan.chorus_sweeps.cycles[j]-2.5)*ease((t-s.start)/(s.end-s.start)),0);
 assert.ok(Math.abs(result.frames[i][5]-score.frames[i][5]-delta)<1e-12,`phase ${i}`);assert.deepEqual(result.frames[i].filter((_,j)=>j!==5),score.frames[i].filter((_,j)=>j!==5));
}
plan.chorus_sweeps.reference_cycles[0]=0;r=await send(plan);assert.equal(r.status,409);
console.log('Chorus sweeps HTTP: exact default, all source curves and carried phases, unchanged other channels and reference guard passed.');
