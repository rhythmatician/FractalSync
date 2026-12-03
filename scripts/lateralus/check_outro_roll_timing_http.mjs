import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3315';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__outro-roll-timing.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),outro_roll_timing:{start_seconds:527,end_seconds:531,reference_start_seconds:527,reference_end_seconds:531}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.outro_roll_timing.start_seconds=524;plan.outro_roll_timing.end_seconds=530;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const smooth=x=>{x=Math.max(0,Math.min(1,x));return x**3*(10+x*(-15+6*x))};
for(let i=0;i<score.frames.length;i++){
 const t=i/60,delta=i>=31249&&i<31860?(e.end-e.start)*(smooth((t-524)/6)-smooth((t-527)/4)):0;
 assert.ok(Math.abs(result.frames[i][9]-score.frames[i][9]-delta)<1e-12,`roll ${i}`);assert.deepEqual(result.frames[i].slice(0,9),score.frames[i].slice(0,9));
}
plan.outro_roll_timing.start_seconds=520;r=await send(plan);assert.equal(r.ok,false);plan.outro_roll_timing.reference_start_seconds=0;r=await send(plan);assert.equal(r.status,409);
console.log('Outro roll timing HTTP: exact default, quintic fixed endpoints, unchanged other channels and bounds/reference guards passed.');
