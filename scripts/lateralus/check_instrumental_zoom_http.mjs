import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3321';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__instrumental-zoom.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),instrumental_zoom:{peak:1.72,reference_peak:1.72}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.instrumental_zoom={peak:1.72,reference_peak:1.72,interpolation:'linear',keyframes:[{time:73,value:1.9},{time:99,value:2.2}]};r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const smooth=x=>{x=Math.max(0,Math.min(1,x));return x**3*(10+x*(-15+6*x))},bar=9*.705881/2;
for(let i=0;i<score.frames.length;i++){
 const t=i/60,target=1.9+.3*Math.max(0,Math.min(1,(t-73)/26)),push=smooth((t-e.crash_seconds)/bar)*smooth((98.85-t)/.85),expected=i>=4426&&i<5931?score.frames[i][4]*(target/1.72)**push:score.frames[i][4];
 assert.ok(Math.abs(result.frames[i][4]-expected)<1e-12,`zoom ${i}`);assert.deepEqual(result.frames[i].filter((_,j)=>j!==4),score.frames[i].filter((_,j)=>j!==4));
}
plan.instrumental_zoom.keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);plan.instrumental_zoom.reference_peak=0;r=await send(plan);assert.equal(r.status,409);
console.log('Instrumental zoom HTTP: exact default, keyed source push/complete handoffs, other channels and guards passed.');
