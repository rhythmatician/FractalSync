import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3290';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__pinch-phase-mid.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),pinch_phase_mid:{gain:.15,reference_gain:.15}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.pinch_phase_mid.gain=.3;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const smooth=v=>{const x=Math.max(0,Math.min(1,v));return x*x*x*(10+x*(-15+6*x))};
for(let i=0;i<score.frames.length;i++){
 const t=i/60,row=e.low_mid[i-e.first_frame];const w=t<531?smooth((t-517.05)/.7)*smooth((t-517.05)/2):1-smooth((t-531)/.7);const delta=row?.[1]*.15*w||0;
 assert.ok(Math.abs(result.frames[i][5]-score.frames[i][5]-delta)<1e-12,`phase ${i}`);
 assert.deepEqual(result.frames[i].filter((_,j)=>j!==5),score.frames[i].filter((_,j)=>j!==5));
}
plan.pinch_phase_mid={gain:.15,reference_gain:.15,interpolation:'linear',keyframes:[{time:520,value:.15},{time:528,value:.45}]};
r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
for(let i=0;i<score.frames.length;i++){
 const t=i/60,row=e.low_mid[i-e.first_frame];const w=t<531?smooth((t-517.05)/.7)*smooth((t-517.05)/2):1-smooth((t-531)/.7);const gain=.15+.3*Math.max(0,Math.min(1,(t-520)/8));const delta=row?.[1]*(gain-.15)*w||0;
 assert.ok(Math.abs(result.frames[i][5]-score.frames[i][5]-delta)<1e-12,`automated phase ${i}`);
}
plan.pinch_phase_mid.keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);
plan.pinch_phase_mid.reference_gain=0;r=await send(plan);assert.equal(r.status,409);
console.log('Pinch phase HTTP: exact default, source transitions, unchanged other channels and reference guard passed.');
