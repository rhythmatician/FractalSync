import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3293';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__pinch-phase-mid.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),outro_phase_gains:{low:.18,mid:.36,reference_low:.18,reference_mid:.36}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.outro_phase_gains.low=.36;plan.outro_phase_gains.mid=.18;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const smooth=v=>{const x=Math.max(0,Math.min(1,v));return x*x*x*(10+x*(-15+6*x))};
for(let i=0;i<score.frames.length;i++){
 const row=e.low_mid[i-e.first_frame];const delta=row?(.18*row[0]-.18*row[1])*smooth((i/60-531)/.7):0;
 assert.ok(Math.abs(result.frames[i][5]-score.frames[i][5]-delta)<1e-12,`phase ${i}`);
 assert.deepEqual(result.frames[i].filter((_,j)=>j!==5),score.frames[i].filter((_,j)=>j!==5));
}
plan.outro_phase_gains={low:.18,mid:.36,reference_low:.18,reference_mid:.36,interpolation:'linear',low_keyframes:[{time:531,value:.1},{time:541,value:.3}],mid_keyframes:[{time:532,value:.2},{time:544,value:.5}]};
r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
for(let i=0;i<score.frames.length;i++){
 const t=i/60,row=e.low_mid[i-e.first_frame],low=.1+.2*Math.max(0,Math.min(1,(t-531)/10)),mid=.2+.3*Math.max(0,Math.min(1,(t-532)/12));const delta=row?((low-.18)*row[0]+(mid-.36)*row[1])*smooth((t-531)/.7):0;
 assert.ok(Math.abs(result.frames[i][5]-score.frames[i][5]-delta)<1e-12,`automated phase ${i}`);
}
plan.outro_phase_gains.low_keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);
plan.outro_phase_gains.reference_low=0;r=await send(plan);assert.equal(r.status,409);
console.log('Outro phase HTTP: exact default, source-matched low/mid gains through blend, unchanged other channels and reference guard passed.');
