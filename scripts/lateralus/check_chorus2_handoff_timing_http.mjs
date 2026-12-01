import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3312';
const [score,meta]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__chorus2-handoff-zoom.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),chorus2_handoff_zoom:{start_seconds:246.98,end_seconds:249.38,reference_start_seconds:246.98,reference_end_seconds:249.38}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.chorus2_handoff_zoom.start_seconds=245;plan.chorus2_handoff_zoom.end_seconds=250;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const ease=x=>{x=Math.max(0,Math.min(1,x));return x**4*(35+x*(-84+x*(70-20*x)))},zoom=(t,a,b)=>20*Math.exp(Math.log(3.4/20)*ease((t-a)/(b-a)));
for(let i=0;i<score.frames.length;i++){
 const expected=i>=14073&&i<16303?score.frames[i][4]*zoom(i/60,245,250)/zoom(i/60,246.98,249.38):score.frames[i][4];
 assert.ok(Math.abs(result.frames[i][4]-expected)<1e-11,`zoom ${i}`);assert.deepEqual(result.frames[i].filter((_,j)=>j!==4),score.frames[i].filter((_,j)=>j!==4));
}
plan.chorus2_handoff_zoom.start_seconds=234;r=await send(plan);assert.equal(r.ok,false);plan.chorus2_handoff_zoom.reference_start_seconds=0;r=await send(plan);assert.equal(r.status,409);
console.log('Chorus 2 handoff timing HTTP: exact default, septic transition/plateaus, unchanged other channels, bounds/reference guards passed.');
