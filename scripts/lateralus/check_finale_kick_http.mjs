import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3318';
const [score,meta,e,w]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__finale-kick.json','/__finale-camera-warp.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),finale_kick:{gain:.32,reference_gain:.32}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.finale_kick.gain=.64;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const smooth=x=>{x=Math.max(0,Math.min(1,x));return x**3*(10+x*(-15+6*x))},ease=x=>{x=Math.max(0,Math.min(1,x));return x**4*(35+x*(-84+x*(70-20*x)))},ratio=i=>{const v=e.kick_input[i-e.first_frame]??0;return (1+.64*v)/(1+.32*v)};
for(let i=26250;i<28993;i++){
 const t=i/60;let factor;
 if(i<26400){const shifted=t+.75*ease((t-437.5)/.75)*(1-ease(t-439)),p=shifted*60-w.source_first_frame,k=Math.floor(p),f=p-k;const at=j=>{const z=w.source_zoom[j],q=ratio(w.source_first_frame+j)**smooth(((w.source_first_frame+j)/60-439)/.7);return [z,z*q]};const a=at(k);if(Math.abs(f)<1e-12)factor=a[1]/a[0];else{const b=at(k+1);factor=(a[1]+(b[1]-a[1])*f)/(a[0]+(b[0]-a[0])*f)}}
 else{const center=Math.log(ratio(i)),offsets=[-44,-33,-22,-11,0,11,22,33,44],weights=[1,8,28,56,70,56,28,8,1],filtered=offsets.reduce((v,d,j)=>v+weights[j]*Math.log(ratio(i+d)),0)/256;factor=Math.exp(t>=449.97?center+(filtered-center)*.65*smooth((t-449.97)/1.5):center)}
 assert.ok(Math.abs(result.frames[i][4]-score.frames[i][4]*factor)<1e-11,`zoom ${i}`);
}
plan.finale_kick={gain:.32,reference_gain:.32,interpolation:'linear',keyframes:[{time:437.5,value:.64},{time:484,value:.64}]};r=await send(plan);assert.ok(r.ok,await r.clone().text());assert.deepEqual((await r.json()).frames,result.frames);
plan.finale_camera_advance={amount_seconds:0,reference_amount_seconds:.75};r=await send(plan);assert.equal(r.ok,false);assert.match(await r.text(),/camera advance/);
delete plan.finale_camera_advance;plan.finale_kick.gain=-1;r=await send(plan);assert.equal(r.ok,false);plan.finale_kick.reference_gain=0;r=await send(plan);assert.equal(r.status,409);
console.log('Finale kick HTTP: exact default, keyed warp/log smoother, conflict and nonnegative/reference guards passed.');
