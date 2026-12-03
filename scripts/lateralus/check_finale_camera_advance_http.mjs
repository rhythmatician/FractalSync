import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3314';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__finale-camera-warp.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),finale_camera_advance:{amount_seconds:.75,reference_amount_seconds:.75}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.finale_camera_advance.amount_seconds=0;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const ease=x=>{x=Math.max(0,Math.min(1,x));return x**4*(35+x*(-84+x*(70-20*x)))},shift=(t,a)=>a*ease((t-437.5)/.75)*(1-ease(t-439));
const at=(values,t)=>{const p=t*60-e.source_first_frame,i=Math.floor(p),f=p-i;return i+1===values.length?values[i]:values[i]*(1-f)+values[i+1]*f};
for(let i=0;i<score.frames.length;i++){
 const t=i/60,active=i>=26250&&i<26401;
 for(const [axis,values] of [[4,e.source_zoom],[9,e.source_rotation]]){const delta=active?at(values,t)-at(values,t+shift(t,.75)):0;assert.ok(Math.abs(result.frames[i][axis]-score.frames[i][axis]-delta)<1e-11,`camera ${axis} ${i}`)}
 assert.deepEqual(result.frames[i].filter((_,j)=>j!==4&&j!==9),score.frames[i].filter((_,j)=>j!==4&&j!==9));
}
plan.finale_camera_advance.amount_seconds=.375;r=await send(plan);assert.equal(r.ok,false);assert.match(await r.text(),/below 2.5/);
plan.finale_camera_advance.reference_amount_seconds=0;r=await send(plan);assert.equal(r.status,409);
console.log('Finale camera HTTP: exact default, paired recorded interpolation, unchanged channels, rotation-floor and reference guards passed.');
