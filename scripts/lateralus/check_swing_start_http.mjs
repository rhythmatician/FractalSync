import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3306';
const [score,meta]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__swing-start.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const lane=(value,reference_value)=>({value,reference_value});
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),swing_start:{offset:[0,0],reference_offset:[0,0]}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.bridge_anchor={route_start:lane(-1.9,-1.95),route_span:lane(1.07,1.07),kick_target:lane(-1.425922026,-1.425922026)};r=await send(plan);assert.ok(r.ok,await r.clone().text());const anchor=(await r.json()).frames;
plan.swing_start.offset=[.1,-.2];r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const smooth=x=>{x=Math.max(0,Math.min(1,x));return x**3*(10+x*(-15+6*x))};
for(let i=0;i<score.frames.length;i++){
 const t=i/60,w=t<370.5||t>=377?0:t<371?smooth((t-370.5)/.5):1-smooth((t-371)/6);
 assert.ok(Math.abs(result.frames[i][0]-anchor[i][0]-.1*w)<1e-12);assert.ok(Math.abs(result.frames[i][1]-anchor[i][1]+.2*w)<1e-12);assert.deepEqual(result.frames[i].slice(2),anchor[i].slice(2));
}
plan.swing_start.reference_offset=[1,0];r=await send(plan);assert.equal(r.status,409);
console.log('Swing start HTTP: exact default, offset/bridge composition and complete source fades, unchanged camera/channels, reference guard passed.');
