import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3265';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__swing-zoom-spline.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const a=e.start_log_value_velocity_acceleration,b=e.end_log_value_velocity_acceleration,nodes=[{time:e.start_seconds,value:a[0]},{time:e.end_seconds,value:b[0]}];
const curve={keyframes:structuredClone(nodes),reference_keyframes:structuredClone(nodes),start_velocity:a[1],start_acceleration:a[2],end_velocity:b[1],end_acceleration:b[2],handoff_seconds:1};
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),swing_zoom:curve};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
const changed=structuredClone(plan);changed.swing_zoom.keyframes[0].value+=.03;changed.swing_zoom.keyframes[1].value+=.03;changed.swing_zoom.keyframes.splice(1,0,{time:373.5,value:(a[0]+b[0])/2+.05});
r=await send(changed);assert.ok(r.ok,await r.clone().text());result=await r.json();let count=0;
for(let i=0;i<score.frames.length;i++){if(result.frames[i][4]!==score.frames[i][4]){count++;assert.ok(i/60>=370.2&&i/60<377)}assert.deepEqual(result.frames[i].filter((_,j)=>j!==4),score.frames[i].filter((_,j)=>j!==4));}assert.ok(count>300);
const d=t=>Math.log(result.frames[Math.round(t*60)][4]/score.frames[Math.round(t*60)][4]);
for(const t of [370.2,371.2,373.5,376,377]){const h=1/60;assert.ok(Math.abs((d(t+h)-d(t))/h-(d(t)-d(t-h))/h)<.02,`C1 near ${t}`)}
const invalid=structuredClone(changed);invalid.swing_zoom.end_velocity+=.1;r=await send(invalid);assert.equal(r.status,409);
const tooSmall=structuredClone(changed);tooSmall.swing_zoom.keyframes.forEach(n=>n.value-=2);r=await send(tooSmall);assert.equal(r.ok,false,'new rotation below 2.5x must reject');
console.log(`Swing zoom HTTP: exact default, ${count} zoom-only frames, smooth handoffs and guards passed.`);
