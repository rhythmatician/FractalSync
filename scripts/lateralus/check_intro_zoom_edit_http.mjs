import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3270';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__intro-zoom-spline.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const nodes=[{time:e.start_seconds,value:e.start},{time:e.end_seconds,value:e.end}];
const curve={keyframes:structuredClone(nodes),reference_keyframes:structuredClone(nodes),handoff_seconds:1};
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),intro_zoom:curve};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
const changed=structuredClone(plan);changed.intro_zoom.keyframes[0].value+=.03;changed.intro_zoom.keyframes[1].value+=.03;changed.intro_zoom.keyframes.splice(1,0,{time:15,value:.81});
r=await send(changed);assert.ok(r.ok,await r.clone().text());result=await r.json();let count=0;
for(let i=0;i<score.frames.length;i++){if(result.frames[i][4]!==score.frames[i][4]){count++;assert.ok(i/60<31)}assert.deepEqual(result.frames[i].filter((_,j)=>j!==4),score.frames[i].filter((_,j)=>j!==4));}assert.ok(count>1800);assert.ok(Math.abs(result.frames[15*60][4]-.81)<1e-12);
const d=t=>result.frames[Math.round(t*60)][4]-score.frames[Math.round(t*60)][4];for(const t of [15,30,31]){const h=1/60;assert.ok(Math.abs((d(t+h)-d(t))/h-(d(t)-d(t-h))/h)<.005,`C1 near ${t}`)}
const invalid=structuredClone(changed);invalid.intro_zoom.reference_keyframes[0].value+=.1;r=await send(invalid);assert.equal(r.status,409);
const tooSmall=structuredClone(changed);tooSmall.intro_zoom.keyframes[0].value=-2;r=await send(tooSmall);assert.equal(r.ok,false);
const conflict=structuredClone(changed);conflict.scenes[0].lanes.push({parameter:'zoom',keyframes:[{time:20,value:.1}]});r=await send(conflict);assert.equal(r.ok,false);
console.log(`Intro zoom HTTP: exact default, ${count} zoom-only frames, C1 sampled handoff and guards passed.`);
