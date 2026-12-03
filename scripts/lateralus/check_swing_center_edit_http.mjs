import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3276';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__swing-center-envelopes.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const envelope=source=>{const nodes=source.nodes.map(n=>({time:n.time_seconds,value:n.value}));return {keyframes:structuredClone(nodes),reference_keyframes:structuredClone(nodes)}};
const curve={target:[...e.fixed_target],reference_target:[...e.fixed_target],entry:envelope(e.curves[0]),aim:envelope(e.curves[1]),incoming_seconds:1,return_start:398,return_end:399};
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),swing_center:curve};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
const changed=structuredClone(plan);changed.swing_center.target[0]-=.1;changed.swing_center.entry.keyframes[0].value=.2;changed.swing_center.aim.keyframes[1].value=1.1;changed.swing_center.aim.keyframes.splice(1,0,{time:374,value:.4});
r=await send(changed);assert.ok(r.ok,await r.clone().text());result=await r.json();let count=0;
for(let i=0;i<score.frames.length;i++){if(result.frames[i][2]!==score.frames[i][2]||result.frames[i][3]!==score.frames[i][3]){count++;assert.ok(i/60>=371&&i/60<399)}assert.deepEqual(result.frames[i].filter((_,j)=>j!==2&&j!==3),score.frames[i].filter((_,j)=>j!==2&&j!==3));}assert.ok(count>1000);assert.deepEqual(result.frames[399*60],score.frames[399*60]);
const d=t=>result.frames[Math.round(t*60)][2]-score.frames[Math.round(t*60)][2];for(const t of [371,371.35,372,372.35,373.1,374,375.55,398,399]){const h=1/60;assert.ok(Math.abs((d(t+h)-d(t))/h-(d(t)-d(t-h))/h)<.04,`C1 near ${t}`)}
const invalid=structuredClone(changed);invalid.swing_center.reference_target[0]+=.1;r=await send(invalid);assert.equal(r.status,409);
const conflict=structuredClone(changed);conflict.scenes.find(s=>s.start===372).lanes.push({parameter:'center_real',keyframes:[{time:380,value:.1}]});r=await send(conflict);assert.equal(r.ok,false);
console.log(`Swing center HTTP: exact default, ${count} center-only frames, smooth sampled joins and guards passed.`);
