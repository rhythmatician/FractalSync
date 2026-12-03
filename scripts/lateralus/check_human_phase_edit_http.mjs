import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3268';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__human-phase-slowdown.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const nodes=e.nodes.map(n=>({time:n.time_seconds,value:n.value}));
const curve={keyframes:structuredClone(nodes),reference_keyframes:structuredClone(nodes),bernstein_coefficients:e.bernstein_coefficients,handoff_seconds:1};
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),human_phase:curve};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
const changed=structuredClone(plan);changed.human_phase.keyframes[0].value+=.04;changed.human_phase.keyframes[1].value+=.03;changed.human_phase.keyframes.splice(1,0,{time:397.5,value:score.frames[397.5*60][5]+.08});
r=await send(changed);assert.ok(r.ok,await r.clone().text());result=await r.json();let count=0;
for(let i=0;i<score.frames.length;i++){if(result.frames[i][5]!==score.frames[i][5]){count++;assert.ok(i/60>=395&&i/60<400)}assert.deepEqual(result.frames[i].filter((_,j)=>j!==5),score.frames[i].filter((_,j)=>j!==5));}assert.ok(count>200);assert.ok(Math.abs(result.frames[397.5*60][5]-score.frames[397.5*60][5]-.08)<1e-12);
const d=t=>result.frames[Math.round(t*60)][5]-score.frames[Math.round(t*60)][5];
for(const t of [395,396,397.5,399,400]){const h=1/60;assert.ok(Math.abs((d(t+h)-d(t))/h-(d(t)-d(t-h))/h)<.02,`C1 near ${t}`)}
const invalid=structuredClone(changed);invalid.human_phase.bernstein_coefficients[1]+=.1;r=await send(invalid);assert.equal(r.status,409);
const conflict=structuredClone(changed);conflict.scenes.find(s=>s.start===372).lanes.push({parameter:'palette_phase',keyframes:[{time:397,value:.1}]});r=await send(conflict);assert.equal(r.ok,false);
console.log(`Human phase HTTP: exact default, ${count} phase-only frames, smooth handoffs and guards passed.`);
