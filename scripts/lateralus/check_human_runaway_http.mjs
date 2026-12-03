import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3311';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__human-runaway.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),human_runaway:{gain:.012,reference_gain:.012}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.human_runaway.gain=.006;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const ease=x=>{x=Math.max(0,Math.min(1,x));return x**4*(35+x*(-84+x*(70-20*x)))};let camera=0;
for(let i=0;i<score.frames.length;i++){
 for(let axis=0;axis<2;axis++){let delta=0;if(i>=e.first_frame&&i<e.release_first_frame)delta=-.5*(e.held_seed[i-e.first_frame][axis]-e.start[axis]);else if(i>=e.release_first_frame&&i<e.end_frame_exclusive){const dt=i/60-400.95;delta=-.5*(e.endpoint[axis]-e.start[axis]+e.release_velocity[axis]*dt)*(1-ease(dt/.4));}assert.ok(Math.abs(result.frames[i][axis]-score.frames[i][axis]-delta)<1e-12,`seed ${axis} ${i}`)}
 if(result.frames[i][2]!==score.frames[i][2]||result.frames[i][3]!==score.frames[i][3])camera++;
 assert.deepEqual(result.frames[i].slice(4),score.frames[i].slice(4));
}
assert.ok(camera>0,'period-two camera tracker must respond');plan.human_runaway.reference_gain=0;r=await send(plan);assert.equal(r.status,409);
console.log(`Human runaway HTTP: exact default, held/release source, tracked camera (${camera} frames), unchanged other channels and reference guard passed.`);
