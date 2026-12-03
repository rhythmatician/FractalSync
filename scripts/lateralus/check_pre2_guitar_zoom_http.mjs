import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3319';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__pre2-guitar-zoom.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),pre2_guitar_zoom:{gain:.21,reference_gain:.21}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.pre2_guitar_zoom={gain:.21,reference_gain:.21,interpolation:'linear',keyframes:[{time:203.55,value:.1},{time:231.02,value:.4}]};r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
for(let i=0;i<score.frames.length;i++){
 const j=i-e.prechorus2.first_frame;let expected=score.frames[i][4];if(j>=0&&j<e.prechorus2.guitar_follow.length){const t=i/60,gain=.1+.3*Math.max(0,Math.min(1,(t-203.55)/(231.02-203.55))),response=e.prechorus2.guitar_follow[j]*e.prechorus2.guitar_gain[j]/.21;expected*=(1+gain*response)/(1+.21*response)}
 assert.ok(Math.abs(result.frames[i][4]-expected)<1e-12,`zoom ${i}`);assert.deepEqual(result.frames[i].filter((_,k)=>k!==4),score.frames[i].filter((_,k)=>k!==4));
}
plan.pre2_guitar_zoom.keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);plan.pre2_guitar_zoom.reference_gain=0;r=await send(plan);assert.equal(r.status,409);
console.log('Pre2 guitar zoom HTTP: exact default, keyed source/fades with independent kick, unchanged other channels and guards passed.');
