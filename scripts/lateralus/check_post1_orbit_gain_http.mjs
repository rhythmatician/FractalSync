import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
const base=process.argv[2]??'http://127.0.0.1:3287';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__post1-orbit-gain.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),post1_orbit_gain:{gain:.09,reference_gain:.09}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.post1_orbit_gain.gain=.18;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
for(let i=0;i<score.frames.length;i++){
 for(let axis=0;axis<2;axis++){const delta=e.contribution[i-e.first_frame]?.[axis]??0;assert.ok(Math.abs(result.frames[i][axis]-score.frames[i][axis]-delta)<1e-12,`seed ${axis} ${i}`)}
 assert.deepEqual(result.frames[i].slice(2),score.frames[i].slice(2));
}
const entry=JSON.parse(await readFile('docs/research/lateralus/post1-entry-source.json','utf8'));
plan.post1_orbit_gain={gain:.09,reference_gain:.09,interpolation:'linear',keyframes:[{time:168.95,value:.04},{time:170,value:.2},{time:178.9,value:.12}]};
r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const gain=t=>t<=168.95?.04:t<170?.04+.16*(t-168.95)/1.05:t<178.9?.2-.08*(t-170)/8.9:.12;
for(let i=0;i<e.contribution.length;i++){
 const t=(e.first_frame+i)/60;let delta;
 if(i<50){const u=Math.max(0,Math.min(1,(t-166.2)/4.6)),clock=(t-u**4*(35+u*(-84+u*(70-20*u))))*60,k=Math.floor(clock)-entry.first_source_frame,f=clock-Math.floor(clock);delta=[0,1].map(axis=>(1-f)*entry.incoming_low_deltas[k][axis]*(gain((entry.first_source_frame+k)/60)/.09-1)+f*entry.incoming_low_deltas[k+1][axis]*(gain((entry.first_source_frame+k+1)/60)/.09-1));}
 else delta=e.contribution[i].map(x=>x*(gain(t)/.09-1));
 for(let axis=0;axis<2;axis++)assert.ok(Math.abs(result.frames[e.first_frame+i][axis]-score.frames[e.first_frame+i][axis]-delta[axis])<1e-12,`automated seed ${i}`);
}
plan.post1_orbit_gain.keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);
plan.post1_orbit_gain.reference_gain=0;r=await send(plan);assert.equal(r.status,409);
console.log('Post 1 orbit HTTP: exact default, source-matched gain through both handoffs, unchanged other channels, reference guard passed.');
