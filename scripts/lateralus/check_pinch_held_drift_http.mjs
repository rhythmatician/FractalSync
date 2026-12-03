import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
const base=process.argv[2]??'http://127.0.0.1:3307';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__pinch-held-drift.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const source=JSON.parse(await readFile('docs/research/lateralus/pinch-drift-inputs.json','utf8'));
const lane=(gain,reference_gain)=>({gain,reference_gain});const original={pinch_re:lane(.007,.007),pinch_im:lane(.008,.008),held_re:lane(.005,.005),held_im:lane(.009,.009)};
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),pinch_held_drift:structuredClone(original)};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
for(const lane of Object.values(plan.pinch_held_drift))lane.gain=0;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();const sig=Object.fromEntries(e.signals.map(s=>[s.id,s.values]));
for(let i=0;i<score.frames.length;i++){const j=i-source.first_frame;for(let axis=0;axis<2;axis++){const delta=j>=0&&j<source.overlay.length?-sig[axis?'drift_im':'drift_re'][j]:0;assert.ok(Math.abs(result.frames[i][axis]-score.frames[i][axis]-delta)<1e-12,`drift ${i}`)}assert.deepEqual(result.frames[i].slice(2),score.frames[i].slice(2))}
plan.pinch_held_drift=structuredClone(original);plan.pinch_held_drift.pinch_re={gain:.007,reference_gain:.007,interpolation:'linear',keyframes:[{time:530,value:0},{time:531,value:.014},{time:532,value:0}]};r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const smooth=x=>{x=Math.max(0,Math.min(1,x));return x**3*(10+x*(-15+6*x))},gain=t=>t<=530?0:t<531?.014*(t-530):t<532?.014*(532-t):0;
for(let j=0;j<source.overlay.length;j++){const i=source.first_frame+j,t=i/60,pt=Math.min(t,531-1e-7),age=pt-517.05,mix=smooth((t-531)/.7),weight=smooth(age/2)*(t<531?smooth(age/.7):1-mix)*(1-source.overlay[j]),delta=(gain(pt)-.007)*Math.sin(age*.62)*weight;assert.ok(Math.abs(result.frames[i][0]-score.frames[i][0]-delta)<1e-12,`keyed drift ${i}`)}
plan.pinch_held_drift.pinch_re.keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);plan.pinch_held_drift.pinch_re.reference_gain=0;r=await send(plan);assert.equal(r.status,409);
console.log('Pinch/held drift HTTP: exact default, source terms, frozen-time keyed handoff, unchanged channels and guards passed.');
