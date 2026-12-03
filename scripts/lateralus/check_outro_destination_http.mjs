import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3308';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__outro-destination.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),outro_destination:{target:-10,reference_target:-10}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.outro_destination.target=-5;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();const sig=Object.fromEntries(e.signals.map(s=>[s.id,s.values]));
for(let i=0;i<score.frames.length;i++){const j=i-Math.round(e.start_seconds*60),delta=j>=0?-.5*sig.exit_re[j]:0;assert.ok(Math.abs(result.frames[i][0]-score.frames[i][0]-delta)<1e-12,`target ${i}`);assert.deepEqual(result.frames[i].slice(1),score.frames[i].slice(1))}
plan.outro_destination={target:-10,reference_target:-10,interpolation:'linear',keyframes:[{time:546,value:-10},{time:564.25,value:-5}]};plan.outro_seed_gains={cyan:.006,magenta:.003,reference_cyan:.013,reference_magenta:.008};r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const weight=t=>{const x=Math.max(0,Math.min(1,(t-546)/18.25));return x*x*(3-2*x)};
for(let i=546*60;i<score.frames.length;i++){const t=i/60,j=i-Math.round(e.start_seconds*60),target=-10+5*Math.max(0,Math.min(1,(t-546)/18.25)),delta=(target+10)*weight(t)+(.006/.013-1)*sig.cyan_re[j]+(.003/.008-1)*sig.magenta_re[j];assert.ok(Math.abs(result.frames[i][0]-score.frames[i][0]-delta)<1e-12,`keyed composition ${i}`)}
plan.outro_destination.keyframes[0].value=1;r=await send(plan);assert.equal(r.ok,false);plan.outro_destination.reference_target=0;r=await send(plan);assert.equal(r.status,409);
console.log('Outro destination HTTP: exact default, original cubic target, keyed held-source composition, other channels and guards passed.');
