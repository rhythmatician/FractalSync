import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3286';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__outro-seed-gains.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),outro_seed_gains:{cyan:.013,magenta:.008,reference_cyan:.013,reference_magenta:.008}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.outro_seed_gains.cyan=.026;plan.outro_seed_gains.magenta=.004;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const signals=Object.fromEntries(e.signals.map(s=>[s.id,s.values])),first=Math.round(e.start_seconds*e.sample_rate_hz);
for(let i=0;i<score.frames.length;i++){
 for(let axis=0;axis<2;axis++) {const suffix=axis?'im':'re';const delta=i<531*60?0:signals['cyan_'+suffix][i-first]-.5*signals['magenta_'+suffix][i-first];assert.ok(Math.abs(result.frames[i][axis]-score.frames[i][axis]-delta)<1e-12,`seed ${axis} ${i}`);}
 assert.deepEqual(result.frames[i].slice(2),score.frames[i].slice(2));
}
plan.outro_seed_gains={cyan:.013,magenta:.008,reference_cyan:.013,reference_magenta:.008,interpolation:'linear',cyan_keyframes:[{time:531,value:.013},{time:540,value:.026}],magenta_keyframes:[{time:532,value:.004},{time:545,value:.012}]};
r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
for(let i=531*60;i<score.frames.length;i++){
 const t=i/60,cyan=.013+.013*Math.max(0,Math.min(1,(t-531)/9)),magenta=.004+.008*Math.max(0,Math.min(1,(t-532)/13));
 for(let axis=0;axis<2;axis++){const suffix=axis?'im':'re',delta=(cyan/.013-1)*signals['cyan_'+suffix][i-first]+(magenta/.008-1)*signals['magenta_'+suffix][i-first];assert.ok(Math.abs(result.frames[i][axis]-score.frames[i][axis]-delta)<1e-12,`automated seed ${i}`)}
}
plan.outro_seed_gains.cyan_keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);
plan.outro_seed_gains.reference_cyan=0;r=await send(plan);assert.equal(r.status,409);
console.log('Outro seed HTTP: exact default, source-matched cyan/magenta through handoff and exit, unchanged other channels, reference guard passed.');
