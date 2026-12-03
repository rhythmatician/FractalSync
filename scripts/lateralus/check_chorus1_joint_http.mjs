import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3323';
const [reference,meta]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json())]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:reference.cues.map(([start],i)=>({start,end:reference.cues[i+1]?.[0]??reference.frames.length/reference.fps,lanes:[]}))};
const defaults={approach_orbit:.00008*.44,approach_low:.00008*.42,approach_high:.00008*.32,mini_orbit:.00016*.44,mini_low:.00016*.42,mini_high:.00016*.32};
const send=async p=>{const r=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});assert.ok(r.ok,await r.clone().text());return (await r.json()).frames};
const seed={...defaults,mini_low:defaults.mini_low*4},kick={gain:.3,reference_gain:.045};
const a=await send({...plan,chorus1_gains:seed}),b=await send({...plan,chorus1_kick_zoom:kick}),both=await send({...plan,chorus1_gains:seed,chorus1_kick_zoom:kick});
let interaction=0,tail=0;
for(let i=0;i<reference.frames.length;i++){
 for(const j of [0,1,9])assert.ok(Math.abs(both[i][j]-a[i][j])<1e-12,`seed/rotation ${i}`);
 for(const j of [2,3,5,6,7,8])assert.equal(both[i][j],reference.frames[i][j]);
 interaction=Math.max(interaction,Math.abs(both[i][4]-a[i][4]-b[i][4]+reference.frames[i][4]));if(i>=9972&&i<10248&&Math.abs(both[i][4]-reference.frames[i][4])>1e-10)tail++;
}
assert.ok(interaction>1e-9,`joint replay must retain nonlinear interaction ${interaction}`);assert.ok(tail>0,'joint edit must survive retimed exit');
console.log(`Chorus 1 joint HTTP: coupled seed/kick, nonlinear interaction ${interaction}, retimed exit ${tail} frames, other channels preserved.`);
