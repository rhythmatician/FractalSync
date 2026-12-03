import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3332';
const [score,meta]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json())]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]}))};
const routing={low_full_scale:.7,high_gain:.55,hihat_gain:1.12,excursion_gain:1.28},rest={gain:.12,reference_gain:.06};
const send=async p=>{const r=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});assert.ok(r.ok,await r.clone().text());return (await r.json()).frames};
const a=await send({...plan,verse2_routing:routing}),b=await send({...plan,verse1_rest:rest}),both=await send({...plan,verse2_routing:routing,verse1_rest:rest});
let changed=0;for(let i=0;i<both.length;i++)for(let j=0;j<10;j++){assert.ok(Math.abs(both[i][j]-a[i][j]-b[i][j]+score.frames[i][j])<1e-12,`composition ${i}/${j}`);if(both[i][j]!==score.frames[i][j])changed++;}assert.ok(changed>1000);
console.log(`Verse2/rest HTTP: ${changed} changed samples, combined preview matches verified source composition.`);
