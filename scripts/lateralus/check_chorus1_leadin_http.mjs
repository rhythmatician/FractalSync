import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3325';
const [reference,meta]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json())]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:reference.cues.map(([start],i)=>({start,end:reference.cues[i+1]?.[0]??reference.frames.length/reference.fps,lanes:[]}))};
const send=async p=>{const r=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});assert.ok(r.ok,await r.clone().text());return (await r.json()).frames};
const original=await send({...plan,chorus1_leadin_kick:{gain:.24,reference_gain:.24}});assert.deepEqual(original,reference.frames);
const altered=await send({...plan,chorus1_leadin_kick:{gain:.48,reference_gain:.24}});let changed=0;
for(let i=0;i<altered.length;i++)for(let j=0;j<10;j++){if(i>=9046&&i<9351&&j===4){if(altered[i][j]!==reference.frames[i][j])changed++;}else assert.equal(altered[i][j],reference.frames[i][j]);}
assert.ok(changed>0);assert.ok(Math.abs(altered[9350][4]-reference.frames[9350][4])<1e-10);
const mini={gain:.2,reference_gain:.045};const combined=await send({...plan,chorus1_leadin_kick:{gain:.48,reference_gain:.24},chorus1_kick_zoom:mini});
for(let i=9046;i<9351;i++)assert.equal(combined[i][4],altered[i][4]);
const bad=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({...plan,chorus1_leadin_kick:{gain:.48,reference_gain:.25}})});assert.equal(bad.status,409);
console.log(`Chorus 1 lead-in HTTP: exact default, ${changed} modified zoom frames, original handoff, mini-kick composition and reference guard.`);
