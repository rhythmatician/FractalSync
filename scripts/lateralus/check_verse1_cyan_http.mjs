import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3326';
const [reference,meta,source]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json()),fetch(base+'/__verse1-cyan.json').then(r=>r.json())]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:reference.cues.map(([start],i)=>({start,end:reference.cues[i+1]?.[0]??reference.frames.length/reference.fps,lanes:[]}))};
const send=async gain=>{const r=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({...plan,verse1_cyan:{gain,reference_gain:.48}})});assert.ok(r.ok,await r.clone().text());return (await r.json()).frames};
assert.deepEqual(await send(.48),reference.frames);
const altered=await send(.96);let changed=0;
for(let i=0;i<altered.length;i++){const s=source.spans.find(x=>i>=x.first_frame&&i<x.end_frame_exclusive);for(let j=0;j<10;j++){if(s&&j<2){assert.ok(Math.abs(altered[i][j]-reference.frames[i][j]-.48*s.derivative[i-s.first_frame][j])<1e-14);if(altered[i][j]!==reference.frames[i][j])changed++;}else assert.equal(altered[i][j],reference.frames[i][j]);}}
assert.ok(changed>1000);const invalid=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({...plan,verse1_cyan:{gain:1,reference_gain:.48}})});assert.ok(!invalid.ok);
console.log(`Verse 1 cyan HTTP: exact default, ${changed} changed coordinate samples across both source spans, other channels unchanged, invalid gain rejected.`);
