import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3328';
const [reference,meta,source]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json()),fetch(base+'/__verse1-magenta.json').then(r=>r.json())]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:reference.cues.map(([start],i)=>({start,end:reference.cues[i+1]?.[0]??reference.frames.length/reference.fps,lanes:[]}))};
const send=async extra=>{const r=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({...plan,...extra})});assert.ok(r.ok,await r.clone().text());return (await r.json()).frames};
assert.deepEqual(await send({verse1_magenta:{gain:.14,reference_gain:.14}}),reference.frames);
const cyan={gain:.96,reference_gain:.48}, magenta={gain:.28,reference_gain:.14};const a=await send({verse1_cyan:cyan}),b=await send({verse1_magenta:magenta}),both=await send({verse1_cyan:cyan,verse1_magenta:magenta});let changed=0;
for(let i=0;i<both.length;i++){const s=source.spans.find(x=>i>=x.first_frame&&i<x.end_frame_exclusive);for(let j=0;j<10;j++){if(s&&j<2){assert.ok(Math.abs(b[i][j]-reference.frames[i][j]-.14*s.derivative[i-s.first_frame][j])<1e-14);assert.ok(Math.abs(both[i][j]-a[i][j]-b[i][j]+reference.frames[i][j])<1e-14);if(b[i][j]!==reference.frames[i][j])changed++;}else assert.equal(both[i][j],reference.frames[i][j]);}}
assert.ok(changed>1000);
const keyed=await send({verse1_magenta:{gain:.14,reference_gain:.14,interpolation:'linear',keyframes:[{time:0,value:0},{time:300,value:.28}]}});for(const s of source.spans)for(let i=s.first_frame;i<s.end_frame_exclusive;i++)for(let j=0;j<2;j++)assert.ok(Math.abs(keyed[i][j]-reference.frames[i][j]-(.28*i/60/300-.14)*s.derivative[i-s.first_frame][j])<1e-14);
console.log(`Verse 1 magenta HTTP: exact default, ${changed} modified coordinates, keyed source and cyan composition.`);
