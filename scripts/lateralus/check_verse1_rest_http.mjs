import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3331';
const [reference,meta,source]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json()),fetch(base+'/__verse1-rest.json').then(r=>r.json())]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:reference.cues.map(([start],i)=>({start,end:reference.cues[i+1]?.[0]??reference.frames.length/reference.fps,lanes:[]}))};
const send=async extra=>{const r=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({...plan,...extra})});assert.ok(r.ok,await r.clone().text());return (await r.json()).frames};
assert.deepEqual(await send({verse1_rest:{gain:.06,reference_gain:.06}}),reference.frames);
const controls={verse1_cyan:{gain:.96,reference_gain:.48},verse1_magenta:{gain:.28,reference_gain:.14},verse1_wander:{gain:.76,reference_gain:.38},verse1_articulation:{gain:1,reference_gain:.8}};
const a=await send(controls),both=await send({...controls,verse1_rest:{gain:.12,reference_gain:.06}});let changed=0;
for(let i=0;i<both.length;i++){const s=source.spans.find(x=>i>=x.first_frame&&i<x.end_frame_exclusive);for(let j=0;j<10;j++){if(s&&j<2){const delta=Math.min(.12*s.duration,.65)-Math.min(.06*s.duration,.65);assert.ok(Math.abs(both[i][j]-a[i][j]-delta*s.unit_response[i-s.first_frame][j])<1e-14);if(both[i][j]!==a[i][j])changed++;}else assert.equal(both[i][j],a[i][j]);}}
assert.ok(changed>0);const long=source.spans[0];for(let i=long.first_frame;i<long.end_frame_exclusive;i++)assert.deepEqual(both[i],a[i]);
const keyed=await send({verse1_rest:{gain:.06,reference_gain:.06,interpolation:'linear',keyframes:[{time:0,value:0},{time:300,value:.12}]}});for(const s of source.spans)for(let i=s.first_frame;i<s.end_frame_exclusive;i++)for(let j=0;j<2;j++){const delta=Math.min(.12*i/60/300*s.duration,.65)-Math.min(.06*s.duration,.65);assert.ok(Math.abs(keyed[i][j]-reference.frames[i][j]-delta*s.unit_response[i-s.first_frame][j])<1e-14);}
console.log(`Verse rest HTTP: exact default, ${changed} modified coordinates, capped long gap, keyed source and four-way composition.`);
