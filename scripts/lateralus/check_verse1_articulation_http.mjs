import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3330';
const [reference,meta,source]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json()),fetch(base+'/__verse1-articulation.json').then(r=>r.json())]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:reference.cues.map(([start],i)=>({start,end:reference.cues[i+1]?.[0]??reference.frames.length/reference.fps,lanes:[]}))};
const send=async extra=>{const r=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({...plan,...extra})});assert.ok(r.ok,await r.clone().text());return (await r.json()).frames};
assert.deepEqual(await send({verse1_articulation:{gain:.8,reference_gain:.8}}),reference.frames);
const controls={verse1_cyan:{gain:.96,reference_gain:.48},verse1_magenta:{gain:.28,reference_gain:.14},verse1_wander:{gain:.76,reference_gain:.38}};
const a=await send(controls), both=await send({...controls,verse1_articulation:{gain:1,reference_gain:.8}});let changed=0;
for(let i=0;i<both.length;i++){const s=source.spans.find(x=>i>=x.first_frame&&i<x.end_frame_exclusive);for(let j=0;j<10;j++){if(s&&j<2){const k=i-s.first_frame,expected=.2*s.linear[k][j]+.16*s.quadratic[k][j]+.2*(.48*s.cyan_cross[k][j]+.14*s.magenta_cross[k][j]+.38*s.wander_cross[k][j]);assert.ok(Math.abs(both[i][j]-a[i][j]-expected)<1e-14);if(both[i][j]!==a[i][j])changed++;}else assert.equal(both[i][j],a[i][j]);}}
assert.ok(changed>1000);
const keyed=await send({...controls,verse1_articulation:{gain:.8,reference_gain:.8,interpolation:'linear',keyframes:[{time:0,value:0},{time:300,value:1}]}});for(const s of source.spans)for(let i=s.first_frame;i<s.end_frame_exclusive;i++){const g=i/60/300,k=i-s.first_frame;for(let j=0;j<2;j++){const expected=(g-.8)*s.linear[k][j]+(g*(g-1)+.16)*s.quadratic[k][j]+(g-.8)*(.48*s.cyan_cross[k][j]+.14*s.magenta_cross[k][j]+.38*s.wander_cross[k][j]);assert.ok(Math.abs(keyed[i][j]-a[i][j]-expected)<1e-14);}}
console.log(`Verse 1 articulation HTTP: exact default, ${changed} modified coordinates, keyed quadratic and four-way interaction.`);
