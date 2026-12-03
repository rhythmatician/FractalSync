import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3336';
const [score,meta]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json())]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]}))};
const send=async extra=>{const r=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({...plan,...extra})});assert.ok(r.ok,await r.clone().text());return (await r.json()).frames};
assert.deepEqual(await send({post2_join:{start_seconds:280,reference_start_seconds:280}}),score.frames);
const join={start_seconds:279,reference_start_seconds:280},arc={power:3,reference_power:2.1,end_angle:.35,reference_end_angle:.18};
const a=await send({post2_join:join}),b=await send({post2_arc:arc}),both=await send({post2_join:join,post2_arc:arc});let changed=0;
for(let i=0;i<both.length;i++)for(let j=0;j<10;j++){if(i>=16680&&i<16896&&j<2){assert.equal(both[i][j],a[i][j]);if(a[i][j]!==score.frames[i][j])changed++;}else assert.equal(both[i][j],b[i][j]);}
assert.ok(changed>10);assert.deepEqual(both[16896],b[16896]);assert.deepEqual(both[17340],score.frames[17340]);
console.log(`Post2 join HTTP: exact default, ${changed} join coordinates, arc composition and bridge target preserved.`);
