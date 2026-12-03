import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3341';
const [score,meta]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json())]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]}))};
const send=async extra=>{const r=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({...plan,...extra})});assert.ok(r.ok,await r.clone().text());return (await r.json()).frames};
assert.deepEqual(await send({chorus1_timeline:{}}),score.frames);
const gain=.00016*.42;const timeline={interpolation:'linear',mini_low:[{time:150,value:gain},{time:171,value:gain*4}]},kick={gain:.3,reference_gain:.045};const a=await send({chorus1_timeline:timeline}),both=await send({chorus1_timeline:timeline,chorus1_kick_zoom:kick});let changed=0,tail=0;
for(let i=0;i<both.length;i++){for(const j of [0,1]){assert.ok(Math.abs(both[i][j]-a[i][j])<1e-12);if(a[i][j]!==score.frames[i][j]){changed++;if(i>=9972&&i<10248)tail++;}}for(const j of [2,3,5,6,7,8])assert.equal(both[i][j],score.frames[i][j]);}assert.ok(changed>100);assert.ok(tail>0);
console.log(`Chorus1 timeline HTTP: exact default, ${changed} keyed seed coordinates, ${tail} retimed-tail samples and joint kick.`);
