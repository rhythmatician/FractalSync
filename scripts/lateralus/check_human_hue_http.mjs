import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3349';
const [score,meta]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json())]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]}))};
const request=human_hue=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({...plan,human_hue})});
let r=await request({blue:.5,reference_blue:.5,orange:.4,reference_orange:.4});assert.ok(r.ok,await r.clone().text());let out=await r.json();assert.deepEqual(out.frames,score.frames);assert.equal(out.presentation?.human_hue,undefined);
r=await request({blue:.6,reference_blue:.5,orange:.3,reference_orange:.4});assert.ok(r.ok,await r.clone().text());out=await r.json();assert.deepEqual(out.frames,score.frames);assert.deepEqual(out.presentation.human_hue,{blue:.6,orange:.3});
r=await request({blue:1.1,reference_blue:.5,orange:.4,reference_orange:.4});assert.ok(!r.ok);console.log('Human hue HTTP: default bypass, edited continuous-time overlay, unchanged score and bounds.');
