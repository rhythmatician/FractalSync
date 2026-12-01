import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3224';
const [reference,meta]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json())]);
assert.equal(meta.chorus1_gains_available,true);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:reference.cues.map(([start],i)=>({start,end:reference.cues[i+1]?.[0]??reference.frames.length/reference.fps,lanes:[]}))};
const defaults={approach_orbit:.00008*.44,approach_low:.00008*.42,approach_high:.00008*.32,mini_orbit:.00016*.44,mini_low:.00016*.42,mini_high:.00016*.32};
async function send(p){return fetch(base+'/__choreography-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)})}
let response=await send({...plan,chorus1_gains:defaults});assert.ok(response.ok,await response.clone().text());let result=await response.json();assert.deepEqual(result.frames,reference.frames,'default gains must reproduce the exact reference');
response=await send({...plan,chorus1_gains:{...defaults,mini_low:defaults.mini_low*1.5}});assert.ok(response.ok,await response.clone().text());result=await response.json();let changed=0;for(let i=0;i<result.frames.length;i++)if(JSON.stringify(result.frames[i])!==JSON.stringify(reference.frames[i]))changed++;assert.ok(changed>0);
const collision=structuredClone(plan);collision.scenes[5].lanes.push({parameter:'seed_real',keyframes:[{time:153,value:.1}],routes:[]});collision.chorus1_gains={...defaults,mini_low:defaults.mini_low*1.5};response=await send(collision);assert.equal(response.ok,false,'overlapping seed edits must fail clearly');
console.log(`Chorus 1 HTTP: default exact, edited ${changed} frames, overlap rejected.`);
