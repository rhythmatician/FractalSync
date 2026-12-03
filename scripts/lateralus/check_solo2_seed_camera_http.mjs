import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3437';const [score,meta]=await Promise.all(['/__rehearsal.json','/__choreography-metadata'].map(async p=>{let r=await fetch(base+p);assert.ok(r.ok);return r.json()}));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]}))};
const source={solo2_gains:{cyan:{gain:.0028,reference_gain:.0014},magenta:{gain:.01,reference_gain:.005},radial:{gain:.008,reference_gain:.004}},pitstop_gains:{cyan:.045,magenta:.011,reference_cyan:.03,reference_magenta:.022}};
const camera={solo2_zoom:{target:3.9,reference_target:3.7},solo2_rotation:{rate:.47,reference_rate:.46}};
const send=async obj=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(obj)});
async function frames(extra){let r=await send({...plan,...extra});assert.ok(r.ok,await r.clone().text());return(await r.json()).frames;}
const [seed,cam,joint]=await Promise.all([frames(source),frames(camera),frames({...source,...camera})]);let c=0,camCount=0;
for(let i=0;i<joint.length;i++){for(let k=0;k<2;k++){assert.equal(joint[i][k],seed[i][k]);if(joint[i][k]!==score.frames[i][k])c++;}for(let k=2;k<10;k++){assert.equal(joint[i][k],cam[i][k]);if(joint[i][k]!==score.frames[i][k])camCount++;}}
assert.ok(c>500&&camCount>500);
const bad=structuredClone({...plan,...source,...camera});bad.scenes.find(s=>s.start===449.97).lanes.push({parameter:'seed_real',keyframes:[{time:451,value:.1}]});let r=await send(bad);assert.equal(r.ok,false);
console.log(`Solo2 authenticated seed/pitstop and camera compose: ${c} seed, ${camCount} camera samples; later-c conflict retained.`);
