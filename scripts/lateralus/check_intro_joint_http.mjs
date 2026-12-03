import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3324';
const [reference,meta]=await Promise.all([fetch(base+'/__rehearsal.json').then(r=>r.json()),fetch(base+'/__choreography-metadata').then(r=>r.json())]);
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,scenes:reference.cues.map(([start],i)=>({start,end:reference.cues[i+1]?.[0]??reference.frames.length/reference.fps,lanes:[]}))};
const angle={start_angle:1.06,reference_start_angle:1.06},radial={gain:.19,reference_gain:.19};
const send=async p=>{const r=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});assert.ok(r.ok,await r.clone().text());return (await r.json()).frames};
const zero=await send({...plan,intro_angle:angle,intro_seed_radial:radial});
assert.deepEqual(zero,reference.frames,'default must preserve approved score exactly');
const a=await send({...plan,intro_angle:{...angle,start_angle:.9}});
const b=await send({...plan,intro_seed_radial:{...radial,gain:.38}});
const both=await send({...plan,intro_angle:{...angle,start_angle:.9},intro_seed_radial:{...radial,gain:.38}});
let interaction=0,changed=0;
for(let i=0;i<reference.frames.length;i++){
 for(let j=0;j<reference.frames[i].length;j++){
  if(j<2){interaction=Math.max(interaction,Math.abs(both[i][j]-a[i][j]-b[i][j]+reference.frames[i][j]));if(i>=4405)assert.equal(both[i][j],reference.frames[i][j]);if(Math.abs(both[i][j]-reference.frames[i][j])>1e-10)changed++;}
  else assert.equal(both[i][j],reference.frames[i][j]);
 }
}
assert.ok(changed>1000);assert.ok(interaction>1e-8,`polar interaction ${interaction}`);
const bad=await fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({...plan,intro_angle:{...angle,start_angle:Math.PI}})});assert.ok(!bad.ok,'invalid angle rejected');
console.log(`Intro joint HTTP: exact default, ${changed} changed coordinate samples, polar interaction ${interaction}, landing and other channels unchanged.`);
