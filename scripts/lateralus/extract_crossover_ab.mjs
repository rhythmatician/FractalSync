// Extract server-calibrated crossover signals for the isolated comparison.
// Usage: node extract_crossover_ab.mjs SERVER OUTPUT_JSON
import {writeFile} from 'node:fs/promises';
const server=process.argv[2], output=process.argv[3];
const [score,meta]=await Promise.all([fetch(server+'/__rehearsal.json').then(r=>r.json()),fetch(server+'/__choreography-metadata').then(r=>r.json())]);
if(!meta.crossover_available)throw Error(meta.crossover_error);
const lane=(parameter,source)=>({parameter,routes:[{source,gain:1,reference_gain:0,center:0}]});
const keyframes=(a,b)=>[{time:0,value:a},{time:203.55,value:a},{time:204.2,value:b},{time:230.37,value:b},{time:231.02,value:a}];
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,audio_sha256:meta.audio_sha256,
  scenes:[{start:203.55,end:231.02,lanes:[lane('seed_real','low_rms'),lane('seed_imag','mid_rms'),lane('brightness','high_rms')]}],
  crossovers:{low_hz:{interpolation:'quintic',keyframes:keyframes(180,550)},high_hz:{interpolation:'quintic',keyframes:keyframes(1600,3200)},
    low_gain:{keyframes:[]},mid_gain:{keyframes:[]},high_gain:{keyframes:[]}}};
const response=await fetch(server+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(plan)});
if(!response.ok)throw Error(await response.text());
const preview=await response.json();
const values=preview.frames.map((frame,i)=>[frame[0]-score.frames[i][0],frame[1]-score.frames[i][1],frame[7]-score.frames[i][7]]);
await writeFile(output,JSON.stringify({reference_sha256:meta.reference_sha256,audio_sha256:meta.audio_sha256,fps:score.fps,values}));
console.log(`Extracted ${values.length} calibrated crossover samples`);
