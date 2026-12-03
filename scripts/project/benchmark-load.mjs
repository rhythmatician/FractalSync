// Reproducible authored-document IPC/compile measurement, not a realtime SLA.
// It creates no audio or frame bake and does not run media preparation.
import {performance} from 'node:perf_hooks';
import {ProjectEngine} from './project-files.mjs';
const count=Number(process.argv[2] || 20000);
if (!Number.isInteger(count) || count<2 || count>100000) throw Error('Use 2..100000 nodes.');
const engine=new ProjectEngine();
try {
  const project=await engine.request({op:'new',id:'benchmark-project',title:'Load benchmark',duration_seconds:600});
  project.routing.parameters[0].authored={kind:'envelope',interpolation:'septic',keys:Array.from({length:count},(_,i)=>({id:`zoom.node.${i}`,time:600*i/(count-1),value:1+(i%2)*.5}))};
  // A large declared but absent asset proves that opening authored state does
  // not need asset bytes. It is intentionally not a playable audio fixture.
  project.assets=[{id:'unresolved-audio',name:'Not needed to open.wav',media_type:'audio/wav',sha256:'0'.repeat(64),byte_length:512*1024*1024,location:'media/unresolved'}];
  const timings=[];
  for(let i=0;i<9;i++) { const start=performance.now();await engine.request({op:'load',project});timings.push(performance.now()-start); }
  const sorted=[...timings.slice(1)].sort((a,b)=>a-b);
  console.log(JSON.stringify({nodes:count,document_bytes:Buffer.byteLength(JSON.stringify(project)),declared_asset_bytes:project.assets[0].byte_length,first_ms:timings[0],warm_median_ms:(sorted[3]+sorted[4])/2,warm_min_ms:sorted[0],warm_max_ms:sorted.at(-1),measurement:'Node JSON request + Rust deserialize/validate/compile + normalized document response; no media preparation'},null,2));
} finally {engine.close();}
