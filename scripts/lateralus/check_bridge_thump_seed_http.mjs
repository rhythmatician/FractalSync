import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3304';
const [score,meta,e,trace]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__bridge-thump-seed.json','/__bridge-six-seed.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),bridge_thump_seed:{gain:.365,reference_gain:.365}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.bridge_thump_seed.gain=0;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();const sig=Object.fromEntries(trace.signals.map(s=>[s.id,s.values]));
for(let i=0;i<score.frames.length;i++){const j=i-289*60,delta=j>=0&&j<5280?-(sig.thump_re[j]+sig.held_thump_re[j]):0;assert.ok(Math.abs(result.frames[i][0]-score.frames[i][0]-delta)<1e-12,`thump ${i}`);assert.deepEqual(result.frames[i].slice(1),score.frames[i].slice(1))}
plan.bridge_thump_seed={gain:.365,reference_gain:.365,interpolation:'linear',keyframes:[{time:289,value:0},{time:338,value:4},{time:377,value:10}]};r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const smooth=x=>{x=Math.max(0,Math.min(1,x));return x**3*(10+x*(-15+6*x))},smooth7=x=>{x=Math.max(0,Math.min(1,x));return x**4*(35+x*(-84+x*(70-20*x)))};
const gain=t=>t<=289?0:t<338?4*(t-289)/49:t<377?4+6*(t-338)/39:10;
const term=(t,attack,g)=>{const age=t-20327/60,align=smooth7((t-338+1.35)/1.35)*(1-smooth7((age-.34)/.75)),excess=Math.max(0,attack-.12),armed=smooth7((age+.22)/.17),weight=t>=290?1-smooth((t-370.5)/.5):0;return Math.min(g*excess*smooth(excess/.035),.074)*armed*align*weight};let cap=0;
for(let i=0;i<e.bridge_attack.length;i++){const frame=e.first_frame+i,t=frame/60,attack=e.bridge_attack[i],delta=term(t,attack,gain(t))-term(t,attack,.365);if(gain(t)*Math.max(0,attack-.12)*smooth(Math.max(0,attack-.12)/.035)>.074)cap++;assert.ok(Math.abs(result.frames[frame][0]-score.frames[frame][0]-delta)<1e-12,`keyed thump ${frame}`)}
assert.ok(cap>0,'test must exercise cap');plan.bridge_thump_seed.keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);plan.bridge_thump_seed.reference_gain=0;r=await send(plan);assert.equal(r.status,409);
console.log(`Bridge thump HTTP: exact default, recorded source and keyed nonlinear cap (${cap} samples), other channels/guards passed.`);
