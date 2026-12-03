import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3305';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__bridge-anchor.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const lane=(value,reference_value)=>({value,reference_value});
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),bridge_anchor:{route_start:lane(-1.95,-1.95),route_span:lane(1.07,1.07),kick_target:lane(-1.425922026,-1.425922026)}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
for(const x of Object.values(plan.bridge_anchor))x.value=0;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();const sig=Object.fromEntries(e.signals.map(s=>[s.id,s.values]));
for(let i=0;i<score.frames.length;i++){const j=i-289*60,delta=j>=0&&j<5280?-(sig.anchor_re[j]+sig.held_anchor_re[j]):0;assert.ok(Math.abs(result.frames[i][0]-score.frames[i][0]-delta)<1e-12,`anchor ${i}`);assert.deepEqual(result.frames[i].slice(1),score.frames[i].slice(1))}
plan.bridge_anchor={route_start:{value:-1.95,reference_value:-1.95,interpolation:'linear',keyframes:[{time:289,value:-1.9},{time:371,value:-1.7}]},route_span:lane(1.02,1.07),kick_target:lane(-1.4,-1.425922026)};
r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const smooth=x=>{x=Math.max(0,Math.min(1,x));return x**3*(10+x*(-15+6*x))},smooth7=x=>{x=Math.max(0,Math.min(1,x));return x**4*(35+x*(-84+x*(70-20*x)))};
const anchor=(t,start,span,kick)=>{const age=Math.max(0,t-289),routeAge=age<50?age*41/50:41+(age-50)*42/33,route=start(t)+span*smooth(routeAge/83),ka=t-20327/60,align=smooth7((t-338+1.35)/1.35)*(1-smooth7((ka-.34)/.75));return route*(1-align)+kick*align};
const term=(t,start,span,kick)=>{if(t<290)return anchor(290,start,span,kick);if(t>=371)return anchor(371,start,span,kick)*(1-smooth((t-371)/6));const kc=20327/60,cue=[289,297,305,322,kc].filter(c=>c<=t).at(-1),mix=cue===kc?1:smooth((t-cue)/.7),current=anchor(t,start,span,kick)*mix+anchor(cue-1e-7,start,span,kick)*(1-mix),fade=smooth((t-370.5)/.5);return current*(1-fade)+anchor(371,start,span,kick)*fade};
const start=t=>-1.9+.2*Math.max(0,Math.min(1,(t-289)/82));
for(let i=289*60;i<377*60;i++){const t=i/60,delta=term(t,start,1.02,-1.4)-term(t,()=>-1.95,1.07,-1.425922026);assert.ok(Math.abs(result.frames[i][0]-score.frames[i][0]-delta)<1e-12,`keyed anchor ${i}`)}
plan.bridge_anchor.route_start.keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);plan.bridge_anchor.route_start.reference_value=0;r=await send(plan);assert.equal(r.status,409);
console.log('Bridge anchor HTTP: exact default, source-matched keyed route/held joins, other channels and reference guard passed.');
