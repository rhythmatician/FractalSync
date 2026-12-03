import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3302';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__bridge-six-seed.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),bridge_six_seed:{gain:.004,reference_gain:.004}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.bridge_six_seed.gain=.008;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();const sig=Object.fromEntries(e.signals.map(s=>[s.id,s.values]));
for(let i=0;i<score.frames.length;i++){
 const j=i-289*60,delta=j>=0&&j<5280?sig.pulse_re[j]+sig.held_pulse_re[j]:0;
 assert.ok(Math.abs(result.frames[i][0]-score.frames[i][0]-delta)<1e-12,`pulse ${i}`);assert.deepEqual(result.frames[i].slice(1),score.frames[i].slice(1));
}
plan.bridge_six_seed={gain:.004,reference_gain:.004,interpolation:'linear',keyframes:[{time:289,value:.002},{time:320,value:.008},{time:377,value:.003}]};
r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const smooth=x=>{x=Math.max(0,Math.min(1,x));return x**3*(10+x*(-15+6*x))};const smooth7=x=>{x=Math.max(0,Math.min(1,x));return x**4*(35+x*(-84+x*(70-20*x)))};
const gain=t=>t<=289?.002:t<320?.002+.006*(t-289)/31:t<377?.008-.005*(t-320)/57:.003;
const at=(t,g)=>g*(.5+.5*Math.cos(2*Math.PI*((t-289)/(.705881/2))/6))**6*(1-smooth7((t-338+1.35)/1.35)*(1-smooth7((t-20327/60-.34)/.75)));
const term=(t,g)=>{if(t<290)return at(290,g(290));if(t>=371)return at(371,g(371))*(1-smooth((t-371)/6));const kick=20327/60,cue=[289,297,305,322,kick].filter(c=>c<=t).at(-1),mix=cue===kick?1:smooth((t-cue)/.7),current=at(t,g(t))*mix+at(cue-1e-7,g(cue-1e-7))*(1-mix),fade=smooth((t-370.5)/.5);return current*(1-fade)+at(371,g(371))*fade};
for(let i=289*60;i<377*60;i++){const t=i/60,delta=term(t,gain)-term(t,()=>.004);assert.ok(Math.abs(result.frames[i][0]-score.frames[i][0]-delta)<1e-12,`keyed pulse ${i}`)}
plan.bridge_six_seed.keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);plan.bridge_six_seed.reference_gain=0;r=await send(plan);assert.equal(r.status,409);
console.log('Bridge six HTTP: exact default, fixed/keyed source-time pulse through holds and handoffs, unchanged other channels, reference guard passed.');
