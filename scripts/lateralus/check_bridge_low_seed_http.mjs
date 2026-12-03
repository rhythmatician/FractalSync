import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3303';
const [score,meta,e,trace]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__bridge-low-seed.json','/__bridge-six-seed.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const lane=(gain,reference_gain)=>({gain,reference_gain});
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),bridge_low_seed:{quiet:lane(.005,.005),kick:lane(.045,.045)}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.bridge_low_seed.quiet.gain=.01;plan.bridge_low_seed.kick.gain=.09;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();const sig=Object.fromEntries(trace.signals.map(s=>[s.id,s.values]));
for(let i=0;i<score.frames.length;i++){const j=i-289*60,delta=j>=0&&j<5280?sig.low_re[j]+sig.held_low_re[j]:0;assert.ok(Math.abs(result.frames[i][0]-score.frames[i][0]-delta)<1e-12,`low ${i}`);assert.deepEqual(result.frames[i].slice(1),score.frames[i].slice(1))}
plan.bridge_low_seed={quiet:{gain:.005,reference_gain:.005,interpolation:'linear',keyframes:[{time:289,value:.002},{time:320,value:.009},{time:377,value:.004}]},kick:{gain:.045,reference_gain:.045,interpolation:'linear',keyframes:[{time:289,value:.01},{time:340,value:.06},{time:377,value:.02}]}};
r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const smooth=x=>{x=Math.max(0,Math.min(1,x));return x**3*(10+x*(-15+6*x))};const smooth7=x=>{x=Math.max(0,Math.min(1,x));return x**4*(35+x*(-84+x*(70-20*x)))};
const quiet=t=>t<=289?.002:t<320?.002+.007*(t-289)/31:t<377?.009-.005*(t-320)/57:.004;
const kick=t=>t<=289?.01:t<340?.01+.05*(t-289)/51:t<377?.06-.04*(t-340)/37:.02;
const evalAt=(t,low,g)=>g(t)*low*(1-smooth7((t-338+1.35)/1.35)*(1-smooth7((t-20327/60-.34)/.75)));
const term=(t,i,q,k)=>{const low=f=>e.low[f-e.first_frame];if(t<290)return evalAt(290,low(290*60),q);const end=()=>evalAt(371,low(371*60),k);if(t>=371)return end()*(1-smooth((t-371)/6));const kc=20327/60,cue=[289,297,305,322,kc].filter(c=>c<=t).at(-1),mix=cue===kc?1:smooth((t-cue)/.7),current=evalAt(t,low(i),cue===kc?k:q)*mix+evalAt(cue-1e-7,low(i),q)*(1-mix),fade=smooth((t-370.5)/.5);return current*(1-fade)+end()*fade};
for(let i=289*60;i<377*60;i++){const t=i/60,delta=term(t,i,quiet,kick)-term(t,i,()=>.005,()=>.045);assert.ok(Math.abs(result.frames[i][0]-score.frames[i][0]-delta)<1e-12,`keyed low ${i}`)}
plan.bridge_low_seed.quiet.keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);plan.bridge_low_seed.quiet.reference_gain=0;r=await send(plan);assert.equal(r.status,409);
console.log('Bridge low HTTP: exact default, fixed/keyed source-time low through cue holds and Swing fade, unchanged channels and guards passed.');
