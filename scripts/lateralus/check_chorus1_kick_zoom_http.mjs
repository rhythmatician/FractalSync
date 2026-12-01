import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3322';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__chorus1-kick-zoom.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),chorus1_kick_zoom:{gain:.045,reference_gain:.045}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.chorus1_kick_zoom={gain:.045,reference_gain:.045,interpolation:'linear',keyframes:[{time:155,value:.03},{time:171,value:.09}]};r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const ease=x=>{x=Math.max(0,Math.min(1,x));return x**4*(35+x*(-84+x*(70-20*x)))},gain=t=>.03+.06*Math.max(0,Math.min(1,(t-155)/16)),s=e.settled;
const source=i=>{const j=i-s.first_frame;if(j<0||j>=s.baseline_zoom.length)return 0;const t=i/60,w=ease((t-155.84)/.8)*(1-ease((t-166.2)/.8));return s.baseline_zoom[j]*s.tracking_scale_factor[j]*s.kick_attack[j]*w*(gain(t)-.045)};
for(let i=0;i<score.frames.length;i++){
 let delta=0;if(i>=9351&&i<10248){const t=i/60,clock=(t>=166.2?t-ease((t-166.2)/4.6):t)*60,j=Math.floor(clock),f=clock-j;delta=source(j)*(1-f)+source(j+1)*f}
 assert.ok(Math.abs(result.frames[i][4]-score.frames[i][4]-delta)<1e-11,`zoom ${i}`);assert.deepEqual(result.frames[i].filter((_,j)=>j!==4),score.frames[i].filter((_,j)=>j!==4));
}
plan.chorus1_kick_zoom.keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);plan.chorus1_kick_zoom.reference_gain=0;r=await send(plan);assert.equal(r.status,409);
console.log('Chorus 1 kick HTTP: exact default, keyed source-time gain through retimed tail, unchanged other channels and guards passed.');
