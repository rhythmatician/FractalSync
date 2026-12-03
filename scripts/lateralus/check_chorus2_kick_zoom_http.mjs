import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3320';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__chorus2-kick-zoom.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),chorus2_kick_zoom:{gain:.24,reference_gain:.24}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.pre2_guitar_zoom={gain:.42,reference_gain:.21};plan.chorus2_handoff_zoom={start_seconds:246.98,end_seconds:249.38,reference_start_seconds:246.98,reference_end_seconds:249.38,peak_zoom:18};r=await send(plan);assert.ok(r.ok,await r.clone().text());const composed=(await r.json()).frames;
plan.chorus2_kick_zoom={gain:.24,reference_gain:.24,interpolation:'linear',keyframes:[{time:229,value:.3},{time:235,value:.6}]};r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const smooth=x=>{x=Math.max(0,Math.min(1,x));return x**3*(10+x*(-15+6*x))},bar=9*.705881/2,p=e.pre.prechorus2,s=e.chorus;
for(let i=0;i<score.frames.length;i++){
 let expected=composed[i][4];if(i>=13748&&i<14073){const t=i/60,g=.3+.3*Math.max(0,Math.min(1,(t-229)/6)),response=i<p.end_frame_exclusive?p.kick_attack[i-p.first_frame]*p.kick_gain[i-p.first_frame]/.24:s.kick_attack[i-s.first_frame]*(1-smooth((t-231.02-bar)/.35));expected*=(1+g*response)/(1+.24*response)}
 assert.ok(Math.abs(result.frames[i][4]-expected)<1e-11,`kick zoom ${i}`);assert.deepEqual(result.frames[i].filter((_,j)=>j!==4),composed[i].filter((_,j)=>j!==4));
}
plan.chorus2_kick_zoom.keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);plan.chorus2_kick_zoom.reference_gain=0;r=await send(plan);assert.equal(r.status,409);
console.log('Chorus 2 kick HTTP: exact default, keyed cross-cue response, guitar/chorus composition and guards passed.');
