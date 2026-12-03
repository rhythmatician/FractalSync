import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3317';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__outro-zoom-kick.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),outro_pullback:{pullback_start:533,pullback_duration:31.25,exit_start:546,exit_duration:18.25}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.outro_pullback={pullback_start:532,pullback_duration:30,exit_start:545,exit_duration:18};plan.outro_zoom_kick={gain:.24,reference_gain:.32};r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const clamp=x=>Math.max(0,Math.min(1,x)),smooth=x=>{x=clamp(x);return x**3*(10+x*(-15+6*x))},factors=(t,start,duration,exitStart,exitDuration)=>{const remaining=clamp(1-(t-start)/duration),pull=smooth(1-remaining**3),p=clamp((t-exitStart)/exitDuration),exit=p*p*(3-2*p);return (1.05/2.4)**pull*(.32/1.05)**exit};
for(let i=0;i<score.frames.length;i++){
 const t=i/60,row=e.zoom_frames[i-e.zoom_first_frame];let expected=score.frames[i][4];
 if(row){const blend=smooth((t-531)/.7),a=row.kick_attack*(1-smooth((t-552.25)/12));expected*=((1+.24*a)/(1+.32*a))**row.transition_blend;expected*=(factors(t,532,30,545,18)/factors(t,533,31.25,546,18.25))**blend;}
 assert.ok(Math.abs(result.frames[i][4]-expected)<1e-12,`zoom ${i}`);assert.deepEqual(result.frames[i].filter((_,j)=>j!==4),score.frames[i].filter((_,j)=>j!==4));
}
plan.outro_pullback.exit_duration=0;r=await send(plan);assert.equal(r.ok,false);
console.log('Outro pullback HTTP: exact default, original factor timing composed with kick, unchanged other channels and bounds guard passed.');
