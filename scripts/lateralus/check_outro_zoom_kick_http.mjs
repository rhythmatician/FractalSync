import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3285';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__outro-zoom-kick.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),outro_zoom_kick:{gain:.32,reference_gain:.32}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.outro_zoom_kick.gain=.6;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const smooth=v=>{const x=Math.max(0,Math.min(1,v));return x*x*x*(10+x*(-15+6*x))};
for(let i=0;i<score.frames.length;i++){
 const row=e.zoom_frames[i-e.zoom_first_frame];let expected=score.frames[i][4];
 if(row){const a=row.kick_attack*(1-smooth((i/60-552.25)/12));expected*=Math.pow((1+.6*a)/(1+.32*a),row.transition_blend)}
 assert.ok(Math.abs(result.frames[i][4]-expected)<1e-12,`zoom ${i}`);
 assert.deepEqual(result.frames[i].filter((_,j)=>j!==4),score.frames[i].filter((_,j)=>j!==4));
}
plan.outro_zoom_kick={gain:.32,reference_gain:.32,interpolation:'linear',keyframes:[{time:531,value:.1},{time:540,value:.6}]};
r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
for(let i=e.zoom_first_frame;i<score.frames.length;i++){
 const row=e.zoom_frames[i-e.zoom_first_frame],t=i/60,a=row.kick_attack*(1-smooth((t-552.25)/12)),gain=.1+.5*Math.max(0,Math.min(1,(t-531)/9));
 const expected=score.frames[i][4]*Math.pow((1+gain*a)/(1+.32*a),row.transition_blend);assert.ok(Math.abs(result.frames[i][4]-expected)<1e-12,`automated zoom ${i}`);
}
plan.outro_zoom_kick.keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);
plan.outro_zoom_kick.reference_gain=0;r=await send(plan);assert.equal(r.status,409);
console.log('Outro zoom kick HTTP: exact default, source-matched gain, transition, unchanged other channels and reference guard passed.');
