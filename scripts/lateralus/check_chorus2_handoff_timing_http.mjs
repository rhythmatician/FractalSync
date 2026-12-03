import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3312';
const [score,meta]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__chorus2-handoff-zoom.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),chorus2_handoff_zoom:{start_seconds:246.98,end_seconds:249.38,reference_start_seconds:246.98,reference_end_seconds:249.38}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.chorus2_handoff_zoom.start_seconds=245;plan.chorus2_handoff_zoom.end_seconds=250;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const ease=x=>{x=Math.max(0,Math.min(1,x));return x**4*(35+x*(-84+x*(70-20*x)))},zoom=(t,a,b)=>20*Math.exp(Math.log(3.4/20)*ease((t-a)/(b-a)));
for(let i=0;i<score.frames.length;i++){
 const expected=i>=14073&&i<16303?score.frames[i][4]*zoom(i/60,245,250)/zoom(i/60,246.98,249.38):score.frames[i][4];
 assert.ok(Math.abs(result.frames[i][4]-expected)<1e-11,`zoom ${i}`);assert.deepEqual(result.frames[i].filter((_,j)=>j!==4),score.frames[i].filter((_,j)=>j!==4));
}
const input=await fetch(base+'/__chorus2-zoom-inputs.json').then(r=>{assert.ok(r.ok);return r.json()});
Object.assign(plan.chorus2_handoff_zoom,{peak_zoom:24,solo_zoom:4,reference_peak_zoom:20,reference_solo_zoom:3.4});r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const smooth=x=>{x=Math.max(0,Math.min(1,x));return x**3*(10+x*(-15+6*x))};
const chain=(t,attack,start,end,peak,solo)=>{if(t<Math.min(start,246.98)){const age=t-231.02,bar=9*.705881/2,entrance=(1+.19*(1-smooth(age/.36)))**smooth(age/.7),kick=1+.24*attack*(1-smooth((age-bar)/.35)),push=smooth(age/bar)*smooth((247.93-t)/.85);return 1.35*entrance*kick*(peak/1.35)**push}if(t<start)return peak;if(t<end)return peak*(solo/peak)**ease((t-start)/(end-start));if(t<271.71)return solo;return solo*(1.35/solo)**smooth((t-271.71)/.7)};
for(let i=13862;i<16345;i++){const t=i/60,attack=i<input.end_frame_exclusive?input.kick_attack[i-input.first_frame]:0,expected=score.frames[i][4]*chain(t,attack,245,250,24,4)/chain(t,attack,246.98,249.38,20,3.4);assert.ok(Math.abs(result.frames[i][4]-expected)<1e-11,`endpoint zoom ${i}`)}
Object.assign(plan.chorus2_handoff_zoom,{post2_start_seconds:272.5,post2_end_seconds:273.2,reference_post2_start_seconds:271.71,reference_post2_end_seconds:272.41});r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const extended=(t,attack,start,end,peak,solo,postStart,postEnd)=>t<end?chain(t,attack,start,end,peak,solo):t<postStart?solo:solo*(1.35/solo)**smooth((t-postStart)/(postEnd-postStart));
for(let i=13862;i<17340;i++){const t=i/60,attack=i<input.end_frame_exclusive?input.kick_attack[i-input.first_frame]:0,expected=score.frames[i][4]*extended(t,attack,245,250,24,4,272.5,273.2)/extended(t,attack,246.98,249.38,20,3.4,271.71,272.41);assert.ok(Math.abs(result.frames[i][4]-expected)<1e-11,`post2 zoom ${i}`)}
plan.chorus2_handoff_zoom.solo_zoom=1;r=await send(plan);assert.equal(r.ok,false);
plan.chorus2_handoff_zoom.start_seconds=234;r=await send(plan);assert.equal(r.ok,false);plan.chorus2_handoff_zoom.reference_start_seconds=0;r=await send(plan);assert.equal(r.status,409);
console.log('Chorus 2 handoff timing HTTP: exact default, septic transition/plateaus, unchanged other channels, bounds/reference guards passed.');
