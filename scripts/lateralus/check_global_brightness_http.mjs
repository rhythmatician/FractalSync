import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3235';
const [score,meta,evidence]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__global-brightness-splines.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const curves=evidence.segments.map(({interpolation,keyframes,reference_keyframes})=>({interpolation,keyframes,reference_keyframes}));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),global_brightness:curves};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames,'unchanged global curves must be bit-exact');
const changed=structuredClone(plan);changed.global_brightness[0].keyframes.splice(1,0,{time:330,value:.49});r=await send(changed);assert.ok(r.ok,await r.clone().text());result=await r.json();
let count=0;for(let i=0;i<score.frames.length;i++){const d=result.frames[i][7]-score.frames[i][7];if(d!==0){count++;assert.ok(i/60>=289.5&&i/60<371.7)}assert.deepEqual(result.frames[i].filter((_,j)=>j!==7),score.frames[i].filter((_,j)=>j!==7));}assert.ok(count>1000);
const human=structuredClone(plan);human.global_brightness[1].keyframes.splice(1,0,{time:399,value:.94});r=await send(human);assert.ok(r.ok,await r.clone().text());const humanResult=await r.json();assert.notEqual(humanResult.frames[399*60][7],score.frames[399*60][7]);assert.equal(humanResult.frames[400*60][7],score.frames[400*60][7]);
const [a,b]=human.global_brightness[1].reference_keyframes.map(k=>k.value),u=.5,h=1,m0=b-a,m1=(b-a)/2;
const editedValue=(2*u**3-3*u*u+1)*a+(u**3-2*u*u+u)*h*m0+(-2*u**3+3*u*u)*.94+(u**3-u*u)*h*m1;
const originalValue=a+(b-a)*(2*.25-.25**2),frame=roundFrame(398.5);
function roundFrame(t){return Math.round(t*score.fps)}
assert.ok(Math.abs(humanResult.frames[frame][7]-(score.frames[frame][7]+editedValue-originalValue))<1e-12,'Human preview matches displayed Hermite curve');
const invalid=structuredClone(changed);invalid.global_brightness[0].reference_keyframes[0].value+=.1;r=await send(invalid);assert.equal(r.status,409,'tampered reference rejected');
const edge=structuredClone(plan);edge.global_brightness[0].keyframes[0].value+=.1;r=await send(edge);assert.equal(r.ok,false,'changing a locked endpoint must reject');
const conflict=structuredClone(changed);const scene=conflict.scenes.find(s=>s.start===305);scene.lanes.push({parameter:'brightness',keyframes:[{time:310,value:.1}]});r=await send(conflict);assert.equal(r.ok,false,'overlapping scene edit rejected');
console.log(`Global brightness HTTP: bit-exact defaults, ${count} edited frames, source and overlap guards passed.`);
