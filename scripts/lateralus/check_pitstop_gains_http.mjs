import assert from 'node:assert/strict';
const base=process.argv[2]??'http://127.0.0.1:3289';
const [score,meta,e]=await Promise.all(['/__rehearsal.json','/__choreography-metadata','/__pitstop-gains.json'].map(path=>fetch(base+path).then(r=>{assert.ok(r.ok);return r.json()})));
const plan={version:1,reference_sha256:meta.reference_sha256,bands_sha256:meta.bands_sha256,scenes:score.cues.map(([start],i)=>({start,end:score.cues[i+1]?.[0]??score.frames.length/score.fps,lanes:[]})),pitstop_gains:{cyan:.03,magenta:.022,reference_cyan:.03,reference_magenta:.022}};
const send=p=>fetch(base+'/__choreography-preview',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(p)});
let r=await send(plan);assert.ok(r.ok,await r.clone().text());let result=await r.json();assert.deepEqual(result.frames,score.frames);
plan.pitstop_gains.cyan=3;plan.pitstop_gains.magenta=2.2;r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();
const inside=(x,y)=>{const q=(x-.25)**2+y*y;return q*(q+x-.25)<=y*y/4};let clipped=0;
for(let i=0;i<score.frames.length;i++){
 const row=i>=e.first_frame&&i<e.first_frame+420?e.frames[i-e.first_frame]:null;
 let expected=score.frames[i].slice(0,2);
 if(row){const delta=row.cyan_request.map((v,j)=>v*100+row.magenta_request[j]*100);let factor=1;for(let j=0;j<18;j++)if(inside(row.authored[0]+factor*delta[0],row.authored[1]+factor*delta[1]))factor*=.5;if(factor<1)clipped++;expected=expected.map((v,j)=>v+row.authored[j]+factor*delta[j]-row.final[j]);assert.ok(!inside(...expected));}
 for(let axis=0;axis<2;axis++)assert.ok(Math.abs(result.frames[i][axis]-expected[axis])<1e-12,`seed ${axis} ${i}`);
 assert.deepEqual(result.frames[i].slice(2),score.frames[i].slice(2));
}
assert.ok(clipped>0,'test must exercise joint limiter');
plan.pitstop_gains={cyan:.03,magenta:.022,reference_cyan:.03,reference_magenta:.022,interpolation:'linear',cyan_keyframes:[{time:432,value:.03},{time:436,value:3}],magenta_keyframes:[{time:433,value:.022},{time:438,value:2.2}]};
r=await send(plan);assert.ok(r.ok,await r.clone().text());result=await r.json();let keyedClipped=0;
for(let i=0;i<420;i++){
 const row=e.frames[i],t=(e.first_frame+i)/60,c=.03+2.97*Math.max(0,Math.min(1,(t-432)/4)),m=.022+2.178*Math.max(0,Math.min(1,(t-433)/5));
 const delta=row.cyan_request.map((v,j)=>v*c/.03+row.magenta_request[j]*m/.022);let factor=1;for(let j=0;j<18;j++)if(inside(row.authored[0]+factor*delta[0],row.authored[1]+factor*delta[1]))factor*=.5;if(factor<1)keyedClipped++;
 for(let axis=0;axis<2;axis++){const expected=score.frames[e.first_frame+i][axis]+row.authored[axis]+factor*delta[axis]-row.final[axis];assert.ok(Math.abs(result.frames[e.first_frame+i][axis]-expected)<1e-12,`keyed seed ${i}`)}
}
assert.ok(keyedClipped>0,'keyed test must exercise limiter');plan.pitstop_gains.cyan_keyframes.reverse();r=await send(plan);assert.equal(r.ok,false);
plan.pitstop_gains.reference_cyan=0;r=await send(plan);assert.equal(r.status,409);
console.log(`Pit-stop HTTP: exact default, joint limiter exercised on ${clipped} frames, outside cardioid, other channels unchanged, reference guarded.`);
