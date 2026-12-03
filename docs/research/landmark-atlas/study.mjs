// Research diagnostic only. Run: node docs/research/landmark-atlas/study.mjs
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';

const expected = [
  {
    "name": "spiral-branch-landmark.json",
    "sha": "d2881dd86df40db3110b584e57a03ee22dffebd4"
  },
  {
    "name": "seeded-causal-spiral-assessment.json",
    "sha": "9ef0f6df57bfdbe1e31a306471eba1ec839403df"
  },
  {
    "name": "seeded-causal-spiral-case.json",
    "sha": "840c3a5c7eacf116b85f41500e5f4c47f7941d66"
  }
];
const inputs = expected.map(({name,sha})=>{
  const bytes=readFileSync(new URL('../lateralus/'+name,import.meta.url));
  const actual=createHash('sha1').update('blob '+bytes.length+'\0').update(bytes).digest('hex');
  if(actual!==sha)throw Error('Historical fixture blob mismatch: '+name+' '+actual);
  return {name,sha,data:JSON.parse(bytes.toString('utf8'))};
});

function study(inputs) {
  // Standalone diagnostic, not shared runtime math or a production tracker.
  const add=(a,b)=>[a[0]+b[0],a[1]+b[1]], sub=(a,b)=>[a[0]-b[0],a[1]-b[1]], scale=(a,s)=>[a[0]*s,a[1]*s];
  const mul=(a,b)=>[a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]], abs=a=>Math.hypot(...a), dist=(a,b)=>abs(sub(a,b)), neg=a=>scale(a,-1);
  const finite=a=>a.every(Number.isFinite), pad=s=>1e-12*(1+s);
  function sqrt(z) {
    const m=abs(z);
    if(m===0)return [0,0];
    const r=Math.sqrt((m+Math.abs(z[0]))/2);
    return z[0]>=0?[r,z[1]===0?0:z[1]/(2*r)]:[Math.abs(z[1])/(2*r),z[1]<0?-r:r];
  }
  function fixed(c,bit) {
    const q=sqrt(sub([1,0],scale(c,4)));
    return scale(add([1,0],bit?neg(q):q),.5);
  }
  function decode(c,bits) {
    const z=[fixed(c,bits[0])];
    for(let i=1;i<bits.length;i++){const p=sqrt(sub(z[i-1],c));z.push(bits[i]?neg(p):p)}
    return z;
  }
  function select(a,b,old) {
    const d0=dist(a,old),d1=dist(b,old);
    if(Math.abs(d0-d1)<=pad(d0+d1))throw Error("ambiguous root");
    return d0<d1?0:1;
  }
  function maxError(a,b){let e=0;for(let i=0;i<a.length;i++)e=Math.max(e,dist(a[i],b[i]));return e}
  function encode(c,levels) {
    const bits=[select(fixed(c,0),fixed(c,1),levels[0])];
    const z=[fixed(c,bits[0])];
    // Encode relative to reconstructed ancestors, not separately rounded
    // original parent coordinates, and check the entire supplied chain.
    for(let i=1;i<levels.length;i++){
      const p=sqrt(sub(z[i-1],c)), b=select(p,neg(p),levels[i]);
      bits.push(b);z.push(b?neg(p):p);
    }
    const e=maxError(levels,z);
    if(e>1e-9)throw Error("initial identity mismatch "+e);
    return {z,bits,error:e};
  }
  // Exact-arithmetic sufficient disk guard evaluated with heuristic f64 padding.
  function rootBound(a,d) {
    const p=pad(abs(a)+d),n=abs(a)-p;d+=p;
    if(!(n>0&&d>=0&&d<.5*n*n))throw Error("critical disk");
    return d/(n*(1+Math.sqrt(1-d/(n*n))))+p;
  }
  function attempt(c0,z,c1,r,repelling) {
    if(!(Number.isFinite(r)&&r>=dist(c0,c1)-1e-15))throw Error("invalid enclosure");
    r+=pad(abs(c0)+abs(c1));
    let b=0.5*rootBound(sub(scale(z[0],2),[1,0]),4*r);
    if(repelling && !(2*(abs(z[0])-b)>1+pad(abs(z[0]))))throw Error("repelling disk");
    const bits=[select(fixed(c1,0),fixed(c1,1),z[0])],out=[fixed(c1,bits[0])];
    if(dist(z[0],out[0])>b)throw Error("anchor displacement");
    let minRoot=abs(z[0]),minMultiplier=2*abs(out[0]);
    for(let i=1;i<z.length;i++){
      b=rootBound(z[i],b+r);
      const p=sqrt(sub(out[i-1],c1)),bit=select(p,neg(p),z[i]),v=bit?neg(p):p;
      if(!finite(v)||dist(v,z[i])>b||dist(add(mul(v,v),c1),out[i-1])>pad(abs(v)**2+abs(c1)+abs(out[i-1])))throw Error("inverse residual/displacement");
      bits.push(bit);out.push(v);minRoot=Math.min(minRoot,abs(v));
    }
    return {z:out,bits,minRoot,minMultiplier};
  }
  function pack(bits){let s="";for(let j=0;j<bits.length;j+=8){let b=0;for(let i=0;i<8;i++)if(bits[j+i])b|=1<<i;s+=b.toString(16).padStart(2,"0")}return s}
  function unpack(s,n){return Array.from({length:n},(_,i)=>(parseInt(s.slice(2*(i>>3),2*(i>>3)+2),16)>>(i%8))&1)}
  function track(path,init,repelling=true) {
    let state=init, steps=0,splits=0,maxSubsteps=0,maxSubstepsFrame=null,minMultiplier=2*abs(init.z[0]),minRoot=Infinity,changedBits=0,maxJump=0;
    const states=[state],checkpoints=[{i:0,c:path[0],word:pack(state.bits)}];
    let failure=null;
    function segment(a,s,b,depth=0) {
      let next;
      try {next=attempt(a,s.z,b,dist(a,b),repelling)}
      catch(e){
        if(depth>=20||steps+splits>=2e6||dist(a,b)<1e-12)throw e;
        splits++;const m=scale(add(a,b),.5);
        return segment(m,segment(a,s,m,depth+1),b,depth+1);
      }
      steps++;minRoot=Math.min(minRoot,next.minRoot);minMultiplier=Math.min(minMultiplier,next.minMultiplier);
      changedBits+=next.bits.reduce((n,v,i)=>n+(v!==s.bits[i]),0);
      maxJump=Math.max(maxJump,dist(next.z.at(-1),s.z.at(-1)));
      return next;
    }
    for(let i=1;i<path.length;i++){
      const prior=steps;
      try{state=segment(path[i-1],state,path[i]);}
      catch(e){failure={frame:i,reason:e.message,parameter:path[i]};break}
      if(steps-prior>maxSubsteps){maxSubsteps=steps-prior;maxSubstepsFrame=i;}
      states.push(state);
      if(i%120===0||i===path.length-1)checkpoints.push({i,c:path[i],word:pack(state.bits)});
    }
    return {states,checkpoints,report:{frames:states.length,requested_frames:path.length,steps,splits,maxSubsteps,maxSubstepsFrame,minMultiplier,minRoot,changedBits,maxJump,failure}};
  }
  function singleChart(path,init,repelling) {
    for(let i=1;i<path.length;i++){
      try{attempt(path[0],init.z,path[i],dist(path[0],path[i]),repelling)}catch(e){return {firstRejectedFrame:i,reason:e.message,parameter:path[i]}}
    }
    return {firstRejectedFrame:null};
  }
  function gaps(path,result,n,repelling) {
    const {states}=result;let tested=0,diskAccepted=0,lengthAccepted=0,maxErrorDisk=0,maxErrorLength=0,bitMismatches=0;
    for(let i=0;i+n<states.length;i+=n){
      let r=0,l=0;for(let j=i+1;j<=i+n;j++){r=Math.max(r,dist(path[i],path[j]));l+=dist(path[j-1],path[j])}
      tested++;
      for(const [mode,rad] of [["disk",r],["length",l]]) {
        try{
          const out=attempt(path[i],states[i].z,path[i+n],rad,repelling);
          const expected=states[i+n],err=maxError(out.z,expected.z);
          bitMismatches+=out.bits.some((v,k)=>v!==expected.bits[k])?1:0;
          if(mode==="disk"){diskAccepted++;maxErrorDisk=Math.max(maxErrorDisk,err)}else{lengthAccepted++;maxErrorLength=Math.max(maxErrorLength,err)}
        }catch{}
      }
    }
    return {gap:n,tested,diskAccepted,lengthAccepted,maxErrorDisk,maxErrorLength,bitMismatches};
  }
  function assess(path,ref,levels,repelling=true) {
    const init=encode(path[0],levels),result=track(path,init,repelling);
    let endpointError=0,maxReplay=0,changedCheckpoints=0,maxCheckpointError=0,replayedFrames=0;
    for(let i=0;i<result.states.length;i++)endpointError=Math.max(endpointError,dist(result.states[i].z.at(-1),ref[i]));
    for(const cp of result.checkpoints){
      const decoded=decode(cp.c,unpack(cp.word,init.bits.length));
      const e=maxError(decoded,result.states[cp.i].z);maxCheckpointError=Math.max(maxCheckpointError,e);
      if(e!==0)changedCheckpoints++;
      const end=Math.min(cp.i+119,result.states.length-1);
      if(end>cp.i){
        const replay=track(path.slice(cp.i,end+1),{z:decoded,bits:unpack(cp.word,init.bits.length)},repelling);
        if(replay.states.length!==end-cp.i+1)throw Error("seek replay rejected");
        for(let j=1;j<replay.states.length;j++){
          maxReplay=Math.max(maxReplay,maxError(replay.states[j].z,result.states[cp.i+j].z));
          replayedFrames++;
        }
      }
    }
    // Current marked Scale/Twist chart is narrower than a continued
    // historical anchor. This is not a native-project migration test.
    const outsideMarkedChart=path.filter(c=>c[1]===0&&c[0]>=.25||2*abs(fixed(c,1))<=1).length;
    return {...result.report,initialEncodingError:init.error,referenceEndpointError:endpointError,checkpoints:result.checkpoints.length,packedWordBytes:Math.ceil(init.bits.length/8),rawLevelsBytes:16*init.bits.length,maxCheckpointError,changedCheckpoints,maxReplayError:maxReplay,replayedFrames,outsideMarkedChart,oneChart:singleChart(path,init,repelling),gaps:[1,10,60,300].map(n=>gaps(path,result,n,repelling))};
  }
  const rec=inputs[0].data,cache=inputs[1].data,pert=inputs[2].data;
  if(rec.seeds.length!==2031||rec.signs.length!==250||cache.cached_initial_levels.length!==251||dist(rec.seeds[0],cache.first_seed)!==0||dist(pert.seeds[0],cache.first_seed)!==0||rec.reference_sha256!==cache.reference_sha256||pert.reference_sha256!==rec.reference_sha256)throw Error("unexpected historical fixture");
  const recorded=assess(rec.seeds,rec.landmark,cache.cached_initial_levels,true);
  const perturbation=assess(pert.seeds,pert.offline_landmark,cache.cached_initial_levels,true);
  for(const r of [recorded,perturbation])if(r.failure||r.frames!==2031||r.referenceEndpointError>1e-12||r.maxCheckpointError!==0||r.maxReplayError!==0||r.gaps.some(g=>g.bitMismatches||g.maxErrorDisk||g.maxErrorLength))throw Error("historical continuation regression");
  // Critical relation at real root of c^3+2c^2+2c+2, where the critical
  // orbit lands on the marked fixed point after 3 iterates.
  let critical=-1.54;for(let i=0;i<12;i++)critical-=(critical**3+2*critical**2+2*critical+2)/(3*critical**2+4*critical+2);
  const radius=.04,start=[critical+radius,0],p=fixed(start,1),p1=neg(p),p2=neg(sqrt(sub(p1,start))),p3=sqrt(sub(p2,start));
  const init=encode(start,[p,p1,p2,p3]);
  const loop=Array.from({length:13},(_,i)=>i===12?start:[critical+radius*Math.cos(2*Math.PI*i/12),radius*Math.sin(2*Math.PI*i/12)]);
  const once=track(loop,init,true),twice=track([...loop,...loop.slice(1)],init,true);
  const a=once.states.at(-1),b=twice.states.at(-1);
  if(once.report.failure||twice.report.failure||dist(a.z[3],neg(init.z[3]))>1e-10||maxError(b.z,init.z)>1e-10)throw Error("monodromy regression failed");
  let missingGap;
  try{attempt(start,init.z,start,2*radius,true);missingGap="accepted"}catch(e){missingGap=e.message}
  const endpointOnly=attempt(start,init.z,start,0,true);
  const atCritical=track([start,[critical,0]],init,true);
  if(!atCritical.report.failure||missingGap==="accepted"||dist(endpointOnly.z[3],a.z[3])<.1)throw Error("ambiguous gap regression");
  const monodromy={critical,loopRadius:radius,vertices:loop.length,initial: init.z[3],afterOneLoop:a.z[3],afterTwoLoops:b.z[3],once:once.report,twice:twice.report,oneChart:singleChart(loop,init,true),rejectedUnknownLoopEnclosure:missingGap,endpointOnlyResult:endpointOnly.z[3],endpointOnlyError:dist(endpointOnly.z[3],a.z[3]),criticalPath:atCritical.report,signWordBefore:pack(init.bits),signWordAfter:pack(a.bits)};
  return {method:"piecewise-linear path disk guards; binary64 operational research only",inputBlobs:inputs.map(x=>({name:x.name,sha:x.sha})),recorded,perturbation,monodromy};
}

process.stdout.write(JSON.stringify(study(inputs),null,2)+'\n');
