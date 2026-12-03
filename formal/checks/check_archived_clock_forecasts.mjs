#!/usr/bin/env node
// Offline evaluator of #352's archived *sparse* CycleBank mode snapshots.
// Does not implement or change the production Rust estimator.
// Usage: node formal/checks/check_archived_clock_forecasts.mjs [trace.json.gz] > result.json
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
function evaluate(data, horizon, scramble = false, minFrequency = 0.5, residual = false) {
  const hop=data.canonical_hop_length, sr=data.canonical_sample_rate, dt=hop/sr;
  const evidence=data.onset_evidence, trace=data.continuity.trace, stride=data.continuity.trace_stride_hops;
  if(data.continuity.trace_columns.join(",")!=="sample_index,onset,modes,relation_count,stable_relation_count" ||
     data.continuity.trace_mode_columns.join(",")!=="id,frequency_hz,phase,confidence,missing_observations") throw Error("unsupported columns");
  if(!Number.isInteger(horizon)||horizon<=0||stride<=0||!evidence.length)throw Error("bad input");
  const y=evidence.map(([sample,v],i)=>{if(sample!==evidence[0][0]+i*hop||!Number.isFinite(v)||v<0)throw Error("invalid evidence");return v});
  const time0=evidence[0][0]/sr, timeOf=i=>time0+i*dt, decay=Math.exp(-Math.LN2*stride*dt/6);
  const section=t=>t<60?"0–60":t<120?"60–120":t<180?"120–180":t<240?"180–240":t<300?"240–300":t<360?"300–360":t<390?"360–390":"390–end";
  function check(c,msg){if(!c)throw Error(msg)}
  function state(n){return {n,g:Array(n*n).fill(0),b:Array(n).fill(0),w:0,count:0,last:null,score:{w:0,a:0,b:0,n:0,last:null}}}
  function update(s,x,target,t){
    const d=s.last===null?0:Math.pow(decay,t-s.last); s.last=t;s.w=d*s.w+1;s.count++;
    for(let i=0;i<s.n;i++){s.b[i]=d*s.b[i]+x[i]*target;for(let j=0;j<s.n;j++)s.g[i*s.n+j]=d*s.g[i*s.n+j]+x[i]*x[j];}
  }
  function predict(s,x,clamp=true){
    if(s.count<24||s.w<12)return null;
    const n=s.n,L=Array(n*n).fill(0),z=Array(n).fill(0),beta=Array(n).fill(0);
    for(let i=0;i<n;i++)for(let j=0;j<=i;j++){
      let a=s.g[i*n+j]+(i===j?Math.max(1e-9,s.w*(i===0?1e-6:0.01)):0);
      for(let k=0;k<j;k++)a-=L[i*n+k]*L[j*n+k];
      if(i===j){if(!(a>0))return null;L[i*n+j]=Math.sqrt(a)}else L[i*n+j]=a/L[j*n+j];
    }
    for(let i=0;i<n;i++){let a=s.b[i];for(let j=0;j<i;j++)a-=L[i*n+j]*z[j];z[i]=a/L[i*n+i];}
    for(let i=n-1;i>=0;i--){let a=z[i];for(let j=i+1;j<n;j++)a-=L[j*n+i]*beta[j];beta[i]=a/L[i*n+i];}
    let v=0;for(let i=0;i<n;i++)v+=beta[i]*x[i];return Number.isFinite(v)?(clamp?Math.max(0,v):v):null;
  }
  function score(s,p,base,target,t){
    const d=s.last===null?0:Math.pow(decay,t-s.last);s.last=t;s.w=s.w*d+1;s.n++;
    s.a=s.a*d+(p-target)**2;s.b=s.b*d+(base-target)**2;
  }
  const past=[0];for(const v of y)past.push(past[past.length-1]+v);
  function mean(i){const j=Math.max(0,i-Math.round(1.5/dt)+1);return (past[i+1]-past[j])/(i-j+1)}
  const lags=[0,1,2,4,8,16,32], ar=state(2+lags.length);
  const baselineScores={mean:{w:0,a:0,b:0,n:0,last:null},persistence:{w:0,a:0,b:0,n:0,last:null},ar:{w:0,a:0,b:0,n:0,last:null}};
  function chooseBaseline(c,withAr){
    const names=withAr?["mean","persistence","ar"]:["mean","persistence"];
    return names.filter(k=>c[k]!==null&&Number.isFinite(c[k])).reduce((best,k)=>{
      const a=baselineScores[k],b=baselineScores[best];
      if(a.n<12||a.w<8)return best;
      if(b.n<12||b.w<8)return k;
      return a.a/a.w<b.a/b.w?k:best;
    },"mean");
  }
  const modes=new Map(), pending=[], records=[], sectionModels=new Map(), sections={};
  const names=["mean","persistence","ar_fallback","basic","history","one","three","ensemble"];
  function accumulate(r){
    if(r.t<15)return;
    const key=section(r.t),keys=["all",key];
    for(const k of keys){
      const a=sections[k]??(sections[k]={n:0,sum_y:0,sum_y2:0,errors:Object.fromEntries(names.map(n=>[n,0])),selected:{one:0,three:0,ensemble:0},clock_available:0,mean_eligible_modes:0,mean_stable_relations:0});
      a.n++;a.sum_y+=r.y;a.sum_y2+=r.y*r.y;
      for(const n of names)a.errors[n]+=(r.pred[n]-r.y)**2;
      for(const n of ["one","three","ensemble"])if(r.chosen[n].length)a.selected[n]++;
      a.clock_available+=Number(r.eligible>0);a.mean_eligible_modes+=r.eligible;a.mean_stable_relations+=r.stable;
    }
  }
  function mature(item,t){
    const target=y[item.target];
    for(const [k,p] of Object.entries(item.base))if(p!==null)score(baselineScores[k],p,item.record.pred.history,target,t);
    update(ar,item.ax,target,t);
    for(const e of item.models){
      update(e.s,e.x,residual?target-item.record.pred.history:target,t);
      if(e.p!==null){
        score(e.s.score,e.p,item.record.pred.history,target,t);
        if(item.record.t>=15){
          const k=section(item.record.t)+"|"+e.k+"|"+e.id;
          let a=sectionModels.get(k);if(!a){a={section:section(item.record.t),harmonics:e.k,id:e.id,n:0,sse:0,baseline_sse:0,freq_sum:0};sectionModels.set(k,a);}
          a.n++;a.sse+=(e.p-target)**2;a.baseline_sse+=(item.record.pred.history-target)**2;a.freq_sum+=e.freq;
        }
      }
    }
    item.record.y=target;records.push(item.record);accumulate(item.record);
  }
  for(let ti=0;ti<trace.length;ti++){
    const [sample,v,mm,relationCount,stable]=trace[ti],i=(sample-evidence[0][0])/hop;
    check(Number.isInteger(i)&&i>=0&&i<y.length&&v===y[i],"trace/evidence mismatch");
    if(ti>0)check(sample-trace[ti-1][0]===stride*hop,"nonuniform trace");
    while(pending.length&&pending[0].target<=i)mature(pending.shift(),ti);
    if(i+horizon>=y.length)continue;
    const t=timeOf(i),m=mean(i),ax=[1,m,...lags.map(l=>y[Math.max(0,i-l)])];
    const b={mean:m,persistence:y[i],ar:predict(ar,ax)};
    const basicKey=chooseBaseline(b,false),historyKey=chooseBaseline(b,true),base=b[historyKey];
    const models=[],opts={1:[],3:[]},eligible=mm.filter(([id,f,phase,conf,missing])=>Number.isFinite(f)&&f>=minFrequency&&f<=6&&Number.isFinite(phase)&&conf>=0.15&&missing===0);
    const live=new Set(eligible.map(v=>v[0]));
    for(const id of modes.keys())if(!live.has(id))modes.delete(id);
    for(const [id,f,phase] of eligible){
      let s=modes.get(id);if(!s){s={1:state(3),3:state(7)};modes.set(id,s);}
      let phi=phase+2*Math.PI*f*horizon*dt;
      if(scramble){let z=(Math.imul(ti+1,0x9e3779b1)^Math.imul(Number(id)+1,0x85ebca6b))>>>0;z=Math.imul(z^(z>>>16),0x7feb352d)>>>0;z=Math.imul(z^(z>>>15),0x846ca68b)>>>0;z=(z^(z>>>16))>>>0;phi=2*Math.PI*z/4294967296;}
      for(const k of [1,3]){
        const x=[1];for(let j=1;j<=k;j++)x.push(Math.cos(j*phi),Math.sin(j*phi));
        const raw=predict(s[k],x,!residual),p=raw===null?null:residual?Math.max(0,base+raw):raw,q=s[k].score;
        const e={id,k,freq:f,s:s[k],x,p};models.push(e);
        // Require evidence of held-out improvement against the exact history prediction.
        if(p!==null&&q.n>=24&&q.w>=12&&q.b>1e-12&&q.a<0.95*q.b)opts[k].push({...e,ratio:q.a/q.b});
      }
    }
    for(const k of [1,3])opts[k].sort((a,b)=>a.ratio-b.ratio||a.id-b.id);
    const one=opts[1][0],three=opts[3][0];
    // A second policy pools up to three distinct mode IDs, with the baseline retained.
    const best=[];for(const e of [...opts[1],...opts[3]].sort((a,b)=>a.ratio-b.ratio||a.id-b.id||a.k-b.k))if(!best.some(v=>v.id===e.id)&&best.length<3)best.push(e);
    let denom=1,total=base;for(const e of best){const w=Math.max(0,1-e.ratio);denom+=w;total+=w*e.p;}
    const record={sample,t,y:null,eligible:eligible.length,stable,pred:{mean:m,persistence:y[i],ar_fallback:b.ar??m,basic:b[basicKey],history:base,one:one?.p??base,three:three?.p??base,ensemble:total/denom},chosen:{basic:basicKey,history:historyKey,one:one?[[one.id,one.freq]]:[],three:three?[[three.id,three.freq]]:[],ensemble:best.map(e=>[e.id,e.k,e.freq])}};
    pending.push({target:i+horizon,ax,base:b,models,record});
  }
  while(pending.length)mature(pending.shift(),trace.length);
  for(const a of Object.values(sections)){
    const rmse={};for(const n of names)rmse[n]=Math.sqrt(a.errors[n]/a.n);
    a.rmse=rmse;delete a.errors;
    a.mean_y=a.sum_y/a.n;a.rms_y=Math.sqrt(a.sum_y2/a.n);delete a.sum_y;delete a.sum_y2;
    a.mean_eligible_modes/=a.n;a.mean_stable_relations/=a.n;
    for(const n of Object.keys(a.selected))a.selected[n]/=a.n;
    a.clock_available/=a.n;
  }
  const retrospective={};
  for(const a of sectionModels.values()){
    if(a.n<24||a.baseline_sse<=1e-12)continue;
    const b=retrospective[a.section]??(retrospective[a.section]=[]);
    b.push({harmonics:a.harmonics,id:a.id,n:a.n,coverage:a.n/sections[a.section].n,mean_frequency:a.freq_sum/a.n,relative_mse:a.sse/a.baseline_sse});
  }
  for(const k of Object.keys(retrospective))retrospective[k]=retrospective[k].sort((a,b)=>a.relative_mse-b.relative_mse||b.n-a.n).slice(0,5);
  return {horizon_hops:horizon,horizon_seconds:horizon*dt,trace_stride_hops:stride,phase_scrambled:scramble,sections,retrospective,records};
}
function fixture(kind, seconds=100) {
  const sr=48000,hop=1024,dt=hop/sr,stride=8,n=Math.floor(seconds/dt),onset_evidence=[],trace=[];
  let r=123456789;
  for(let i=0;i<n;i++){
    const t=(i+1)*dt,phi=2*Math.PI*(1.2*t+0.0008*t*t);
    r=(Math.imul(r,1664525)+1013904223)>>>0;
    const y=kind==="noise"?r/4294967296:kind==="constant"?0.3:Math.max(0,0.5+0.26*Math.cos(phi)+0.15*Math.cos(3*phi+0.4));
    const sample=(i+1)*hop;onset_evidence.push([sample,y]);
    if(i%stride===0)trace.push([sample,y,[[1,1.2+0.0016*t,phi,0.9,0]],0,0]);
  }
  return {canonical_hop_length:hop,canonical_sample_rate:sr,onset_evidence,continuity:{trace,trace_stride_hops:stride,trace_columns:["sample_index","onset","modes","relation_count","stable_relation_count"],trace_mode_columns:["id","frequency_hz","phase","confidence","missing_observations"]}};
}
function selfTest(){
  const f=fixture("periodic"),p=evaluate(f,5),z=evaluate(f,5,true),noise=evaluate(fixture("noise"),5),constant=evaluate(fixture("constant"),5);
  const prefix={...f,onset_evidence:f.onset_evidence.slice(0,2300),continuity:{...f.continuity,trace:f.continuity.trace.filter(r=>r[0]<=2300*1024)}};
  const a=evaluate(prefix,5),b=p.records.slice(0,a.records.length);
  // Compare the issued forecasts, not aggregates or terminal scoring order.
  const comparable=r=>JSON.stringify([r.sample,r.pred,r.chosen]);
  if(!a.records.every((v,i)=>comparable(v)===comparable(b[i])))throw Error("causal prefix invariant failed");
  if(!(p.sections.all.rmse.three<p.sections.all.rmse.history))throw Error("periodic regression did not improve");
  if(!(z.sections.all.rmse.three>=p.sections.all.rmse.three))throw Error("scrambled control unexpectedly outperforms clean phase");
  if(constant.sections.all.selected.three!==0)throw Error("constant fixture selected unsupported clock");
  return {prefix_count:a.records.length,periodic:p.sections.all,phase_scrambled:z.sections.all,noise:noise.sections.all,constant:constant.sections.all};
}
export {evaluate, fixture, selfTest};
import {pathToFileURL} from "node:url";
if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href){
 const path=process.argv[2]??"formal/checks/cycle-clock-music-schism.candidate.json.gz";
 const data=JSON.parse(gunzipSync(readFileSync(path)).toString("utf8"));
 const tests=selfTest();
 const runs=[];
 for(const h of [5,24])for(const scramble of [false,true]){
   const r=evaluate(data,h,scramble);if(scramble)delete r.records;runs.push(r);
 }
 console.log(JSON.stringify({schema:"archived-clock-forecasts/1",source:path,tests,runs},null,2));
}
