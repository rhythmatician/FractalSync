#!/usr/bin/env node
// Offline reconstruction of common-cycle candidates from archived mode snapshots.
// Not the native CycleBank relationship history; the archive contains only relation counts.
// Usage: node formal/checks/check_archived_common_clocks.mjs [trace.json.gz] > result.json
import {readFileSync} from "node:fs";
import {gunzipSync} from "node:zlib";
import {evaluate,fixture} from "./check_archived_clock_forecasts.mjs";
function pairTrace(data,combined=false){
  const trace=data.continuity.trace,history=new Map(),ids=new Map(),out=[];
  const cfg={maxOrder:8,tolerance:0.02,minSnapshots:8,maxSnapshots:16,maxVariance:0.10,minCommonHz:0.15};
  const gcd=(a,b)=>b?gcd(b,a%b):a;
  const ratios=[];for(let p=1;p<=cfg.maxOrder;p++)for(let q=1;q<=cfg.maxOrder;q++)if(p!==q&&gcd(p,q)===1){
    let best=null;for(let u=-cfg.maxOrder;u<=cfg.maxOrder;u++)for(let v=-cfg.maxOrder;v<=cfg.maxOrder;v++)if(u*p+v*q===1&&(!best||Math.abs(u)+Math.abs(v)<Math.abs(best[0])+Math.abs(best[1])))best=[u,v];
    if(!best)throw Error("Bezout");ratios.push({p,q,u:best[0],v:best[1]});
  }
  const minSampleId=1000000;
  let nominationCount=0,ambiguousCount=0,acceptedCount=0,originsWithPair=0,originsWithNomination=0;
  for(const [sample,y,mm,rel,stable] of trace){
    const eligible=mm.filter(([id,f,ph,c,m])=>Number.isSafeInteger(id)&&id<minSampleId&&Number.isFinite(f)&&f>=0.5&&f<=6&&Number.isFinite(ph)&&c>=0.15&&m===0).sort((a,b)=>a[0]-b[0]);
    const live=new Set(),pairs=[];let nominated=0;
    for(let i=0;i<eligible.length;i++)for(let j=i+1;j<eligible.length;j++){
      const [a,fa,pa,ca]=eligible[i],[b,fb,pb,cb]=eligible[j];
      const found=ratios.filter(({p,q})=>Math.abs(q*fa-p*fb)/Math.max(Math.abs(p*fb),1e-12)<=cfg.tolerance);
      if(found.length!==1){if(found.length>1)ambiguousCount++;continue;}
      const {p,q,u,v}=found[0],common=0.5*(fa/p+fb/q);
      if(common<cfg.minCommonHz)continue;
      const key=[a,b,p,q].join(":");live.add(key);nominated++;nominationCount++;
      let h=history.get(key);if(!h){h=[];history.set(key,h);}
      const relPhase=q*pa-p*pb;h.push(relPhase);if(h.length>cfg.maxSnapshots)h.shift();
      if(h.length<cfg.minSnapshots)continue;
      const c=h.reduce((s,x)=>s+Math.cos(x),0)/h.length,s=h.reduce((s,x)=>s+Math.sin(x),0)/h.length;
      if(1-Math.hypot(c,s)>cfg.maxVariance)continue;
      if(!ids.has(key))ids.set(key,minSampleId+ids.size);
      pairs.push([ids.get(key),common,u*pa+v*pb,Math.min(ca,cb),0]);acceptedCount++;
    }
    for(const k of history.keys())if(!live.has(k))history.delete(k);
    if(nominated)originsWithNomination++;
    if(pairs.length)originsWithPair++;
    out.push([sample,y,combined?[...mm,...pairs]:pairs,rel,stable]);
  }
  return {data:{...data,continuity:{...data.continuity,trace:out}},diagnostics:{config:cfg,nominationCount,ambiguousCount,acceptedCount,originsWithNomination,originsWithPair,totalOrigins:trace.length,identities:[...ids.entries()]}};
}
function pairSelfTest(evaluate,fixture){
  const base=fixture("periodic");
  const data={...base,continuity:{...base.continuity,trace:base.continuity.trace.map(([sample,y,mm,r,s])=>{
    const [id,f,phi]=mm[0];const wrap=x=>Math.atan2(Math.sin(x),Math.cos(x));
    return [sample,y,[[2,3*f,wrap(3*phi+0.7),0.9,0],[3,4*f,wrap(4*phi-0.2),0.9,0]],r,s];
  })}};
  const derived=pairTrace(data),run=evaluate(derived.data,5,false,0.15);
  const short={...data,continuity:{...data.continuity,trace:data.continuity.trace.slice(0,200)}};
  const prefix=pairTrace(short).data.continuity.trace;
  if(JSON.stringify(prefix)!==JSON.stringify(derived.data.continuity.trace.slice(0,prefix.length)))throw Error("pair prefix invariant");
  if(!(run.sections.all.rmse.three<run.sections.all.rmse.history))throw Error("common clock failed known signal");
  const first=derived.data.continuity.trace.find(r=>r[2].length);
  if(!first||Math.abs(first[2][0][1]-1.2)>0.01)throw Error("common frequency");
  return {prefix_snapshots:prefix.length,diagnostics:derived.diagnostics,section:run.sections.all};
}
const path=process.argv[2]??"formal/checks/cycle-clock-music-schism.candidate.json.gz";
const data=JSON.parse(gunzipSync(readFileSync(path)).toString("utf8"));
const pair=pairTrace(data),both=pairTrace(data,true),runs=[];
for(const h of [5,24]){
 for(const [kind,input,min,residual,scramble] of [
   ["pairs",pair.data,0.15,false,false],["pairs_scrambled",pair.data,0.15,false,true],
   ["combined",both.data,0.15,false,false],["individual_residual",data,0.5,true,false],
   ["combined_residual",both.data,0.15,true,false],["combined_residual_scrambled",both.data,0.15,true,true]
 ]){const r=evaluate(input,h,scramble,min,residual);delete r.records;runs.push({kind,...r});}
}
console.log(JSON.stringify({schema:"archived-common-clocks/1",source:path,tests:pairSelfTest(evaluate,fixture),diagnostics:pair.diagnostics,runs},null,2));
