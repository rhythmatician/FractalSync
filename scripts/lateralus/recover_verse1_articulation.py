"""Recover source-time articulation polynomial and its three cross terms."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"

def main()->None:
    folder,output=map(Path,sys.argv[1:3])
    names=["verse1-artic-0.json","verse1-artic-04.json","verse1-artic-1.json","verse1-artic-frozen0.json","verse1-artic-frozen1.json","verse1-artic-curve.json","verse1-artic-0cyan.json","verse1-artic-1cyan.json","verse1-artic-0mag.json","verse1-artic-1mag.json","verse1-artic-0wan.json","verse1-artic-1wan.json","verse1-artic-allcurve.json","chorus1-full-recovery-default.json"]
    raw=[(folder/n).read_bytes() for n in names];scores=[json.loads(v) for v in raw]
    if any(s["fps"]!=60 or len(s["frames"])!=33856 for s in scores):raise ValueError("frame clock mismatch")
    if hashlib.sha256(raw[-1]).hexdigest()!="dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6":raise ValueError("default generator mismatch")
    z,q,h,f0,f1,curve,c0,c1,m0,m1,w0,w1,allcurve,default=[np.asarray(s["frames"],dtype=float)[:,:2] for s in scores]
    cyan,magenta,wander=[json.loads((DIR/f"verse1-{name}-gain-inputs.json").read_bytes()) for name in ("cyan","magenta","wander")]
    score_bytes=(DIR/"choreography-snapshot.json").read_bytes();approved=np.asarray(json.loads(score_bytes)["frames"],dtype=float)[:,:2]
    spans=[];err_default=err_curve=err_joint=0.
    for n,(first,end) in enumerate([(5931,9160),(12213,13862)]):
        sl=slice(first,end);i=np.arange(first,end);wave=np.sin(.2*i/60.);a=.5+.5*wave
        linear=h[sl]-z[sl];quad=(q[sl]-.6*z[sl]-.4*h[sl])/(-.24)
        kc=((c1[sl]-h[sl])-(c0[sl]-z[sl]))/.48
        km=((m1[sl]-h[sl])-(m0[sl]-z[sl]))/.14
        kw=((w1[sl]-h[sl])-(w0[sl]-z[sl]))/.38
        cc,mm,ww=[np.asarray(x["spans"][n]["derivative"]) for x in (cyan,magenta,wander)]
        delta=(a-.8)[:,None]*linear+(a*(a-1.)+.16)[:,None]*quad
        dc=(-.24+.24*wave)[:,None];dm=(-.07+.07*wave)[:,None];dw=(-.19+.19*wave)[:,None]
        joint=default[sl]+delta+dc*cc+dm*mm+dw*ww+(a-.8)[:,None]*(dc*kc+dm*km+dw*kw)
        err_default=max(err_default,float(np.max(abs(default[sl]-(.2*z[sl]+.8*h[sl]-.16*quad)))),float(np.max(abs(default[sl]-approved[sl]))))
        err_curve=max(err_curve,float(np.max(abs(curve[sl]-(default[sl]+delta)))))
        err_joint=max(err_joint,float(np.max(abs(allcurve[sl]-joint))))
        spans.append({"first_frame":first,"end_frame_exclusive":end,"linear":linear.tolist(),"quadratic":quad.tolist(),"cyan_cross":kc.tolist(),"magenta_cross":km.tolist(),"wander_cross":kw.tolist()})
    frozen=float(np.max(abs(f1-f0)))
    full_default=np.asarray(scores[-1]["frames"],dtype=float);full_curve=np.asarray(scores[-2]["frames"],dtype=float)
    outside=float(np.max(abs(full_curve[:,2:]-full_default[:,2:])))
    for first,end in ((0,5931),(9160,12213),(13862,33856)):
        outside=max(outside,float(np.max(abs(full_curve[first:end,:2]-full_default[first:end,:2]))))
    if max(err_default,err_curve,err_joint,frozen,outside)>1e-12:raise ValueError(f"articulation source mismatch {err_default} {err_curve} {err_joint} {frozen} {outside}")
    result={"version":1,"fps":60,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),"source_bands_sha256":"7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884","reference_gain":.8,"spans":spans,
            "source_sha256":{name:hashlib.sha256((DIR/f"verse1-{name}-gain-inputs.json").read_bytes()).hexdigest() for name in ("cyan","magenta","wander")},
            "probe_sha256":dict(zip(names,[hashlib.sha256(x).hexdigest() for x in raw])),"verification":{"default":err_default,"varying":err_curve,"joint_varying":err_joint,"frozen":frozen,"outside":outside},"scope":"Recorded studio source/path only; attracting-lobe membership remains uncertified."}
    output.write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8")
    print(f"articulation: default {err_default:.3g}, varying {err_curve:.3g}, joint varying {err_joint:.3g}, frozen {frozen:.3g}")

if __name__=="__main__":main()
