"""Verify Solo 1 source clocks, tracking and capture its three gain vectors."""
# Historical recovery oracle; Rust authority: runtime-core/src/point_of_interest.rs, runtime-core/src/choreography_solo1_gains.rs.
# Executable parity and its limits: backend/tests/test_lateralus_recovery_parity.py.

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from numpy.typing import NDArray

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"

def tracking_delta(old: NDArray[np.complex128], new: NDArray[np.complex128], weights: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Historical NumPy oracle; Rust owns point-of-interest evaluation."""
    return .5*(np.sqrt(1-4*old)-np.sqrt(1-4*new))*weights

def main()->None:
    folder,output=map(Path,sys.argv[1:3])
    names=["solo1-gain-c0.json","solo1-gain-c2.json","solo1-gain-m0.json","solo1-gain-m2.json","solo1-gain-r0.json","solo1-gain-r2.json","solo1-gain-all2.json","solo1-gain-frozen0.json","solo1-gain-frozen2.json","solo1-gain-curve.json","chorus1-full-recovery-default.json"]
    raw=[(folder/n).read_bytes() for n in names];scores=[json.loads(x) for x in raw]
    if any(s["fps"]!=60 or len(s["frames"])!=33856 for s in scores):raise ValueError("frame clock mismatch")
    if hashlib.sha256(raw[-1]).hexdigest()!="dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6":raise ValueError("default generator mismatch")
    c0,c2,m0,m2,r0,r2,all2,f0,f2,curve,base=[np.asarray(s["frames"],dtype=float) for s in scores]
    score_bytes=(DIR/"choreography-snapshot.json").read_bytes();score=np.asarray(json.loads(score_bytes)["frames"],dtype=float)
    first,end,freeze=14876,16345,16303;sl=slice(first,end);i=np.arange(first,end);t=np.where(i>=freeze,271.71-1e-7,i/60.)
    vectors=[(b[sl,:2]-a[sl,:2])/2 for a,b in ((c0,c2),(m0,m2),(r0,r2))]
    affine=max(float(np.max(abs((a[sl,:2]+b[sl,:2])/2-base[sl,:2]))) for a,b in ((c0,c2),(m0,m2),(r0,r2)))
    expected=base[sl,:2]+vectors[0]*(.5*np.sin(.2*t))[:,None]+vectors[1]*(.4*np.sin(.17*t))[:,None]+vectors[2]*(.3*np.sin(.13*t))[:,None]
    varying=float(np.max(abs(curve[sl,:2]-expected)));joint=float(np.max(abs(all2[sl,:2]-(base[sl,:2]+sum(vectors)))))
    frozen_out=max(float(np.max(abs((f2-f0)[:freeze,:2]))),float(np.max(abs((f2-f0)[end:,:2]))));frozen_error=float(np.max(abs((f2-f0)[freeze:end,:2]-2*sum(vectors)[freeze-first:,:])))
    reference=float(np.max(abs(base[sl,:2]-score[sl,:2])))
    tracking=json.loads((DIR/"poi-tracking-weights.json").read_bytes())["segments"][1];start=tracking["first_frame"];weights=np.asarray(tracking["weights"]);ids=np.arange(start,start+len(weights))
    old=base[ids,0]+1j*base[ids,1];new=all2[ids,0]+1j*all2[ids,1];actual=(all2[ids,2]-base[ids,2])+1j*(all2[ids,3]-base[ids,3]);pred=tracking_delta(old,new,weights);tracking_error=float(np.max(abs(actual-pred)))
    outside=max(float(np.max(abs((all2-base)[:first,:2]))),float(np.max(abs((all2-base)[end:,:2]))),float(np.max(abs((all2-base)[:,4:]))))
    if max(affine,varying,joint,frozen_out,frozen_error,reference,tracking_error,outside)>1e-12:raise ValueError(f"Solo 1 source mismatch {affine} {varying} {joint} {frozen_out} {frozen_error} {reference} {tracking_error} {outside}")
    result={"version":1,"fps":60,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),"bands_sha256":"7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884","first_frame":first,"end_frame_exclusive":end,"frozen_first_frame":freeze,"frozen_time":271.71-1e-7,
            "cyan":vectors[0].tolist(),"magenta":vectors[1].tolist(),"radial":vectors[2].tolist(),"probe_sha256":dict(zip(names,[hashlib.sha256(x).hexdigest() for x in raw])),
            "tracking_sha256":hashlib.sha256((DIR/"poi-tracking-weights.json").read_bytes()).hexdigest(),"tracking_first_frame":start,"tracking_delta":np.column_stack([actual.real,actual.imag]).tolist(),"verification":{"affine":affine,"varying":varying,"joint":joint,"frozen_outside":frozen_out,"frozen_error":frozen_error,"reference":reference,"tracking":tracking_error,"outside":outside},
            "scope":"Recorded studio inputs/path. Recompute the verified fixed-point camera after changed c."}
    output.write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8");print(f"Solo 1 source: {end-first} frames, keyed {varying:.3g}, frozen {frozen_error:.3g}, tracking {tracking_error:.3g}")

if __name__=="__main__":main()
