"""Verify Solo 2 source clocks and capture inputs for its pit-stop replay."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"

def main()->None:
    folder,output=map(Path,sys.argv[1:3])
    names=["solo2-gain-c0.json","solo2-gain-c2.json","solo2-gain-m0.json","solo2-gain-m2.json","solo2-gain-r0.json","solo2-gain-r2.json","solo2-gain-all2.json","solo2-gain-frozen0.json","solo2-gain-frozen2.json","solo2-gain-curve.json","pitstop-full-recovery-default.json"]
    raw=[(folder/n).read_bytes() for n in names];scores=[json.loads(x) for x in raw]
    if any(s["fps"]!=60 or len(s["frames"])!=33856 for s in scores):raise ValueError("frame clock mismatch")
    if hashlib.sha256(raw[-1]).hexdigest()!="dba11313a1198f6a128a2df9075bfa2f306b8cdc09db1553daf5cd075c39e4c6":raise ValueError("default generator mismatch")
    c0,c2,m0,m2,r0,r2,all2,f0,f2,curve,base=[np.asarray(s["frames"],dtype=float) for s in scores]
    score_bytes=(DIR/"choreography-snapshot.json").read_bytes();score=np.asarray(json.loads(score_bytes)["frames"],dtype=float)
    first,end,freeze=24318,26402,26340;sl=slice(first,end);i=np.arange(first,end);t=np.where(i>=freeze,439.-1e-7,i/60.)
    vectors=[(b[sl,:2]-a[sl,:2])/2 for a,b in ((c0,c2),(m0,m2),(r0,r2))]
    affine=max(float(np.max(abs((a[sl,:2]+b[sl,:2])/2-base[sl,:2]))) for a,b in ((c0,c2),(m0,m2),(r0,r2)))
    expected=base[sl,:2]+vectors[0]*(.5*np.sin(.2*t))[:,None]+vectors[1]*(.4*np.sin(.17*t))[:,None]+vectors[2]*(.3*np.sin(.13*t))[:,None]
    varying=float(np.max(abs(curve[sl,:2]-expected)));joint=float(np.max(abs(all2[sl,:2]-(base[sl,:2]+sum(vectors)))))
    frozen_out=max(float(np.max(abs((f2-f0)[:freeze,:2]))),float(np.max(abs((f2-f0)[end:,:2]))));frozen_error=float(np.max(abs((f2-f0)[freeze:end,:2]-2*sum(vectors)[freeze-first:,:])))
    reference=float(np.max(abs(base[first:25920,:2]-score[first:25920,:2])));other=float(np.max(abs((all2-base)[:,2:])))
    if max(affine,varying,joint,frozen_out,frozen_error,reference,other)>2e-12:raise ValueError(f"Solo 2 generator mismatch {affine} {varying} {joint} {frozen_out} {frozen_error} {reference} {other}")
    component_bytes=(DIR/"pitstop-components.json").read_bytes();component=json.loads(component_bytes)
    if component["reference_sha256"]!=hashlib.sha256(score_bytes).hexdigest() or component["first_frame"]!=25920 or len(component["frames"])!=421:raise ValueError("pit-stop source mismatch")
    evidence=json.loads((DIR/"choreography-pitstop-full-c-components.json").read_bytes())
    required={"lateralus-full-bands.txt":evidence["bands_sha256"],"lateralus-full-bands-guitar.txt":evidence["source_bands_sha256"],"lateralus-before-finale-entrance-advance.json":evidence["historical_snapshot_sha256"]["before_advance"],"lateralus-before-reactive-attraction-stops.json":evidence["historical_snapshot_sha256"]["before_reactive"]}
    required.update({f"pitstop-full-recovery-{name}.json":digest for name,digest in evidence["historical_replay_sha256"].items()})
    for name,digest in required.items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:raise ValueError(f"historical source mismatch: {name}")
    with tempfile.TemporaryDirectory(prefix="solo2-joint-probe-") as tmp:
        old=sys.argv[:]
        try:
            sys.argv=["recover_pitstop_full_components.py",str(DIR/"choreography-snapshot.json"),str(folder/"lateralus-full-bands.txt"),str(folder/"lateralus-full-bands-guitar.txt"),str(folder/"lateralus-before-finale-entrance-advance.json"),str(folder/"lateralus-before-reactive-attraction-stops.json"),str(folder),str(Path(tmp)/"unused.json")]
            with contextlib.redirect_stdout(io.StringIO()):env=runpy.run_path(str(ROOT/"scripts/lateralus/recover_pitstop_full_components.py"))
        finally:sys.argv=old
        simulator=env["simulate"];glob=simulator.__globals__;saved=glob["r"]["default"]
        try:
            glob["r"]["default"]=all2;probe=simulator("default",env["low"]*1.5,env["high"]*.5)[1]
            glob["r"]["default"]=curve;curve_probe=simulator("default",env["low"],env["high"])[1]
        finally:glob["r"]["default"]=saved
    scalar=np.asarray([[f["cyan_scalar"],f["magenta_scalar"]] for f in component["frames"]])
    result={"version":1,"fps":60,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),"bands_sha256":"7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884","pitstop_sha256":hashlib.sha256(component_bytes).hexdigest(),
            "first_frame":first,"end_frame_exclusive":end,"frozen_first_frame":freeze,"frozen_time":439.-1e-7,"base_seed":base[sl,:2].tolist(),"cyan":vectors[0].tolist(),"magenta":vectors[1].tolist(),"radial":vectors[2].tolist(),"pitstop_scalar":scalar.tolist(),
            "probe_combined":np.column_stack([probe.real,probe.imag]).tolist(),"probe_curve":np.column_stack([curve_probe.real,curve_probe.imag]).tolist(),"probe_sha256":dict(zip(names,[hashlib.sha256(x).hexdigest() for x in raw])),
            "verification":{"affine":affine,"varying":varying,"joint":joint,"frozen_outside":frozen_out,"frozen_error":frozen_error,"reference":reference,"nonseed":other},"scope":"Studio generator and noncausal Gaussian pit-stop inputs; camera is unchanged in this section."}
    output.write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8");print(f"Solo 2 source: {end-first} frames, keyed {varying:.3g}, frozen {frozen_error:.3g}, nonseed {other:.3g}")

if __name__=="__main__":main()
