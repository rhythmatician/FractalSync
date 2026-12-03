"""Replay the original Human runaway operation at alternate amplitudes."""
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


def sha(path: Path)->str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main()->None:
    root=Path(sys.argv[1])
    evidence=json.loads((DIR/"choreography-human-full-c-components.json").read_bytes())
    score=DIR/"choreography-snapshot.json"
    b3,b5=root/"lateralus-full-bands.txt",root/"lateralus-full-bands-guitar.txt"
    expected={score:evidence["reference_sha256"],b3:evidence["bands_sha256"],b5:evidence["source_bands_sha256"]}
    expected.update({root/name:digest for name,digest in evidence["historical_snapshot_sha256"].items()})
    expected.update({root/f"human-full-recovery-{name}.json":digest for name,digest in evidence["historical_replay_sha256"].items()})
    for path,digest in expected.items():
        if sha(path)!=digest:
            raise ValueError(f"historical source identity mismatch: {path.name}")
    path=ROOT/"scripts/lateralus/recover_human_full_components.py"
    with tempfile.TemporaryDirectory(prefix="fractal-human-gain-") as temporary:
        old_args=sys.argv[:]
        try:
            sys.argv=[str(path),str(score),str(b3),str(b5),str(root),str(Path(temporary)/"output.json")]
            with contextlib.redirect_stdout(io.StringIO()):
                env=runpy.run_path(str(path))
        finally:
            sys.argv=old_args
    source=path.read_text(encoding="utf-8")
    function="def simulate(mode):"+source.split("def simulate(mode):",1)[1].split("\nstages=simulate",1)[0]
    if function.count("direction*.012*u**3")!=1 or function.count("direction*.012*3*u0**2/1.95")!=1:
        raise ValueError("unexpected historical runaway formula")
    original=env["simulate"]("default")[-1]
    before=env["simulate"]("default")[1]
    fps=60; first=399*fps; split=round(400.95*fps); end=round(401.35*fps)
    start=original[first];endpoint=original[split]
    curve=json.loads((DIR/"human-seed-spline.json").read_bytes())
    prior=complex(*curve["endpoint_estimator"]["seed_samples"][-2]);direction=(prior-start)/abs(prior-start)
    u=((400.95-1/fps)-399)/1.95
    velocity=direction*.012*3*u*u/1.95
    errors={}
    for gain in (.006,.024):
        revised=function.replace("direction*.012*u**3",f"direction*{gain!r}*u**3").replace("direction*.012*3*u0**2/1.95",f"direction*{gain!r}*3*u0**2/1.95")
        exec(revised,env)
        actual=env["simulate"]("default")[-1]
        expected=original.copy();scale=gain/.012
        expected[first:split]=start+scale*(original[first:split]-start)
        indices=np.arange(split,end);dt=indices/fps-400.95
        x=np.clip(dt/.4,0,1);blend=x**4*(35+x*(-84+x*(70-20*x)))
        candidate=start+scale*(endpoint-start+velocity*dt)
        expected[indices]=candidate+(before[indices]-candidate)*blend
        errors[str(gain)]=float(np.max(abs(actual[first:end]-expected[first:end])))
    if max(errors.values())>1e-11:
        raise ValueError(f"gain replay mismatch: {errors}")
    result={"reference_sha256":evidence["reference_sha256"],"source_script_sha256":sha(path),"frames":end-first,"reference_amplitude":.012,"tested_amplitudes":errors,"scope":"Fixed amplitude only; original studio offline seed chain and captured pre-runaway source."}
    (DIR/"human-runaway-gain-audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(errors))


if __name__=="__main__":
    main()
