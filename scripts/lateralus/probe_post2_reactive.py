"""Capture independent original-source Post2 low/high counterfactual."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import numpy as np
from scipy.ndimage import gaussian_filter1d

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"

def main()->None:
    local,output=map(Path,sys.argv[1:3]);source_bytes=(DIR/"post2-reactive-source.json").read_bytes();source=json.loads(source_bytes)
    for name,key in [("lateralus-full-bands-guitar.txt","bands_sha256"),("post2-recovery-default.json","generator_sha256"),("lateralus-before-cardioid-run-20261130.json","prior_sha256")]:
        if hashlib.sha256((local/name).read_bytes()).hexdigest()!=source[key]:raise ValueError(f"source identity mismatch: {name}")
    with tempfile.TemporaryDirectory(prefix="post2-source-probe-") as tmp:
        old=sys.argv[:]
        try:
            sys.argv=["recover_post2_full_components.py",str(DIR/"choreography-snapshot.json"),str(local/"lateralus-full-bands.txt"),str(local/"lateralus-full-bands-guitar.txt"),str(local/"lateralus-before-postchorus2-redo.json"),str(local/"lateralus-before-cardioid-run-20261130.json"),str(local),str(Path(tmp)/"unused.json")]
            with contextlib.redirect_stdout(io.StringIO()):env=runpy.run_path(str(ROOT/"scripts/lateralus/recover_post2_full_components.py"))
        finally:sys.argv=old
        stage=env["generate"]("default",env["low"]*1.5,env["high"]*.8)
        route=env["final_route"](stage)
        radius=1.012+.004*np.tanh((stage.imag-gaussian_filter1d(stage.imag,8))/.035)
        # Jointly alter the original join, arc power/endpoint and radius.
        new_radius=1.014+.006*(radius-1.012)/.004
        joint=stage.copy();t=np.arange(len(stage))/60.;boundary=env["boundary"];smooth=env["smooth"]
        idx=np.arange(279*60,round(281.6*60));weight=smooth((t[idx]-279.)/(281.6-279.));target=boundary(np.full(len(idx),np.pi-.12),new_radius[idx]);joint[idx]=stage[idx]+(target-stage[idx])*weight
        idx=np.arange(round(281.6*60),289*60-1);grid=np.linspace(np.pi-.12,.35,10000);points=boundary(grid,np.full_like(grid,1.008));distance=np.r_[0,np.cumsum(abs(np.diff(points)))];u=(t[idx]-281.6)/((idx[-1]/60.)-281.6);theta=np.interp(u**3.*distance[-1],distance,grid);joint[idx]=boundary(theta,new_radius[idx])
        last=idx[-1];target=stage[290*60];joint[last+1]=joint[last]+(target-joint[last])*smooth(.5);joint[last+2]=target
        ramp=np.clip((t-272.)/19.,0.,1.);keyed_stage=env["generate"]("default",env["low"]*(.7+.8*ramp),env["high"]*(1.2-.4*ramp));keyed_route=env["final_route"](keyed_stage)
    f,e=source["first_frame"],source["end_frame_exclusive"]
    result={"version":1,"source_sha256":hashlib.sha256(source_bytes).hexdigest(),"reference_sha256":source["reference_sha256"],"low_gain":1.5,"high_gain":.8,"first_frame":f,"end_frame_exclusive":e,
            "stage":np.column_stack([stage[f:e].real,stage[f:e].imag]).tolist(),"route_first_frame":16380,"route_end_frame_exclusive":17341,
            "route":np.column_stack([route[16380:17341].real,route[16380:17341].imag]).tolist(),"joint_route":np.column_stack([joint[16380:17341].real,joint[16380:17341].imag]).tolist(),"keyed_route":np.column_stack([keyed_route[16380:17341].real,keyed_route[16380:17341].imag]).tolist(),"radius_first_frame":16680,"radius":radius[16680:17339].tolist()}
    output.write_text(json.dumps(result,separators=(",", ":"))+"\n",encoding="utf-8");print("Post 2 independent changed-input probe captured")

if __name__=="__main__":main()
