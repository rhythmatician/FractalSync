"""Capture the original reverse-time inverse-branch landmark for Rust parity."""
# Historical recovery oracle; Rust authority: runtime-core/src/inverse_branch.rs.
# Executable parity and its limits: backend/tests/test_lateralus_recovery_parity.py.

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import make_interp_spline


def complex_array(pairs):
    a=np.asarray(pairs,dtype=float)
    return a[:,0]+1j*a[:,1]


def pairs(values):
    return [[float(v.real),float(v.imag)] for v in values]


def main():
    input_path,output_path=map(Path,sys.argv[1:3])
    raw=input_path.read_bytes()
    d=json.loads(raw)
    t=np.asarray(d["offline_time"])
    old=np.asarray(d["base_frames"])
    seconds=np.arange(d["first_frame"],d["first_frame"]+len(old))/d["fps"]-t[0]
    u=np.clip((seconds-3.7)/1.75,0,1)
    mix=u**4*(35+u*(-84+u*(70-20*u)))
    offline=make_interp_spline(t-t[0],complex_array(d["offline_seed"]),k=5)(seconds)
    base=old[:,0]+1j*old[:,1]
    seed=base+(offline-base)*mix
    end=np.searchsorted(seconds,33.85)
    target=complex(*d["target_seed"])
    reversed_seeds=np.r_[target,seed[:end][::-1]]
    z=(1+np.sqrt(1-4*reversed_seeds))/2
    minimum=float("inf")
    for sign in d["branch_signs"]:
        delta=z-reversed_seeds
        minimum=min(minimum,float(np.min(np.abs(delta))))
        z=sign*np.sqrt(abs(delta))*np.exp(.5j*np.unwrap(np.angle(delta)))
    values=z[:0:-1]
    out={"version":1,"reference_sha256":d["reference_sha256"],"inputs_sha256":hashlib.sha256(raw).hexdigest(),
         "fps":d["fps"],"first_frame":d["first_frame"],"anchor":d["target_seed"],"signs":d["branch_signs"],
         "seeds":pairs(seed[:end]),"landmark":pairs(values),"minimum_radicand":minimum,
         "source":"Original reverse-time numpy phase-unwrapped inverse-branch batch; offline, not causal."}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps({"frames":int(end),"depth":len(d["branch_signs"]),"minimum_radicand":minimum}))


if __name__=="__main__":main()
