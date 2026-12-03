"""Test forward continuation from a cached, offline-selected branch state.

The initialization comes from the original shot's full future trajectory.
This experiment does not claim that the cache fits arbitrary performances.
"""
# Historical recovery oracle; Rust authority: runtime-core/src/seeded_inverse_branch.rs, runtime-core/src/inverse_branch.rs.
# Executable parity and its limits: backend/tests/test_lateralus_recovery_parity.py.

import cmath
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def main():
    source_path,output_path=map(Path,sys.argv[1:3])
    raw=source_path.read_bytes()
    d=json.loads(raw)
    pairs=np.asarray(d["seeds"],dtype=float)
    seeds=pairs[:,0]+1j*pairs[:,1]
    anchor=complex(*d["anchor"])
    signs=d["signs"]
    def offline(path):
        rev=np.r_[anchor,path[::-1]]
        z=(1+np.sqrt(1-4*rev))/2
        first=[complex(z[-1])]
        for sign in signs:
            delta=z-rev
            z=sign*np.sqrt(abs(delta))*np.exp(.5j*np.unwrap(np.angle(delta)))
            first.append(complex(z[-1]))
        return z[:0:-1],first
    _,cached=offline(seeds)
    def follow(path):
        previous=cached[:]
        output=[]
        minimum_gap=float("inf")
        for c in path:
            root=cmath.sqrt(1-4*c)
            candidates=((1+root)/2,(1-root)/2)
            gap=abs(abs(candidates[0]-previous[0])-abs(candidates[1]-previous[0]))
            minimum_gap=min(minimum_gap,gap)
            point=min(candidates,key=lambda z:abs(z-previous[0]))
            current=[point]
            for level in range(len(signs)):
                root=cmath.sqrt(point-c)
                gap=abs(abs(root-previous[level+1])-abs(-root-previous[level+1]))
                minimum_gap=min(minimum_gap,gap)
                point=min((root,-root),key=lambda z:abs(z-previous[level+1]))
                current.append(point)
            previous=current
            output.append(point)
        return np.asarray(output),minimum_gap
    u=np.arange(len(seeds))/(len(seeds)-1)
    envelope=np.sin(np.pi*u)**2
    phase=2*np.pi*np.arange(len(seeds))/240.
    trials=[]
    for amplitude in (0.,1e-8,1e-6,1e-4,1e-3):
        path=seeds+amplitude*envelope*np.exp(1j*phase)
        target,_=offline(path)
        result,margin=follow(path)
        error=np.abs(result-target)
        trials.append({"perturbation_amplitude":amplitude,"max_complex_error":float(np.max(error)),
                       "first_error_over_1e-6":next((int(i) for i in np.flatnonzero(error>1e-6)),None),
                       "min_nearest_root_distance_margin":float(margin)})
        if amplitude==1e-4 and len(sys.argv)>3:
            case={"version":1,"reference_sha256":d["reference_sha256"],
                  "source_sha256":hashlib.sha256(raw).hexdigest(),"fps":d["fps"],
                  "amplitude":amplitude,"seeds":[[float(v.real),float(v.imag)] for v in path],
                  "offline_landmark":[[float(v.real),float(v.imag)] for v in target],
                  "source":"Synthetic smooth perturbation; offline reference uses its complete future trajectory."}
            Path(sys.argv[3]).write_text(json.dumps(case,separators=(",", ":"))+"\n",encoding="utf-8")
    out={"version":1,"reference_sha256":d["reference_sha256"],"input_sha256":hashlib.sha256(raw).hexdigest(),
         "first_seed":[float(seeds[0].real),float(seeds[0].imag)],
         "cached_initial_levels":[[float(z.real),float(z.imag)] for z in cached],"branch_depth":len(signs),
         "initialization_provenance":"Computed offline using original full future seed trajectory, bound to this first seed and branch.",
         "trials":trials,"limitations":"Synthetic perturbations of one known trajectory; no rendered landmark visibility or new-performance generalization tested. A cache mismatch or ambiguous root must not be silently accepted."}
    output_path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(trials))


if __name__=="__main__":main()
