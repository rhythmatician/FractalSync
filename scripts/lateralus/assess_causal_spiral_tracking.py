"""Compare a forward-only nearest-root branch tracker to the offline shot.

This is an experiment against one prerecorded trajectory, not a claim of
visual salience, live robustness, or general branch identity.
"""
# Independent offline audit; Rust authority: runtime-core/src/seeded_inverse_branch.rs.
# Registered diagnostic scope: shared/architecture_mirrors.json.

import cmath
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

def pair(v):
    return complex(v[0],v[1])


def main():
    input_path,output_path=map(Path,sys.argv[1:3])
    raw=input_path.read_bytes()
    data=json.loads(raw)
    seed=list(map(pair,data["seeds"]))
    expected=list(map(pair,data["landmark"]))
    anchor=pair(data["anchor"])
    signs=data["signs"]
    if len(seed)!=len(expected) or any(sign not in (-1,1) for sign in signs):
        raise ValueError("invalid recorded branch path")
    # Anchor all selected inverse branches at the established reference seed.
    first=(1+cmath.sqrt(1-4*anchor))/2
    previous=[first]
    for sign in signs:
        previous.append(sign*cmath.sqrt(previous[-1]-anchor))
    def step(previous,c):
        root=cmath.sqrt(1-4*c)
        options=((1+root)/2,(1-root)/2)
        point=min(options,key=lambda z:abs(z-previous[0]))
        current=[point]
        minimum=float("inf")
        for level in range(len(signs)):
            delta=point-c
            minimum=min(minimum,abs(delta))
            root=cmath.sqrt(delta)
            point=min((root,-root),key=lambda z:abs(z-previous[level+1]))
            current.append(point)
        return current,minimum
    def forward(initial):
        previous=initial[:]
        errors=[]
        min_radicand=float("inf")
        for c,target in zip(seed,expected):
            current,minimum=step(previous,c)
            min_radicand=min(min_radicand,minimum)
            previous=current
            errors.append(abs(current[-1]-target))
        return errors,min_radicand
    errors,min_radicand=forward(previous)
    # Diagnostic only: obtain all levels at the first frame from the original
    # backward batch, which uses the future. This is NOT a causal initialization.
    rev=np.r_[anchor,np.asarray(seed)[::-1]]
    z=(1+np.sqrt(1-4*rev))/2
    oracle=[complex(z[-1])]
    for sign in signs:
        delta=z-rev
        z=sign*np.sqrt(abs(delta))*np.exp(.5j*np.unwrap(np.angle(delta)))
        oracle.append(complex(z[-1]))
    oracle_errors,oracle_min=forward(oracle)
    naive_initial,_=step(previous,seed[0])
    latent_differences=[abs(a-b) for a,b in zip(naive_initial,oracle)]
    # In exact arithmetic the landmark determines intermediate inverse levels
    # by forward iteration. Test whether the saved double-precision landmark
    # contains enough numerical information to recover those levels.
    z=expected[0]
    forward_errors=[]
    escape_level=None
    overflow_level=None
    for i in range(1,len(signs)+1):
        z=z*z+seed[0]
        error=abs(z-oracle[-1-i])
        forward_errors.append(error)
        if escape_level is None and abs(z)>16.:
            escape_level=i
        if not (np.isfinite(z.real) and np.isfinite(z.imag)):
            overflow_level=i
            break
    # Test a causal initialization using only the bound anchor and first c:
    # numerically continue along a straight parameter segment before playing.
    # This choice is arbitrary and need not be homotopic to the offline path.
    warmups=[]
    for steps in (16,64,256,1024):
        state=previous[:]
        for i in range(1,steps+1):
            state,_=step(state,anchor+(seed[0]-anchor)*i/steps)
        warm_errors,warm_min=forward(state)
        warmups.append({"steps":steps,"max_complex_error":max(warm_errors,default=0.),
                        "first_error_over_1e-6":next((i for i,e in enumerate(warm_errors) if e>1e-6),None),
                        "minimum_radicand":warm_min})
    thresholds=[1e-12,1e-9,1e-6,1e-3]
    max_error=max(errors,default=0.)
    result={"version":1,"reference_sha256":data["reference_sha256"],
            "input_sha256":hashlib.sha256(raw).hexdigest(),"fps":data["fps"],
            "first_frame":data["first_frame"],"frames":len(seed),"depth":len(signs),
            "algorithm":"forward nearest algebraic root at every inverse level, initialized from fixed final-seed branch",
            "max_complex_error":max_error,"mean_complex_error":sum(errors)/max(len(errors),1),
            "first_errors_over_threshold":{str(threshold):next((i for i,e in enumerate(errors) if e>threshold),None) for threshold in thresholds},
            "minimum_radicand":min_radicand,
            "initial_branch_state_vs_oracle":{"levels_different_over_1e-9":sum(v>1e-9 for v in latent_differences),
                "max_level_difference":max(latent_differences,default=0.),
                "final_landmark_difference":latent_differences[-1]},
            "forward_reconstruction_from_double_precision_endpoint":{
                "first_level_error_over_1e-6":next((i+1 for i,e in enumerate(forward_errors) if e>1e-6),None),
                "first_escape_radius_16":escape_level,"first_nonfinite":overflow_level,
                "levels_attempted":len(forward_errors)},
            "oracle_first_frame_initialization":{"uses_future":True,
                "max_complex_error":max(oracle_errors,default=0.),
                "first_errors_over_threshold":{str(threshold):next((i for i,e in enumerate(oracle_errors) if e>threshold),None) for threshold in thresholds},
                "minimum_radicand":oracle_min},
            "straight_path_initialization_trials":warmups,
            "limitations":"One known path only; no image visibility, branch identity guarantee or live performance evaluation."}
    output_path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":main()
