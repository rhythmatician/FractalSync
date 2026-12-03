"""Test higher precision starting from the already-rounded recorded landmark."""
# Independent offline audit; Rust authority: runtime-core/src/inverse_branch.rs, runtime-core/src/seeded_inverse_branch.rs.
# Registered diagnostic scope: shared/architecture_mirrors.json.

import hashlib
import json
from pathlib import Path
import sys

import mpmath as mp
import numpy as np


def main():
    source_path,output_path=map(Path,sys.argv[1:3])
    raw=source_path.read_bytes()
    data=json.loads(raw)
    seed=np.asarray(data["seeds"],dtype=float)
    seed=seed[:,0]+1j*seed[:,1]
    anchor=complex(*data["anchor"])
    path=np.r_[anchor,seed[::-1]]
    z=(1+np.sqrt(1-4*path))/2
    # Comparison state is the historical offline oracle and uses the future.
    oracle=[complex(z[-1])]
    for sign in data["signs"]:
        delta=z-path
        z=sign*np.sqrt(abs(delta))*np.exp(.5j*np.unwrap(np.angle(delta)))
        oracle.append(complex(z[-1]))
    endpoint=complex(*data["landmark"][0])
    results=[]
    for digits in (17,30,60,100,200):
        with mp.workdps(digits):
            c=mp.mpc(float(seed[0].real),float(seed[0].imag))
            value=mp.mpc(endpoint.real,endpoint.imag)
            first_error=first_escape=None
            attempted=0
            for depth in range(1,len(data["signs"])+1):
                value=value*value+c
                attempted=depth
                reference=mp.mpc(oracle[-1-depth].real,oracle[-1-depth].imag)
                if first_error is None and abs(value-reference)>mp.mpf("1e-6"):
                    first_error=depth
                if first_escape is None and abs(value)>16:
                    first_escape=depth
                # Stop before constructing huge arbitrary-precision exponents.
                if abs(value)>mp.mpf("1e100"):
                    break
            results.append({"digits":digits,"first_error_over_1e-6":first_error,
                            "first_escape_radius_16":first_escape,"levels_attempted":attempted})
    out={"version":1,"reference_sha256":data["reference_sha256"],"input_sha256":hashlib.sha256(raw).hexdigest(),
         "initial_values":"already-rounded binary64 seed and landmark; converted exactly into each working precision",
         "comparison":"offline oracle; uses future trajectory", "results":results,
         "limitations":"Tests precision after rounding only. It does not test computing the original landmark from an exact high-precision representation or recovering branch information from video."}
    output_path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(results))


if __name__=="__main__":main()
