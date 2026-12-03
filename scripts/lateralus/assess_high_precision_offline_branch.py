"""Recompute the historical inverse chain at high precision, offline only."""
# Independent offline audit; Rust authority: runtime-core/src/inverse_branch.rs, runtime-core/src/seeded_inverse_branch.rs.
# Registered diagnostic scope: shared/architecture_mirrors.json.

import hashlib
import json
from pathlib import Path
import sys

import mpmath as mp


def main():
    source_path,output_path=map(Path,sys.argv[1:3])
    digits=int(sys.argv[3]) if len(sys.argv)>3 else 80
    raw=source_path.read_bytes()
    data=json.loads(raw)
    with mp.workdps(digits):
        def c(pair):
            # Convert the stored binary64 values exactly: no lost digits are
            # claimed for the historical seed trajectory itself.
            return mp.mpc(float(pair[0]),float(pair[1]))
        seeds=[c(data["anchor"])]+[c(v) for v in reversed(data["seeds"])]
        points=[(1+mp.sqrt(1-4*x))/2 for x in seeds]
        levels=[points[-1]]
        minimum=mp.inf
        for sign in data["signs"]:
            output=[]
            previous=None
            for point,seed in zip(points,seeds):
                delta=point-seed
                minimum=min(minimum,abs(delta))
                root=mp.sqrt(delta)
                if previous is None:
                    root*=sign
                elif abs(-root-previous)<abs(root-previous):
                    root=-root
                output.append(root)
                previous=root
            points=output
            levels.append(points[-1])
        value=levels[-1]
        initial=value
        first_error=None
        max_error=mp.mpf("0")
        for depth in range(1,len(data["signs"])+1):
            value=value*value+seeds[-1]
            error=abs(value-levels[-1-depth])
            max_error=max(max_error,error)
            if first_error is None and error>mp.mpf("1e-6"):
                first_error=depth
            if abs(value)>mp.mpf("1e100"):
                break
        recorded=complex(*data["landmark"][0])
        endpoint_delta=abs(initial-mp.mpc(recorded.real,recorded.imag))
        out={"version":1,"reference_sha256":data["reference_sha256"],"input_sha256":hashlib.sha256(raw).hexdigest(),
             "working_decimal_digits":digits,"trajectory_frames":len(data["seeds"]),"inverse_depth":len(data["signs"]),
             "initial_landmark_real":mp.nstr(initial.real,digits),"initial_landmark_imag":mp.nstr(initial.imag,digits),
             "difference_from_saved_binary64":mp.nstr(endpoint_delta,15),
             "recovered_levels":depth,"first_forward_error_over_1e-6":first_error,
             "maximum_forward_error":mp.nstr(max_error,15),"minimum_inverse_radicand":mp.nstr(minimum,15),
             "limitations":"Offline computation uses the entire future seed trajectory and exact binary64 seed inputs; high-precision state is not a causal initializer for a new performance."}
    output_path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:out[k] for k in ("working_decimal_digits","recovered_levels","first_forward_error_over_1e-6","maximum_forward_error","difference_from_saved_binary64")}))


if __name__=="__main__":main()
