"""Matched competing-model sensitivity and clock forecast ablations."""
import argparse
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path

from competing_clock_models import Config, validate_tracks
from check_fullrate_clock_forecasts import evaluate, load, singles
from persistent_common_clock import build_tracks


def configurations():
    c=Config()
    return {"reference":c,
            "likelihood_only":replace(c,require_equivalence=False),
            "colored":replace(c,sigma_turns=0.08,correlation_seconds=0.30),
            "colored_likelihood_only":replace(c,sigma_turns=0.08,correlation_seconds=0.30,require_equivalence=False),
            "shorter":replace(c,window_seconds=5.0,min_turns=1.0,min_seconds=1.5),
            "looser_equivalence":replace(c,relative_rate_tolerance=0.01)}


def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def run(trace, output, forecast=False, keep_trace=False):
    output.mkdir(parents=True,exist_ok=True)
    header,rows=load(trace)
    persistent,base=build_tracks(rows,"persistent")
    out={"schema":"competing-clock-model-replay/1","source_sha256":digest(trace),
         "capture":header,"persistent":base,"variants":{},"forecasts":[]}
    tracks={"single":singles(rows),"persistent":persistent}
    for name,cfg in configurations().items():
        gated,s,evidence=validate_tracks(rows,persistent,cfg,keep_trace and name in ("reference","colored_likelihood_only"))
        out["variants"][name]=s
        if name in ("reference","likelihood_only","colored_likelihood_only"):
            tracks[name]=gated
        if evidence:
            with gzip.open(output/(name+"-evidence.jsonl.gz"),"wt") as f:
                for record in evidence:
                    f.write(json.dumps(record,separators=(",",":"),allow_nan=False)+"\n")
        print(name,s["windows"]["all"],flush=True)
        (output/"model-replay-results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    if forecast:
        # Use identical single-clock baseline and selector for every pair policy.
        for h in (5,24):
            for name in ("persistent","reference","likelihood_only","colored_likelihood_only"):
                r=evaluate(rows,{"single":tracks["single"],name:tracks[name]},h)
                records=r.pop("records")
                r["pair_policy"]=name
                out["forecasts"].append(r)
                if keep_trace:
                    with gzip.open(output/f"forecast-{name}-{h}.json.gz","wt") as f:
                        json.dump({"columns":r["columns"],"records":records},f,separators=(",",":"),allow_nan=False)
                print(h,name,{k:r['windows']['all'][k] for k in ("history","single_adaptive","pair_adaptive","combined")},flush=True)
                (output/"model-replay-results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--forecast",action="store_true")
    p.add_argument("--keep-trace",action="store_true")
    a=p.parse_args()
    run(a.trace,a.output,a.forecast,a.keep_trace)
