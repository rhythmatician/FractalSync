"""Compare the source inputs for joint Chorus 1 seed/kick camera replay."""
import cmath
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/"docs/research/lateralus"

def ease(x:float)->float:
    x=max(0.,min(1.,x))
    return x**4*(35.+x*(-84.+x*(70.-20.*x)))

def main()->None:
    trace=json.loads((DIR/"choreography-chorus1-source-trace.json").read_bytes())
    settled=json.loads((DIR/"chorus1-camera-components.json").read_bytes())["settled"]
    raw=Path(sys.argv[1]).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=trace["source_bands_sha256"]:
        raise ValueError("studio band source identity mismatch")
    bands=raw.decode().splitlines()
    low=high=0.
    maximum=0.
    for i,line in enumerate(bands):
        row=line.split()
        if i:
            low+=0.1*(float(row[0])-low)
            high+=0.1*(float(row[2])-high)
        j=i-trace["first_frame"]
        if 0<=j<len(trace["frames"]):
            t=i/60.
            w=ease((t-155.84)/0.8)*(1.-ease((t-166.2)/0.8))
            source=trace["frames"][j]
            z=complex(*source["seed"])+0.00016*w*(0.44*cmath.exp(0.58j*(t-155.84))+0.42*(low-0.48)+0.32j*(high-0.34))
            maximum=max(maximum,abs(z-complex(*settled["seed"][j])),abs(source["zoom"]-settled["baseline_zoom"][j]),abs(source["attack"]-settled["kick_attack"][j]))
    if maximum>1e-12:
        raise ValueError(f"joint source mismatch: {maximum}")
    print(f"Joint Chorus 1 source agreement: {len(trace['frames'])} frames, max error {maximum:.3g}")

if __name__=="__main__":
    main()
