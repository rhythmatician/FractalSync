"""Check the no-low-radius counterfactual and tracked camera end to end."""
# Independent offline audit; Rust authority: runtime-core/src/choreography_chorus2_radial.rs.
# Registered diagnostic scope: shared/architecture_mirrors.json.

import cmath
import json
import math
import sys
import urllib.request
from verify_chorus2_radial_portable import smooth
from verify_chorus2_composite_portable import exit_radial

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:3291"
def get(path: str) -> dict:
    with urllib.request.urlopen(base + path) as response:
        return json.load(response)
def send(plan: dict) -> dict:
    request = urllib.request.Request(base + "/__choreography-preview", data=json.dumps(plan).encode(), headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(request) as response:
        return json.load(response)
score, meta, data = (get(path) for path in ("/__rehearsal.json", "/__choreography-metadata", "/__chorus2-radial.json"))
cues = score["cues"]
plan = {"version":1,"reference_sha256":meta["reference_sha256"],"bands_sha256":meta["bands_sha256"],"scenes":[{"start":cue[0],"end":cues[i+1][0] if i+1<len(cues) else len(score["frames"])/score["fps"],"lanes":[]} for i,cue in enumerate(cues)],"chorus2_radial":{"scale":1,"reference_scale":1}}
assert send(plan)["frames"] == score["frames"]
plan["chorus2_radial"]["scale"] = 0
edited = send(plan)["frames"]
first, end, split = (data[key] for key in ("first_frame", "end_frame_exclusive", "exit_first_frame"))
for frame in range(first,split):
    row=data["samples"][frame-first];t=frame/60;age=t-231.02
    m=cmath.exp(1j*(2.81+.14*math.sin(age*.22)));outward=(m-m*m)/2
    shore=m/2-m*m/4+outward/abs(outward)*(-.105*.60+.012*math.sin(age*1.55))
    disc=1-4*shore;multiplier=1-cmath.sqrt(disc)
    heading=0j if (disc.imag==0 and disc.real<=0) or abs(multiplier)<=1 else (-2/(multiplier*(1-multiplier))).conjugate()/abs(-2/(multiplier*(1-multiplier)))
    cyan=heading*(.034*(row["low"]-.55))*smooth(age/.7)*(1-smooth((age-.47)/.33))
    expected=complex(*row["cymbal"])+cyan
    assert abs(complex(*edited[frame][:2])-expected)<1e-12, frame
frozen=data["samples"][split-first]["low_smoothed"]
for frame in range(split,end):
    expected=complex(*score["frames"][frame][:2])-exit_radial(frame/60,frozen)
    assert abs(complex(*edited[frame][:2])-expected)<1e-12, frame
assert any(edited[i][2:4]!=score["frames"][i][2:4] for i in range(first,end)), "tracked camera did not respond"
for i in range(len(edited)):
    assert edited[i][4:]==score["frames"][i][4:]
    if i<first or i>=end:
        assert edited[i][:2]==score["frames"][i][:2]
plan["chorus2_radial"]={"scale":1,"reference_scale":1,"interpolation":"linear","keyframes":[{"time":231,"value":0},{"time":247.929,"value":0},{"time":247.931,"value":1}]}
keyed=send(plan)["frames"]
for frame in range(first,split):
    assert abs(complex(*keyed[frame][:2])-complex(*edited[frame][:2]))<1e-12, frame
source_scale=(247.93-1e-7-247.929)/.002
age=247.93-1e-7-231.02
direction=cmath.exp(1j*(2.82+.105*math.sin(age*.22)+.012*math.sin(age*1.55)))
base_seed=1.034*direction
def tail(t: float, scale: float) -> complex:
    extra=.012*max(0,min(1,frozen/1.5))*scale*direction
    return (extra/2-((base_seed+extra)**2-base_seed**2)/4)*(1-smooth((t-247.93)/.7))
for frame in range(split,end):
    expected=complex(*score["frames"][frame][:2])+tail(frame/60,source_scale)-tail(frame/60,1)
    assert abs(complex(*keyed[frame][:2])-expected)<1e-12, frame
print("Chorus 2 HTTP: exact default, independently replayed zero-scale seed, tracked camera response, and other channels passed.")
