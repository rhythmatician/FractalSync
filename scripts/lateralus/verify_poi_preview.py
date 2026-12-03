"""Exercise no-op and edited-c point tracking against a local preview server."""
# Independent offline audit; Rust authority: runtime-core/src/point_of_interest.rs, runtime-core/src/choreography_tracking.rs.
# Registered diagnostic scope: shared/architecture_mirrors.json.

import cmath
import json
from pathlib import Path
import sys
import urllib.request


def main():
    base=sys.argv[1].rstrip("/")
    def get(path):
        with urllib.request.urlopen(base+path) as response:
            return json.load(response)
    metadata=get("/__choreography-metadata")
    score=get("/__rehearsal.json")
    if not metadata["poi_tracking_available"]:
        raise ValueError("verified point-of-interest evidence unavailable")
    def preview(scenes):
        document={"version":1,"reference_sha256":metadata["reference_sha256"],
                  "bands_sha256":metadata["bands_sha256"],"scenes":scenes}
        request=urllib.request.Request(base+"/__choreography-preview",json.dumps(document).encode(),
                                       {"Content-Type":"application/json"},method="POST")
        with urllib.request.urlopen(request,timeout=120) as response:
            return json.load(response)
    original=score["frames"]
    assert preview([])["frames"]==original
    scene={"start":234.,"end":235.,"lanes":[{"parameter":"seed_real","keyframes":[{"time":234.,"value":1e-6}]}]}
    edited=preview([scene])["frames"]
    # At 234 s the Chorus 2 follow weight has reached one, so the historical
    # fixed point gives an independent expected correction.
    i=234*score["fps"]
    c=complex(*original[i][:2]); changed=complex(*edited[i][:2])
    point=lambda x:.5*(1-cmath.sqrt(1-4*x))
    expected=complex(*original[i][2:4])+point(changed)-point(c)
    error=abs(complex(*edited[i][2:4])-expected)
    if error>1e-12 or changed==c or edited[i+60]!=original[i+60]:
        raise ValueError(f"incorrect tracked edit, scope or unchanged output: {error}")
    release=json.loads((Path(__file__).resolve().parents[2]/"docs/research/lateralus/human-solo-camera.json").read_bytes())
    for t in (399.5,401.0):
        scene={"start":t,"end":t+.2,"lanes":[{"parameter":"seed_real","keyframes":[{"time":t,"value":1e-6}]}]}
        edited=preview([scene])["frames"]
        i=round(t*score["fps"])
        c=complex(*original[i][:2]); changed=complex(*edited[i][:2])
        point=lambda x:-.5*(1+cmath.sqrt(-3-4*x))
        weight=1. if t<400.95 else 1.-release["tracked_release"]["release_weight"][i-release["fill_first_frame"]]
        expected=complex(*original[i][2:4])+(point(changed)-point(c))*weight
        human_error=abs(complex(*edited[i][2:4])-expected)
        if human_error>1e-12 or changed==c:
            raise ValueError(f"incorrect Human tracked edit at {t}: {human_error}")
    print(json.dumps({"scope":metadata["poi_tracking_scope"],"no_op_exact":True,"tracked_center_error":error,"human_hold_and_release":True}))


if __name__=="__main__":main()
