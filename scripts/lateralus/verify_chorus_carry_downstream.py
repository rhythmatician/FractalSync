"""Audit how a carried chorus phase shift flows through recovered sources."""
import hashlib
import json
from pathlib import Path

import numpy as np

from verify_solo2_phase_portable import reproduce as solo_phase


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def ease(x: np.ndarray) -> np.ndarray:
    x=np.clip(x,0,1)
    return x**4*(35+x*(-84+x*(70-20*x)))


def main() -> None:
    names = ("bridge-phase-components.json", "swing-phase-components.json", "human-palette-score.json", "solo2-phase-components.json", "finale-phase-components.json", "pinch-outro-phase-components.json")
    docs = [json.loads((DIR/name).read_bytes()) for name in names]
    reference = hashlib.sha256((DIR/"choreography-snapshot.json").read_bytes()).hexdigest()
    if any(doc["reference_sha256"] != reference for doc in docs):
        raise ValueError("reference score identity mismatch")
    bridge,swing,human,solo,finale,pinch=docs
    out = {}
    for shift in (.37, 1.2):
        result = {}
        original=np.asarray(bridge["generator_phase"])+bridge["carried_chorus_cycles"]
        freeze=np.asarray(bridge["freeze_weight"])
        baseline=original+(bridge["anchor_phase"]-original)*freeze+np.asarray(bridge["late_ramp"])
        if np.max(np.abs(baseline-np.asarray(bridge["phase"]))) > 1e-11:
            raise ValueError("bridge reference mismatch")
        moved=original+shift+(bridge["anchor_phase"]+shift-original-shift)*freeze+np.asarray(bridge["late_ramp"])
        result["bridge"]=float(np.max(np.abs(moved-baseline-shift)))
        time=np.arange(swing["first_frame"],swing["end_frame_exclusive"])/swing["fps"]
        relative=(time-372.0)/5.0*ease((time-372.0)/1.5)
        phase=swing["anchor_phase"]+relative
        if np.max(np.abs(phase-np.asarray(swing["phase"]))) > 1e-11:
            raise ValueError("swing reference mismatch")
        moved=swing["anchor_phase"]+shift+relative
        result["swing"]=float(np.max(np.abs(moved-phase-shift)))
        t=np.arange(human["phase_first_frame"],human["phase_end_frame_exclusive"])/human["fps"]
        u=np.clip((t-396.0)/3.0,0,1)
        relative=4.8+.6*(u-7*u**5+14*u**6-10*u**7+2.5*u**8)
        held=swing["anchor_phase"]+relative
        if np.max(np.abs(held-np.asarray(human["phase"]))) > 1e-11:
            raise ValueError("human held reference mismatch")
        shifted=swing["anchor_phase"]+shift+relative
        result["human_held"]=float(np.max(np.abs(shifted-held-shift)))
        fs=human["fill_phase_source"]
        baseline=7.5+.69+.07*np.asarray(fs["baseline_mid_smoothed"])+.20*np.asarray(fs["baseline_high_rms"])
        t=np.arange(human["fill_phase_first_frame"],human["fill_phase_end_frame_exclusive"])/human["fps"]
        def fill(start:float, base:np.ndarray)->np.ndarray:
            offset=start-base[0];offset-=round(float(offset))
            return base+offset*(1-ease((t-400.95)/1.25))
        original_fill=fill(held[-1],baseline)
        if np.max(np.abs(original_fill-np.asarray(human["fill_phase"]))) > 1e-11:
            raise ValueError("human fill reference mismatch")
        shifted_fill=fill(shifted[-1],baseline+shift)
        result["human_fill"]=float(np.max(np.abs(shifted_fill-original_fill-shift)))
        changed=dict(solo);changed["generator_phase"]=(np.asarray(solo["generator_phase"])+shift).tolist()
        result["solo2"]=float(np.max(np.abs(solo_phase(changed)-solo_phase(solo)-shift)))
        base=np.asarray(finale["generator_phase"]);sweep=np.asarray(finale["sweep"])
        result["finale"]=float(np.max(np.abs((base+shift+sweep)-(base+sweep)-shift)))
        base=np.asarray(pinch["generator_phase"])+pinch["carried_cycles"]
        result["pinch_outro"]=float(np.max(np.abs((base+shift)-base-shift)))
        if max(result.values()) > 1e-11:
            raise ValueError(f"phase carry mismatch for {shift}: {result}")
        out[str(shift)]=result
    print(json.dumps(out))


if __name__ == "__main__":
    main()
