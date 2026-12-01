"""Capture minimal camera inputs from the original local research scripts.

Run in the original research worktree. Arguments: research directory, approved
score, output JSON. No audio or unrelated source files are included.
"""
import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np


def pairs(values):
    return [[float(x.real), float(x.imag)] for x in values]


def main():
    directory, approved_path, output = map(Path, sys.argv[1:4])
    reference = runpy.run_path(str(directory / "render-inner-eye-smooth-ride.py"))
    offline_t, offline_c, _, _, offline_center, offline_zoom, offline_angle = reference["make_track"]()
    with np.load(directory / "live-spiral-candidate-paths.npz", allow_pickle=True) as candidates:
        signs = [int(x) for x in candidates["signs"][0]]
        eye, witness = complex(candidates["eye"]), complex(candidates["values"][0])
    before_path = directory / "lateralus-rehearsal-camera-bridge-verified.json"
    before_bytes, approved_bytes = before_path.read_bytes(), approved_path.read_bytes()
    before, approved = json.loads(before_bytes), json.loads(approved_bytes)
    if before["fps"] != approved["fps"]:
        raise ValueError("frame clocks differ")
    fps = before["fps"]
    video = np.asarray(before["frames"], dtype=float)
    elapsed = np.arange(len(video))/fps - offline_t[0]
    indices = np.flatnonzero((elapsed >= 0) & (elapsed <= offline_t[-1]-offline_t[0]))
    target = complex(reference["source"]["SEED_END"])
    out = {"version":1, "reference_sha256":hashlib.sha256(approved_bytes).hexdigest(),
           "before_sha256":hashlib.sha256(before_bytes).hexdigest(), "fps":fps,
           "first_frame":int(indices[0]), "offline_time":offline_t.tolist(),
           "offline_seed":pairs(offline_c), "offline_center":pairs(offline_center),
           "offline_zoom":offline_zoom.tolist(), "offline_rotation":offline_angle.tolist(),
           "branch_signs":signs, "target_seed":pairs([target])[0],
           "eye":pairs([eye])[0], "witness":pairs([witness])[0],
           "base_frames":video[indices][:,[0,1,2,3,4,9]].tolist(),
           "provenance":"Original make_track and selected inverse branch, sampled prior camera and seed; no audio."}
    output.write_text(json.dumps(out,separators=(",", ":"))+"\n", encoding="utf-8")
    print(json.dumps({"frames":len(indices),"offline_samples":len(offline_t),"branch_depth":len(signs)}))


if __name__ == "__main__":
    main()
