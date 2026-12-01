"""Verify pinch camera release, hold and closing alignment against the score."""
import hashlib
import json
import math
from pathlib import Path
import sys


def smooth(x):
    x = min(max(x, 0.), 1.)
    return x*x*x*(10.+x*(-15.+6.*x))


def main():
    live_path, generator_path, score_path, output_path = map(Path, sys.argv[1:5])
    live_bytes, generator_bytes, score_bytes = (p.read_bytes() for p in (live_path, generator_path, score_path))
    live, generator, score = map(json.loads, (live_bytes, generator_bytes, score_bytes))
    fps = score["fps"]
    if fps != 60 or live["fps"] != fps or generator["fps"] != fps:
        raise ValueError("studio frame clock differs")
    if len(live["frames"]) != len(score["frames"]) or len(generator["frames"]) != len(score["frames"]):
        raise ValueError("studio frame counts differ")
    first = round(520.65*fps)
    release_end = round(520.8*fps)+1
    last = round(531*fps)
    rotation_start = generator["frames"][527*fps][9]
    target = math.pi/2 + round((rotation_start-math.pi/2)/math.pi)*math.pi
    release, errors = [], [0.,0.,0.,0.]
    for i in range(first,last):
        if i < release_end:
            row = live["frames"][i]
            camera = [row[2], row[3], row[4], row[9]]
            release.append(camera)
        else:
            rotation = rotation_start+(target-rotation_start)*smooth((i/fps-527.)/4.)
            camera = [0.,0.,11.,rotation]
        approved = [score["frames"][i][k] for k in (2,3,4,9)]
        errors = [max(errors[k],abs(camera[k]-approved[k])) for k in range(4)]
    if max(errors) > 1e-12:
        raise ValueError(f"pinch camera differs from approved: {errors}")
    out = {"version":1,"reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
           "live_replay_sha256":hashlib.sha256(live_bytes).hexdigest(),
           "generator_sha256":hashlib.sha256(generator_bytes).hexdigest(),"fps":fps,
           "first_frame":first,"end_frame_exclusive":last,"release_end_frame_exclusive":release_end,
           "release_camera":release,"after_release":{"center":[0.,0.],"zoom":11.,
               "rotation_hold":rotation_start,"alignment_start_seconds":527.,"alignment_duration_seconds":4.,
               "rotation_target":target,"shape":"quintic_smoothstep"},
           "audio_drive":"none directly on these camera channels in the verified interval",
           "verification":{"frames":last-first,"max_errors_center_zoom_rotation":errors},
           "provenance":"First frames are derived from verified live inverse-branch release; remaining camera follows original generator and stateful incoming rotation."}
    output_path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(out["verification"]))


if __name__ == "__main__":
    main()
