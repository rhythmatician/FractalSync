"""Recover the held-chord handoff, zoom Drive and closing camera alignment."""
import hashlib
import json
import math
from pathlib import Path
import sys


def smooth(x):
    x = min(max(x, 0.), 1.)
    return x*x*x*(10. + x*(-15. + 6.*x))


def main():
    band_path, generator_path, score_path, output_path = map(Path, sys.argv[1:5])
    band_bytes, generator_bytes, score_bytes = (p.read_bytes() for p in (band_path, generator_path, score_path))
    bands = [[float(v) for v in row.split()] for row in band_bytes.decode("utf-8").splitlines() if row.strip()]
    generator, score = json.loads(generator_bytes), json.loads(score_bytes)
    fps, frames = score["fps"], score["frames"]
    if fps != 60 or generator["fps"] != fps or len(bands) != len(frames) or len(generator["frames"]) != len(frames):
        raise ValueError("studio source clock or frame length differs")
    body, kick, attacks = 0., 0., []
    for row in bands:
        body += (row[0]-body)*.09
        attack = min(max((row[0]-body-.09)/.62, 0.), 1.)
        kick = max(attack, kick*.84)
        attacks.append(kick)
    first_rotation = 527*fps
    start_rotation = generator["frames"][first_rotation][9]
    vertical = math.pi/2
    # Original exit seed is -10, so its dust-axis target is pi/2 modulo pi.
    # There is no tie at this known starting angle, so Python's nearest-integer
    # choice agrees with the historical Rust result.
    final_rotation = vertical + round((start_rotation-vertical)/math.pi)*math.pi
    rotation_errors, center_errors, rotation_values = [], [], []
    for i in range(first_rotation, len(frames)):
        time = i/fps
        rotation = start_rotation+(final_rotation-start_rotation)*smooth((time-527.)/4.)
        rotation_errors.append(abs(rotation-frames[i][9]))
        center_errors.extend([abs(frames[i][2]), abs(frames[i][3])])
        rotation_values.append(rotation)
    first_zoom = 531*fps
    zoom_values, zoom_errors = [], []
    for i in range(first_zoom, len(frames)):
        time = i/fps
        remaining = min(max(1.-(time-533.)/31.25, 0.), 1.)
        pullback = smooth(1.-remaining**3)
        fade_kick = 1.-smooth((time-552.25)/12.)
        drive = .32*attacks[i]*fade_kick
        exit_progress = min(max((time-546.)/18.25, 0.), 1.)
        exit_mix = exit_progress**2*(3.-2.*exit_progress)
        base = 2.4*math.pow(1.05/2.4, pullback)*math.pow(.32/1.05, exit_mix)
        unblended = (2.4*math.pow(1.05/2.4, pullback)*(1.+drive))*math.pow(.32/1.05, exit_mix)
        blend = smooth((time-531.)/.7)
        final = 11.*math.pow(unblended/11., blend) if blend < 1. else unblended
        authored = 11.*math.pow(base/11., blend) if blend < 1. else base
        drive_multiplier = math.pow(1.+drive, blend)
        zoom_errors.append(abs(final-frames[i][4]))
        zoom_values.append({"authored_zoom":authored, "kick_attack":attacks[i],
                            "kick_gain":.32*fade_kick, "transition_blend":blend,
                            "kick_multiplier":drive_multiplier, "final_zoom":final})
    errors = {"max_zoom_error":max(zoom_errors), "max_rotation_error":max(rotation_errors),
              "max_center_error":max(center_errors)}
    if max(errors.values()) > 1e-12:
        raise ValueError(f"outro camera differs from approved: {errors}")
    out = {"version":1, "reference_sha256":hashlib.sha256(score_bytes).hexdigest(),
           "bands_sha256":hashlib.sha256(band_bytes).hexdigest(),
           "generator_sha256":hashlib.sha256(generator_bytes).hexdigest(), "fps":fps,
           "zoom_first_frame":first_zoom, "zoom_frames":zoom_values,
           "rotation_first_frame":first_rotation, "rotation":rotation_values,
           "center":[0.,0.], "center_first_frame":first_rotation,
           "zoom_transition":{"start_seconds":531.,"duration_seconds":.7,"prior_zoom":11.,"shape":"quintic_smoothstep_geometric"},
           "rotation_alignment":{"start_seconds":527.,"duration_seconds":4.,"start_radians":start_rotation,
                                 "target_radians":final_rotation,"shape":"quintic_smoothstep"},
           "source":"studio_features_and_generator_rotation_state", "verification":errors}
    output_path.write_text(json.dumps(out,separators=(",", ":"))+"\n",encoding="utf-8")
    print(json.dumps({"zoom_frames":len(zoom_values),"rotation_frames":len(rotation_values),**errors}))


if __name__ == "__main__":
    main()
