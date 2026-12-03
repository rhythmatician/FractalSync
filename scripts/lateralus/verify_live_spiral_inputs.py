"""Reconstruct the historical live spiral camera from the captured inputs."""
# Independent offline audit; Rust authority: runtime-core/src/inverse_branch.rs.
# Registered diagnostic scope: shared/architecture_mirrors.json.

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import make_interp_spline


def complex_array(pairs):
    values = np.asarray(pairs, dtype=float)
    return values[:, 0] + 1j*values[:, 1]


def main():
    captured_path, score_path = map(Path, sys.argv[1:3])
    captured = json.loads(captured_path.read_text(encoding="utf-8"))
    score_bytes = score_path.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != captured["reference_sha256"]:
        raise ValueError("wrong reference score")
    score = json.loads(score_bytes)
    fps = captured["fps"]
    if fps != score["fps"]:
        raise ValueError("wrong frame clock")
    offline_t = np.asarray(captured["offline_time"])
    first = captured["first_frame"]
    old = np.asarray(captured["base_frames"])
    section = np.arange(first, first+len(old))/fps-offline_t[0]
    def ease(x):
        u = np.clip(x, 0., 1.)
        return u**4 * (35. - 84.*u + 70.*u*u - 20.*u**3)
    def mix(a, b, fraction):
        return a+(b-a)*fraction
    def resample(track):
        return make_interp_spline(offline_t-offline_t[0], track, k=5)(section)
    base_c = old[:,0]+1j*old[:,1]
    seed = mix(base_c, resample(complex_array(captured["offline_seed"])), ease((section-3.7)/1.75))
    roll = resample(np.asarray(captured["offline_rotation"]))
    roll += 2*np.pi*round((old[0,5]-roll[0])/(2*np.pi))
    roll = mix(old[:,5], roll, ease(section/3.2))
    offset_zoom = resample(np.log(np.asarray(captured["offline_zoom"])))
    cap = np.log(24576.)
    offline_peak = np.log(max(captured["offline_zoom"]))
    approach_zoom = np.log(20.) + (offset_zoom-np.log(20.))*(cap-np.log(20.))/(offline_peak-np.log(20.))
    reveal_zoom = np.log(8.) + (offset_zoom-np.log(8.))*(cap-np.log(8.))/(offline_peak-np.log(8.))
    lens = mix(approach_zoom, reveal_zoom, ease((section-10.2)/1.3))
    lens = mix(lens, offset_zoom, ease((section-31.)/2.1))
    lens = mix(np.log(old[:,4]), lens, ease((section-4.1)/1.45))
    scale = np.exp(lens)
    root = -.5*(1+np.sqrt(-3-4*seed))
    end = np.searchsorted(section, 33.85)
    target = complex(*captured["target_seed"])
    eye, witness = complex(*captured["eye"]), complex(*captured["witness"])
    seeds = np.r_[target, seed[:end][::-1]]
    z = (1+np.sqrt(1-4*seeds))/2
    for sign in captured["branch_signs"]:
        delta = z-seeds
        z = sign*np.sqrt(abs(delta))*np.exp(.5j*np.unwrap(np.angle(delta)))
    moving = z[:0:-1]
    center = resample(complex_array(captured["offline_center"]))
    rim = .38*ease((section[:end]-1.8)/1.6)*(1-ease((section[:end]-7.55)/3.35))
    near = moving + (eye-witness)*ease((section[:end]-8.95)/2.25)
    near += 1j*np.exp(-1j*roll[:end])*rim*2.7/scale[:end]
    eye_drop = .21*ease((section[:end]-9.6)/1.8)*(1-ease((section[:end]-13.)/3.))
    near -= 1j*np.exp(-1j*roll[:end])*eye_drop*2.7/scale[:end]
    near = mix(near, root[:end], ease((section[:end]-18.)/10.7))
    center[:end] = mix(near, center[:end], ease((section[:end]-30.)/2.5))
    center = mix(old[:,2]+1j*old[:,3], center, ease((section-2.35)/1.75))
    release = ease((section-35.7)/1.90)
    seed = mix(seed, base_c, release)
    center = mix(center, old[:,2]+1j*old[:,3], release)
    scale = np.exp(mix(np.log(scale), np.log(old[:,4]), release))
    roll = mix(roll, old[:,5], release)
    actual = np.stack([seed.real, seed.imag, center.real, center.imag, scale, roll], axis=1)
    approved = np.asarray(score["frames"])[first:first+len(old)][:,[0,1,2,3,4,9]]
    errors = np.max(np.abs(actual-approved), axis=0)
    print(json.dumps({"first_frame":first,"frames":len(old),"max_absolute_errors":errors.tolist()}))
    if np.max(errors) > 1e-10:
        raise ValueError("captured spiral inputs do not reproduce approved camera")


if __name__ == "__main__":
    main()
