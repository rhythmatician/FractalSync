"""Recover early phase from the saved generator, pre-edit score, and chorus edit."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ease(x: np.ndarray) -> np.ndarray:
    u = np.clip(x, 0, 1)
    return u**4 * (35 + u * (-84 + u * (70 - 20 * u)))


def main() -> None:
    generator_path, before_path, approved_path, output_path = map(Path, sys.argv[1:5])
    generator_bytes, before_bytes, approved_bytes = (
        p.read_bytes() for p in (generator_path, before_path, approved_path)
    )
    generator, before, approved = map(json.loads, (generator_bytes, before_bytes, approved_bytes))
    fps = approved["fps"]
    if fps != 60 or generator["fps"] != fps or before["fps"] != fps:
        raise ValueError("incompatible sources")
    end = 289 * fps
    source = np.asarray(generator["frames"], dtype=float)[:end, 5]
    prior = np.asarray(before["frames"], dtype=float)[:end, 5]
    target = np.asarray(approved["frames"], dtype=float)[:end, 5]
    t = np.arange(end) / fps
    cues = before["cues"]
    sweeps = []
    offset = np.zeros(end)
    for n, (start, label) in enumerate(cues[:-1]):
        if label in ("Instrumental chorus", "Chorus 1", "Chorus 2"):
            stop = cues[n + 1][0]
            offset += 2.5 * ease((t - start) / (stop - start))
            sweeps.append({"label": label, "start": start, "end": stop, "cycles": 2.5})
    # Historical line 39272 delays the outgoing transition by warping its
    # clock and linearly interpolating the original frame values.
    warped = source.copy()
    indices = np.flatnonzero((t >= 166.2) & (t < 170.8))
    clock = (t[indices] - ease((t[indices] - 166.2) / 4.6)) * fps
    lower = np.floor(clock).astype(int)
    fraction = clock - lower
    warped[indices] = source[lower] * (1 - fraction) + source[lower + 1] * fraction
    prior_error = float(np.max(abs(warped - prior)))
    if prior_error > 1e-12:
        raise ValueError(f"historical warp differs from pre-edit score: {prior_error}")
    correction = warped - source
    changed = np.flatnonzero(abs(correction) > 1e-14)
    reconstructed = source + correction + offset
    error = float(np.max(abs(reconstructed - target)))
    if error > 1e-12:
        raise ValueError(f"approved mismatch: {error}")
    output = {"version": 1, "fps": fps, "reference_sha256": digest(approved_bytes),
              "generator_sha256": digest(generator_bytes), "prior_score_sha256": digest(before_bytes),
              "first_frame": 0, "end_frame_exclusive": end,
              "generator_phase": source.tolist(), "prior_correction": correction.tolist(),
              "prior_correction_nonzero_frames": [int(changed[0]), int(changed[-1] + 1)],
              "handoff_warp": {"history_session_line": 39272, "start": 166.2,
                               "end_exclusive": 170.8, "maximum_delay_seconds": 1.0,
                               "easing": "septic smoothstep", "sampling": "linear frame interpolation",
                               "max_pre_edit_error": prior_error},
              "chorus_sweeps": sweeps, "phase": reconstructed.tolist(), "max_phase_error": error,
              "limitations": "The generator baseline is saved frame samples, not independently editable source drivers. The handoff correction is a verified historical frame-clock warp. Chorus sweeps are historical authored automation. Studio inputs and browser/offline presentation remain separate."}
    output_path.write_text(json.dumps(output, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"frames": end, "max_phase_error": error, "prior_correction_nonzero_frames": output["prior_correction_nonzero_frames"]}))


if __name__ == "__main__":
    main()
