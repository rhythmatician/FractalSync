"""Replay the source-backed, stateful post-chorus camera rotation.

The target and gate zoom are captured source inputs, not live controls. This
verifier deliberately does not claim that either input has been recomputed.
"""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/research/lateralus/pre2-post2-camera.json"
SCORE = ROOT / "docs/research/lateralus/choreography-snapshot.json"


def smooth(value: float) -> float:
    x = max(0.0, min(1.0, value))
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def solo_rotation(time: float) -> float:
    age = time - 247.93
    return 0.2 * math.sin(2.0 * math.pi * age / (4.0 * 3.0 * 0.705881)) + 0.46 * age


def authored_target(frame: int, fps: int) -> float:
    previous = solo_rotation(271.71 - 1e-7)
    return previous * (1.0 - smooth((frame / fps - 271.71) / 0.7))


def replay(data: dict) -> list[float]:
    source = data["postchorus2"]
    gate = source["rotation_gate"]
    desired = source["rotation_desired"]
    zooms = source["rotation_gate_zoom"]
    if len(desired) != len(zooms):
        raise ValueError("target and gate zoom lengths differ")
    state = gate["initial_state"]
    previous_target = gate["initial_desired"]
    previous_zoom = gate["initial_zoom"]
    minimum = gate["minimum_zoom"]
    full = gate["full_gain_zoom"]
    limit = gate["max_radians_per_frame"]
    if full <= minimum or limit <= 0:
        raise ValueError("invalid rotation gate")
    out = []
    for target, zoom in zip(desired, zooms):
        if not all(map(math.isfinite, (target, zoom))):
            raise ValueError("nonfinite rotation input")
        if zoom >= minimum and previous_zoom >= minimum:
            delta = max(-limit, min(limit, target - previous_target))
            state += delta * smooth((zoom - minimum) / (full - minimum))
        previous_target, previous_zoom = target, zoom
        out.append(state)
    return out


def main() -> None:
    evidence = json.loads(EVIDENCE.read_bytes())
    score_bytes = SCORE.read_bytes()
    if hashlib.sha256(score_bytes).hexdigest() != evidence["reference_sha256"]:
        raise ValueError("reference score identity mismatch")
    score = json.loads(score_bytes)
    source = evidence["postchorus2"]
    first, end = source["first_frame"], source["end_frame_exclusive"]
    expected = [frame[9] for frame in score["frames"][first:end]]
    actual = replay(evidence)
    if len(actual) != len(expected):
        raise ValueError("rotation coverage mismatch")
    error = max(abs(a - b) for a, b in zip(actual, expected))
    if error > 1e-12:
        raise ValueError(f"rotation mismatch: {error}")
    authored = [authored_target(frame, evidence["fps"]) for frame in range(first, end)]
    target_error = max(abs(a - b) for a, b in zip(authored, source["rotation_desired"]))
    if target_error > 1e-12:
        raise ValueError(f"authored target mismatch: {target_error}")
    print(f"post-chorus rotation: {len(actual)} frames, maximum error {error:.3g}; "
          f"authored target maximum error {target_error:.3g}")


if __name__ == "__main__":
    main()
