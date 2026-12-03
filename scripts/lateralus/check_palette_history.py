"""Check the recovered Human phase against the approved studio score.

When the original local pre-edit checkpoint is present, also check the
earlier Swing phase edit. This does not test visual equivalence of exports.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCORE = ROOT / "docs/research/lateralus/choreography-snapshot.json"
CHECKPOINT = ROOT.parent / "FractalSync/tmp/live-setlist/lateralus-before-spiral-tame.json"
SCORE_HASH = "adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565"
CHECKPOINT_HASH = "6c594abed07310e734e562bcb58c0e99aa9e4c942fed092d4910314d2aba7874"
CHORUS_CHECKPOINT = ROOT.parent / "FractalSync/tmp/live-setlist/lateralus-before-chorus-gradient-phase.json"
CHORUS_HASH = "bc650babbfabcfd7b62230bf7bd8fa7236fcdeb401ea339ded8b39a782843d9e"
BANDS = ROOT.parent / "FractalSync/tmp/live-setlist/lateralus-full-bands.txt"
BANDS_HASH = "25671e10faee6c6372ed8f46e95fc80035f829254d7e515995aba4560996271a"
HUMAN_TRACES = ROOT / "docs/research/lateralus/palette-human-traces.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def smooth7(value: float) -> float:
    u = max(0.0, min(1.0, value))
    return u**4 * (35 + u * (-84 + u * (70 - 20 * u)))


def main() -> None:
    assert sha256(SCORE) == SCORE_HASH, "Unexpected score; audit before comparing."
    score = json.loads(SCORE.read_text(encoding="utf-8"))
    fps = score["fps"]
    frames = score["frames"]
    assert fps == 60
    anchor = frames[round(396 * fps)][5]
    assert anchor == 12.394799727691964
    error = 0.0
    for i in range(round(396 * fps), round(400.95 * fps)):
        t = i / fps
        u = max(0.0, min(1.0, (t - 396) / 3))
        expected = anchor + 0.6 * (u - 7 * u**5 + 14 * u**6 - 10 * u**7 + 2.5 * u**8)
        error = max(error, abs(frames[i][5] - expected))
    assert error <= 2e-14, f"Human phase differs: {error}"
    print(f"Human recorded phase: max error {error:.3g}")

    traces = json.loads(HUMAN_TRACES.read_text(encoding="utf-8"))
    assert traces["reference_sha256"] == SCORE_HASH
    assert traces["rehearsal_html_sha256"] == sha256(ROOT / "scripts/lateralus/rehearsal.html")
    assert traces["palette_module_sha256"] == sha256(ROOT / "scripts/lateralus/rehearsal-palette.js")
    assert traces["sample_rate_hz"] == fps and traces["start_seconds"] == 372
    trace_error = 0.0
    for offset, row in enumerate(traces["frames"]):
        i = 372 * fps + offset
        t = i / fps
        w = smooth7((t - 395.5) / 3.5) * (1 - smooth7((t - 400.95) / 1.05))
        phase_add = (0.5 * smooth7((t - 397.5) / 1.5) - 0.4 * smooth7((t - 398.9) / 1.65))
        phase_add *= 1 - smooth7((t - 400.95) / 1.05)
        sat_add = (0.78 - frames[i][6]) * w
        expected = (
            frames[i][5], phase_add, frames[i][5] + phase_add,
            frames[i][6], sat_add, frames[i][6] + sat_add,
            32 * (1 + 8 * w), (1 + 8 * w) ** 0.5,
        )
        trace_error = max(trace_error, *(abs(a - b) for a, b in zip(row, expected)))
    assert len(traces["frames"]) == 30 * fps
    assert trace_error <= 2e-14, f"Human renderer trace differs: {trace_error}"
    print(f"Human frame-sampled renderer composition: max error {trace_error:.3g}")

    if CHORUS_CHECKPOINT.exists():
        assert sha256(CHORUS_CHECKPOINT) == CHORUS_HASH, "Unexpected chorus checkpoint."
        old_chorus = json.loads(CHORUS_CHECKPOINT.read_text(encoding="utf-8"))["frames"]
        labels = ("Instrumental chorus", "Chorus 1", "Chorus 2")
        cues = score["cues"]
        windows = []
        for label in labels:
            index = next(i for i, cue in enumerate(cues) if cue[1] == label)
            windows.append((cues[index][0], cues[index + 1][0]))
        error = 0.0
        for lo, hi in ((74, 98), (153, 166), (232, 247)):
            for i in range(round(lo * fps), round(hi * fps)):
                t = i / fps
                offset = sum(2.5 * smooth7((t - start) / (end - start)) for start, end in windows)
                difference = (frames[i][5] - old_chorus[i][5] - offset + 0.5) % 1 - 0.5
                error = max(error, abs(difference))
        assert error <= 2e-14, f"Chorus phase differs: {error}"
        print(f"Chorus phase modulo one cycle: max error {error:.3g}")
    else:
        print("Chorus checkpoint unavailable; chorus-delta check skipped.")

    if BANDS.exists():
        assert sha256(BANDS) == BANDS_HASH, "Unexpected three-band file."
        bands = [list(map(float, line.split())) for line in BANDS.read_text().splitlines()]
        assert len(bands) == len(frames)
        error = 0.0
        for i in range(round(531.7 * fps), len(frames)):
            low, mid = bands[i][:2]
            error = max(error, abs(frames[i][5] - (18.53 + 0.18 * low + 0.36 * mid)))
            assert frames[i][6] == 0.78 and frames[i][8] == 0
        assert error <= 2e-14, f"Outro phase differs: {error}"
        print(f"Outro recorded phase: max error {error:.3g}")
    else:
        print("Original bands unavailable; outro phase check skipped.")

    if not CHECKPOINT.exists():
        print("Swing checkpoint unavailable; earlier-delta check skipped.")
        return
    assert sha256(CHECKPOINT) == CHECKPOINT_HASH, "Unexpected historical checkpoint."
    old = json.loads(CHECKPOINT.read_text(encoding="utf-8"))["frames"]
    error = 0.0
    for i in range(round(372 * fps), round(396 * fps)):
        t = i / fps
        prior = 0.55 * smooth7((t - 370.5) / (399 - 370.5))
        prior *= 1 - smooth7((t - 397.5) / 1.5)
        new = (t - 372) / 5 * smooth7((t - 372) / 1.5)
        error = max(error, abs(frames[i][5] - (old[i][5] + new - prior)))
    assert error <= 2e-14, f"Swing phase differs: {error}"
    print(f"Swing historical phase delta: max error {error:.3g}")


if __name__ == "__main__":
    main()
