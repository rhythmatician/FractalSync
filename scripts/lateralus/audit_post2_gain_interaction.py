"""Replay Post 2 at multiple input scales and quantify nonlinear coupling.

Usage: python audit_post2_gain_interaction.py LOCAL_STUDIO_EVIDENCE_DIR
Uses the previously recovered source replay and its full historical inputs.
"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "docs/research/lateralus"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    local = Path(sys.argv[1])
    evidence = json.loads((DIR / "choreography-postchorus2-full-c-components.json").read_bytes())
    score = DIR / "choreography-snapshot.json"
    b3, b5 = local / "lateralus-full-bands.txt", local / "lateralus-full-bands-guitar.txt"
    redo, prior = local / "lateralus-before-postchorus2-redo.json", local / "lateralus-before-cardioid-run-20261130.json"
    expected = {score: evidence["reference_sha256"], b3: evidence["bands_sha256"], b5: evidence["source_bands_sha256"], redo: evidence["historical_snapshot_sha256"]["before_redo"], prior: evidence["historical_snapshot_sha256"]["before_cardioid_run"]}
    for name, digest in evidence["historical_replay_sha256"].items():
        expected[local / f"post2-recovery-{name}.json"] = digest
    for path, digest in expected.items():
        if sha(path) != digest:
            raise ValueError(f"historical source identity mismatch: {path.name}")
    with tempfile.TemporaryDirectory(prefix="fractal-post2-audit-") as temporary:
        old_args = sys.argv[:]
        try:
            sys.argv = ["recover_post2_full_components.py", str(score), str(b3), str(b5), str(redo), str(prior), str(local), str(Path(temporary)/"replay.json")]
            with contextlib.redirect_stdout(io.StringIO()):
                env = runpy.run_path(str(ROOT / "scripts/lateralus/recover_post2_full_components.py"))
        finally:
            sys.argv = old_args
    low, high = env["low"], env["high"]
    first, last = env["first"], env["last"]
    generate, final_route = env["generate"], env["final_route"]
    def calculate(low_scale: float, high_scale: float) -> np.ndarray:
        return final_route(generate("default", low*low_scale, high*high_scale))[first:last]
    original = calculate(1, 1)
    result = {}
    for name, low0, high0, low2, high2 in (("low", 0, 1, 2, 1), ("high", 1, 0, 1, 2)):
        zero, twice = calculate(low0, high0), calculate(low2, high2)
        nonlinear = twice-(2*original-zero)
        result[name] = {"max_linear_prediction_error": float(np.max(np.abs(nonlinear))), "max_original_to_zero": float(np.max(np.abs(original-zero))), "peak_frame": int(first+np.argmax(np.abs(nonlinear)))}
    payload = {"version": 1, "reference_sha256": evidence["reference_sha256"], "source_recovery_sha256": sha(ROOT / "scripts/lateralus/recover_post2_full_components.py"), "first_frame": first, "end_frame_exclusive": last, "input_scale_experiment": result, "scope": "Offline studio replay; scales smoothed source input, not a calibrated live control."}
    (DIR / "post2-gain-interaction.json").write_text(json.dumps(payload, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
