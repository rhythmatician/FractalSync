"""Read-only inventory of verified routing candidates and explicit exceptions.

Only curated entries are classified. Everything else stays unclassified; this
tool never changes a project or infers a source operation from a filename.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Entry:
    identifier: str
    source: str
    evaluator: str
    source_sha256: str
    classification: str
    coverage_key: str | None
    arrays: tuple[str, ...]
    reason: str
    component_file: str | None = None


ENTRIES = (
    Entry("chorus2_high_brightness", "chorus2-brightness-high-drive.json", "choreography_chorus2_brightness.rs", "d9d98a905950496f1aee6fa7f5552c1350afcfb54cc7fafff3abc44b6b9d42ad", "additive_provider_candidate", None, ("drive",), "Recorded weighted high-band response; provider must preserve sampled base and held-low contribution."),
    Entry("finale_brightness", "finale-brightness-drives.json", "choreography_finale_brightness.rs", "5a66aac9bea2abe04a0cf2dd294be4433f1931703c76d04dd79c308000f596d3", "additive_provider_candidate", None, ("low_drive", "kick_drive"), "Two additive recorded responses; complete baseline and source-specific output guards still require provider proof."),
    Entry("held_brightness_low", "held-brightness-low-drive.json", "choreography_held_brightness.rs", "cff7dfed0a3e45b3a2a7e239d5e10bc4acbbdc8a064acf2e93bd0b9e06d226e7", "additive_provider_candidate", None, ("drive",), "Recorded low-band response includes entrance and final attenuation; causal live processing is not implied.", "choreography-held-chords-brightness-components.json"),
    Entry("post2_brightness_raw_low", "post2-brightness-raw-low-drive.json", "choreography_post2_brightness_raw.rs", "7345d40257a3ac77af3f403172ce10832749bd88839c33f63db60ee90fd5a957", "additive_provider_candidate", None, ("drive",), "Recorded raw-low response; separately captured chaos-low and chaos-high remain pinned read-only.", "choreography-postchorus2-brightness-components.json"),
    Entry("verse1_articulation", "verse1-articulation-inputs.json", "choreography_verse1_articulation.rs", "eac055005d4cbcca68d1fe88524e44ad30cf4feae81807f6ad8631cd35436032", "coupled_replay_required", "spans", ("linear", "quadratic", "cyan_cross", "magenta_cross", "wander_cross"), "Quadratic and cross-coupled seed operation; independent additive routes are not equivalent."),
    Entry("pre2_camera", "pre2-post2-camera.json", "choreography_pre2_guitar_zoom.rs", "d732abf9fa8c3b4305a5c82a20b7f147b1c7e24c7fdd43cff40a2e9422e2a503", "typed_zoom_provider", "prechorus2", ("guitar_follow", "guitar_gain", "kick_attack", "kick_gain"), "Source-bound multiplicative zoom; its shared kick route continues into Chorus2."),
)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def audit_entry(entry: Entry, root: Path, score_sha256: str) -> dict[str, Any]:
    path = root / "docs" / "research" / "lateralus" / entry.source
    result: dict[str, Any] = {"id": entry.identifier, "source": entry.source, "evaluator": entry.evaluator, "classification": entry.classification, "reason": entry.reason, "parity_gate": "not_run", "errors": []}
    errors: list[str] = result["errors"]
    try:
        raw = path.read_bytes()
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("source must be an object")
        result["source_sha256"] = digest(raw)
        result["expected_source_sha256"] = entry.source_sha256
        if result["source_sha256"] != entry.source_sha256:
            errors.append("source hash mismatch")
        result["reference_sha256"] = obj.get("reference_sha256")
        if obj.get("reference_sha256") != score_sha256:
            errors.append("score hash mismatch")
        result["bands_sha256_metadata"] = obj.get("bands_sha256", obj.get("source_bands_sha256"))
        result["fps"] = obj.get("fps")
        if result["fps"] != 60:
            errors.append("unsupported clock")
        selected = obj if entry.coverage_key is None else obj.get(entry.coverage_key)
        spans = selected if isinstance(selected, list) else [selected]
        coverage: list[dict[str, int]] = []
        for span in spans:
            if not isinstance(span, dict):
                errors.append("missing coverage")
                continue
            first = span.get("first_frame")
            end = span.get("end_frame_exclusive")
            if end is None and isinstance(span.get("end_frame_inclusive"), int):
                end = span["end_frame_inclusive"] + 1
            if not isinstance(first, int) or not isinstance(end, int) or first < 0 or end <= first:
                errors.append("invalid coverage")
                continue
            coverage.append({"first_frame": first, "end_frame_exclusive": end})
            for key in entry.arrays:
                values = span.get(key)
                if not isinstance(values, list) or len(values) != end - first:
                    errors.append(f"{key}: length mismatch")
        result["coverage"] = coverage
        result["source_verification_metadata"] = obj.get("verification")
        result["limitations"] = obj.get("limitations", obj.get("scope"))
        result["component_hashes_metadata"] = obj.get("component_sha256", obj.get("source_sha256"))
        component_hashes = obj.get("component_sha256")
        if isinstance(component_hashes, str) and entry.component_file is not None:
            try:
                verified = digest((path.parent / entry.component_file).read_bytes()) == component_hashes
            except OSError:
                verified = False
            result["component_hashes_verified"] = {entry.component_file: verified}
            if not verified:
                errors.append(f"component hash mismatch: {entry.component_file}")
        if isinstance(component_hashes, dict):
            checks: dict[str, bool] = {}
            for name, expected in component_hashes.items():
                if not isinstance(name, str) or Path(name).name != name or not isinstance(expected, str):
                    errors.append("invalid component hash entry")
                    continue
                component_path = path.parent / name
                try:
                    checks[name] = digest(component_path.read_bytes()) == expected
                except OSError:
                    checks[name] = False
                if not checks[name]:
                    errors.append(f"component hash mismatch: {name}")
            result["component_hashes_verified"] = checks
        if not (root / "runtime-core" / "src" / entry.evaluator).is_file():
            errors.append("evaluator missing")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append(str(exc))
    result["eligible_for_review"] = not errors
    return result


def audit(root: Path) -> dict[str, Any]:
    score = root / "docs" / "research" / "lateralus" / "choreography-snapshot.json"
    score_hash = digest(score.read_bytes())
    results = [audit_entry(entry, root, score_hash) for entry in ENTRIES]
    covered = {entry.evaluator for entry in ENTRIES}
    unclassified = sorted(p.name for p in (root / "runtime-core" / "src").glob("choreography_*.rs") if p.name not in covered)
    return {"version": 1, "reference_score_sha256": score_hash, "scope": "curated read-only inventory; unclassified files are not migration recommendations", "bands_authentication": "hashes are source metadata; actual audio/bands bytes are not checked", "entries": results, "unclassified_evaluators": unclassified}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--verify", action="store_true", help="Run known Rust source/adapter parity tests")
    args = parser.parse_args()
    result = audit(args.root)
    if args.verify:
        tests = {
            "chorus2_high_brightness": ("choreography_chorus2_brightness_routing", "typed_adapter"),
            "finale_brightness": ("choreography_finale_brightness_routing", "typed_adapter"),
            "held_brightness_low": ("choreography_routing_batch", "typed_adapter"),
            "post2_brightness_raw_low": ("choreography_routing_batch", "typed_adapter"),
            "verse1_articulation": ("choreography_verse1_articulation", "legacy_only"),
            "pre2_camera": ("choreography_pre2_routing_fixture", "typed_adapter"),
        }
        for entry in result["entries"]:
            test, kind = tests[entry["id"]]
            if not entry["eligible_for_review"]:
                entry["parity_gate"] = "not_run_invalid_evidence"
                continue
            completed = subprocess.run(["cargo", "test", "--manifest-path", str(args.root / "runtime-core" / "Cargo.toml"), "--lib", test], cwd=args.root, capture_output=True, text=True, check=False)
            count = re.search(r"test result: ok\. (\d+) passed", completed.stdout)
            entry["parity_gate"] = {"kind": kind, "test_filter": test, "passed": completed.returncode == 0 and count is not None and int(count.group(1)) > 0, "tests_passed": int(count.group(1)) if count else 0}
        completed = subprocess.run(["cargo", "test", "--manifest-path", str(args.root / "runtime-core" / "Cargo.toml"), "--lib", "choreography_routing_batch"], cwd=args.root, capture_output=True, text=True, check=False)
        count = re.search(r"test result: ok\. (\d+) passed", completed.stdout)
        result["batch_gate"] = {"test_filter": "choreography_routing_batch", "passed": completed.returncode == 0 and count is not None and int(count.group(1)) > 0, "tests_passed": int(count.group(1)) if count else 0}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
