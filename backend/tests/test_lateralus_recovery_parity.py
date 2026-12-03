"""Pin historical recovery oracles to their stated, executable scope.

The four archival recovery commands need original studio files that are not
in a clean checkout. Their extracted geometry kernels are compared with the
Rust bindings here; this does not claim complete archival regeneration.
The two inverse-branch fixture producers do have all their inputs checked in,
so those commands are executed and their numerical output is compared with
the fixtures also replayed by Rust's inverse-branch integration tests.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import runtime_core

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.lateralus.recover_chorus2_solo_camera import fixed_point_minus
from scripts.lateralus.recover_pitstop_components import scale_heading
from scripts.lateralus.recover_pitstop_full_components import scale_heading as full_scale_heading
from scripts.lateralus.recover_solo1_gains import tracking_delta


DATA = ROOT / "docs" / "research" / "lateralus"
SCRIPTS = ROOT / "scripts" / "lateralus"


def test_archival_fixed_point_kernels_match_rust() -> None:
    # Both half-planes, interior/exterior points, a deep outro, and both
    # sides near the square-root cut. The branch point itself is excluded.
    seeds = np.asarray(
        [-.745+.113j, -.745-.113j, -.7269+.1889j, -10+0j, 0j,
         .1+.2j, .1-.2j, .25+1e-12j, .25-1e-12j,
         .3+1e-10j, .3-1e-10j], dtype=np.complex128,
    )
    expected = np.asarray([runtime_core.principal_fixed_point(complex(c)) for c in seeds])
    np.testing.assert_allclose(fixed_point_minus(seeds), expected, rtol=2e-14, atol=2e-14)

    changed = seeds + (2e-7+1e-7j)
    weights = np.linspace(0., 1., len(seeds))
    changed_points = np.asarray([runtime_core.principal_fixed_point(complex(c)) for c in changed])
    np.testing.assert_allclose(
        tracking_delta(seeds, changed, weights),
        (changed_points-expected)*weights, rtol=2e-12, atol=2e-14,
    )
    np.testing.assert_array_equal(tracking_delta(seeds, seeds, weights), np.zeros(len(seeds)))


def test_archival_pitstop_headings_match_rust() -> None:
    # The historical kernels operate on the regular repelling chart, where
    # Rust provides an effect heading. They do not mirror its rejection policy.
    seeds = np.asarray(
        [-.745+.113j, -.745-.113j, -.7269+.1889j, -1.5+0j,
         -10+0j, .3+1e-10j, .3-1e-10j, 1+2j, 1-2j], dtype=np.complex128,
    )
    expected = []
    for c in seeds:
        heading = runtime_core.fixed_point_effect_headings(complex(c))
        assert heading is not None, f"parity point must be on the supported chart: {c}"
        expected.append(complex(heading[0], heading[1]))
    np.testing.assert_allclose(scale_heading(seeds), expected, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(full_scale_heading(seeds), expected, rtol=2e-14, atol=2e-14)


def test_geometry_bindings_keep_rust_domain_rejections() -> None:
    for c in (complex(.25, 0.), complex(float("nan"), 0.), complex(float("inf"), 0.)):
        with pytest.raises(ValueError):
            runtime_core.principal_fixed_point(c)
    for c in (0j, complex(.25, 0.), complex(.3, 0.), complex(.3, -0.), complex(float("nan"), 0.)):
        assert runtime_core.fixed_point_effect_headings(c) is None


def run_recovery(script: str, *args: Path) -> None:
    subprocess.run(
        [sys.executable, str(SCRIPTS / script), *map(str, args)],
        cwd=ROOT, check=True, capture_output=True, text=True, timeout=120,
    )


def test_spiral_branch_capture_regenerates_rust_parity_fixture(tmp_path: Path) -> None:
    source = DATA / "live-spiral-inputs.json"
    output = tmp_path / "spiral-branch-landmark.json"
    run_recovery("capture_spiral_branch_path.py", source, output)
    actual = json.loads(output.read_text())
    recorded = json.loads((DATA / "spiral-branch-landmark.json").read_text())
    assert actual["inputs_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    for field in ("version", "reference_sha256", "fps", "first_frame", "anchor", "signs"):
        assert actual[field] == recorded[field]
    np.testing.assert_allclose(actual["seeds"], recorded["seeds"], rtol=0., atol=2e-14)
    np.testing.assert_allclose(actual["landmark"], recorded["landmark"], rtol=0., atol=1e-10)
    assert abs(actual["minimum_radicand"]-recorded["minimum_radicand"]) < 1e-12


def test_seeded_spiral_capture_regenerates_rust_parity_fixtures(tmp_path: Path) -> None:
    source = DATA / "spiral-branch-landmark.json"
    output = tmp_path / "assessment.json"
    case = tmp_path / "case.json"
    run_recovery("assess_seeded_causal_spiral.py", source, output, case)
    actual = json.loads(output.read_text())
    recorded = json.loads((DATA / "seeded-causal-spiral-assessment.json").read_text())
    assert actual["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert actual["reference_sha256"] == recorded["reference_sha256"]
    assert actual["branch_depth"] == recorded["branch_depth"]
    assert actual["first_seed"] == recorded["first_seed"]
    np.testing.assert_allclose(actual["cached_initial_levels"], recorded["cached_initial_levels"], rtol=0., atol=1e-10)
    changed = json.loads(case.read_text())
    recorded_case = json.loads((DATA / "seeded-causal-spiral-case.json").read_text())
    assert changed["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    for field in ("version", "reference_sha256", "fps", "amplitude"):
        assert changed[field] == recorded_case[field]
    np.testing.assert_allclose(changed["seeds"], recorded_case["seeds"], rtol=0., atol=2e-14)
    np.testing.assert_allclose(changed["offline_landmark"], recorded_case["offline_landmark"], rtol=0., atol=1e-10)
