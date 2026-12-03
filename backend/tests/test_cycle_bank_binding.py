"""PyO3 surface smoke test for the canonical observed-ridge CycleBank (#92).

This proves the SAME Rust CycleBank is reachable from the training/offline
surface (PyO3).  Python only orchestrates: it synthesizes a scalar evidence
stream, feeds explicit observations through the binding, and reads observed
modes / relations / predictions back.  No transform, ridge, frequency, phase,
confidence, relation, or prediction math is done here — all of it is Rust.

The production path is ``CycleBank.observe_tick(canonical_tick)`` (fed by
``AnalysisTimebase.ingest``); ``observe`` exists for synthetic diagnostics.
"""

from __future__ import annotations

import math
import json
from pathlib import Path
from typing import TypedDict, cast

import pytest

# Direct import (not pytest.importorskip): the module is required for these
# to be meaningful, and a direct import lets mypy resolve concrete attribute
# types rather than a generic ModuleType.
import runtime_core

TWO_PI = 2.0 * math.pi
DT = runtime_core.HOP_LENGTH / runtime_core.SAMPLE_RATE


def _feed_sinusoid(
    bank: "runtime_core.CycleBank",
    frequency_hz: float,
    seconds: float,
    amplitude: float = 0.8,
    phase0: float = 0.3,
) -> None:
    n = int(round(seconds / DT))
    for k in range(1, n + 1):
        t = k * DT
        value = amplitude * math.cos(TWO_PI * frequency_hz * t + phase0)
        bank.observe(k * runtime_core.HOP_LENGTH, DT, 1, [("mono", value)])


def test_cycle_bank_version_is_rust_owned_and_exposed():
    assert isinstance(runtime_core.CYCLE_BANK_VERSION, str)
    assert runtime_core.CYCLE_BANK_VERSION.startswith("cycle-bank/")
    bank = runtime_core.CycleBank()
    assert bank.version == runtime_core.CYCLE_BANK_VERSION


class _GoldenSnapshot(TypedDict):
    observation_count: int
    modes: list[dict[str, float]]
    relations: list[dict[str, float]]
    phase_after_200ms: list[float]
    seconds_to_phase_zero: list[float | None]


class _GoldenCase(TypedDict):
    name: str
    config: dict[str, float | int]
    dt_seconds: float
    hop_samples: int
    stream_epoch: int
    channels: list[str]
    inputs: list[list[float]]
    snapshots: list[_GoldenSnapshot]


class _CycleGoldens(TypedDict):
    cycle_bank_version: str
    cycle_bank_cases: list[_GoldenCase]
    cycle_tick_case: _TickCase


class _TickObservation(TypedDict):
    sample_index: int
    dt_seconds: float
    stream_epoch: int
    channels: list[dict[str, str | float]]


class _TickSnapshot(TypedDict):
    observation: _TickObservation
    envelopes: list[float]
    previous_envelopes: list[float]
    legacy_envelopes: list[float]
    modes: list[dict[str, float]]
    relations: list[dict[str, float]]


class _TickCase(TypedDict):
    sample_rate: int
    sample_count: int
    carrier_periods: list[int]
    modulation_periods: list[int]
    high_amplitudes: list[float]
    low_amplitudes: list[float]
    snapshots: list[_TickSnapshot]


def test_cycle_bank_replays_canonical_golden_vectors():
    """Cross the actual PyO3 boundary with recorded Rust inputs and outputs."""
    path = Path(__file__).resolve().parents[2] / "shared" / "golden_vectors.json"
    golden = cast(_CycleGoldens, json.loads(path.read_text(encoding="utf-8")))
    assert golden["cycle_bank_version"] == runtime_core.CYCLE_BANK_VERSION
    assert len(golden["cycle_bank_cases"]) >= 2
    for case in golden["cycle_bank_cases"]:
        bank = runtime_core.CycleBank(case["config"])
        snapshots = {s["observation_count"]: s for s in case["snapshots"]}
        for count, values in enumerate(case["inputs"], start=1):
            bank.observe(
                count * case["hop_samples"], case["dt_seconds"], case["stream_epoch"],
                list(zip(case["channels"], values, strict=True)),
            )
            expected = snapshots.get(count)
            if expected is None:
                continue
            modes = bank.modes()
            assert len(modes) == len(expected["modes"]), (case["name"], count)
            for mode, wire in zip(modes, expected["modes"], strict=True):
                assert mode.to_dict() == pytest.approx(wire, rel=1e-8, abs=1e-10)
            relations = bank.latest_relations()
            assert len(relations) == len(expected["relations"])
            for relation, wire in zip(relations, expected["relations"], strict=True):
                assert relation == pytest.approx(wire, rel=1e-8, abs=1e-10)
            assert [m.phase_at(0.2) for m in modes] == pytest.approx(
                expected["phase_after_200ms"], rel=1e-8, abs=1e-10,
            )
            assert [m.time_to_next(0.0) for m in modes] == pytest.approx(
                expected["seconds_to_phase_zero"], rel=1e-8, abs=1e-10,
            )


def test_cycle_bank_observes_off_grid_ridge():
    """A 2.1667 Hz sinusoid is recovered near 2.1667 Hz, not snapped to a
    numerical scale center (the architecture's central acceptance property)."""
    bank = runtime_core.CycleBank(
        {
            "f_min_hz": 0.5,
            "f_max_hz": 4.0,
            "birth_persistence": 2,
        }
    )
    target = 2.1667
    _feed_sinusoid(bank, target, seconds=14.0)

    modes = bank.modes()
    assert modes, "no observed modes reported"
    closest = min(modes, key=lambda m: abs(m.frequency_hz - target))
    assert abs(closest.frequency_hz - target) < 0.05, (
        f"recovered {closest.frequency_hz} Hz, expected near {target} Hz"
    )
    # Causal free-running prediction is a method on the emitted mode.
    predicted = closest.phase_at(DT)
    assert -math.pi <= predicted <= math.pi
    # time_to_next is consistent with phase_at for a quarter-period lead.
    reference = closest.phase + math.pi / 2.0
    lead = closest.time_to_next(reference)
    assert lead is not None and lead > 0.0

    # The camelCase wire dict matches the browser's CycleMode interface.
    wire = closest.to_dict()
    for key in (
        "id",
        "frequencyHz",
        "phase",
        "strength",
        "confidence",
        "channelSupport",
        "age",
        "missingObservations",
    ):
        assert key in wire, f"mode wire dict missing {key}"


def test_cycle_bank_tick_seam_round_trip():
    """observe_tick consumes the canonical AnalysisTimebase tick shape and the
    newest-frame extraction happens in Rust, not in Python."""
    tb = runtime_core.AnalysisTimebase()
    bank = runtime_core.CycleBank({"f_min_hz": 0.5, "f_max_hz": 4.0})

    # Feed a real 2 Hz tone through the canonical timebase so ticks are the
    # genuine production shape.
    sr = runtime_core.SAMPLE_RATE
    seconds = 12.0
    total = int(sr * seconds)
    pcm = [
        (0.3 + 0.2 * math.cos(TWO_PI * 2.0 * i / sr)) * math.sin(TWO_PI * 220.0 * i / sr)
        for i in range(total)
    ]
    # Chunked ingestion (arbitrary block size) to exercise the seam.
    block = 8192
    modes = []
    for start in range(0, total, block):
        chunk = pcm[start : start + block]
        ticks = tb.ingest(chunk, sr, start)
        for tick in ticks:
            modes = bank.observe_tick(tick)

    assert any(abs(m.frequency_hz - 2.0) < 0.1 for m in modes), "missing known AM clock"
    wire = [m.to_dict() for m in modes]
    assert all(
        set(w)
        >= {
            "id",
            "frequencyHz",
            "phase",
            "strength",
            "confidence",
            "channelSupport",
            "age",
            "missingObservations",
        }
        for w in wire
    ), "mode wire dict missing canonical keys"


def test_cycle_bank_epoch_reset_clears_modes():
    bank = runtime_core.CycleBank(
        {"f_min_hz": 0.5, "f_max_hz": 4.0, "birth_persistence": 2}
    )
    _feed_sinusoid(bank, 2.0, seconds=10.0)
    assert bank.num_modes() > 0

    # A stream-epoch change resets temporal analysis deterministically.
    bank.observe(runtime_core.HOP_LENGTH, DT, 2, [("mono", 0.0)])
    assert bank.num_modes() == 0

def test_cycle_bank_native_pcm_tick_goldens():
    """Exercise the actual PCM -> tick -> observation -> bank binding path."""
    path = Path(__file__).resolve().parents[2] / "shared" / "golden_vectors.json"
    case = cast(_CycleGoldens, json.loads(path.read_text(encoding="utf-8")))["cycle_tick_case"]
    snapshots = {s["observation"]["sample_index"]: s for s in case["snapshots"]}
    assert len(snapshots) >= 5
    tb = runtime_core.AnalysisTimebase()
    bank = runtime_core.CycleBank()
    matched = set()
    for start in range(0, case["sample_count"], 997):
        pcm = []
        for i in range(start, min(start + 997, case["sample_count"])):
            sample = 0.0
            for j in range(2):
                amp = (case["high_amplitudes"][j]
                       if i % case["modulation_periods"][j] < case["modulation_periods"][j] // 2
                       else case["low_amplitudes"][j])
                sample += amp if i % case["carrier_periods"][j] < case["carrier_periods"][j] // 2 else -amp
            pcm.append(sample)
        for tick in tb.ingest(pcm, case["sample_rate"], start):
            modes = bank.observe_tick(tick)
            idx = tick["sampleIndex"]
            expected = snapshots.get(idx)
            if expected is None:
                continue
            matched.add(idx)
            assert tick["cycleEnvelopes"] == pytest.approx(expected["envelopes"], rel=1e-8, abs=1e-10)
            assert tick["previousCycleEnvelopes"] == pytest.approx(expected["previous_envelopes"], rel=1e-8, abs=1e-10)
            assert tick["bandEnvelopes"] == pytest.approx(expected["legacy_envelopes"], rel=1e-8, abs=1e-10)
            actual = runtime_core.cycle_observation_channels_from_tick(tick)
            assert [name for name, _ in actual] == [c["name"] for c in expected["observation"]["channels"]]
            assert [v for _, v in actual] == pytest.approx([c["value"] for c in expected["observation"]["channels"]], rel=1e-8, abs=1e-10)
            assert len(modes) == len(expected["modes"])
            for mode, wire in zip(modes, expected["modes"], strict=True):
                assert mode.to_dict() == pytest.approx(wire, rel=1e-8, abs=1e-10)
            relations = bank.latest_relations()
            assert len(relations) == len(expected["relations"])
            for relation, wire in zip(relations, expected["relations"], strict=True):
                assert relation == pytest.approx(wire, rel=1e-8, abs=1e-10)
    assert matched == set(snapshots)


def test_cycle_tick_rejects_missing_envelopes():
    tb = runtime_core.AnalysisTimebase()
    ticks = tb.ingest([0.0] * (runtime_core.HOP_LENGTH * 20), runtime_core.SAMPLE_RATE, 0)
    assert ticks
    for field in ("cycleEnvelopes", "previousCycleEnvelopes"):
        old_tick = dict(ticks[-1])
        old_tick.pop(field)
        with pytest.raises((ValueError, KeyError)):
            runtime_core.CycleBank().observe_tick(old_tick)
