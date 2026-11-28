"""Offline bridge check from causal CycleBank modes to a trained patch replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import runtime_core


def run(model_path: Path, output: Path, *, mixed: bool = False, seed: int = 789) -> None:
    frequencies = (1.4, 2.3)
    dt = runtime_core.HOP_LENGTH / runtime_core.SAMPLE_RATE
    bank = runtime_core.CycleBank({"f_min_hz": 0.5, "f_max_hz": 5.0, "scales_per_octave": 12})
    rng = np.random.default_rng(seed)
    ids: tuple[int, int] | None = None
    observations: list[tuple[float, list[float]] | None] = []
    dropout_availability: list[tuple[bool, bool]] = []
    for tick in range(3400):
        time = tick * dt
        phase = np.asarray(frequencies) * (2 * np.pi * time)
        values = 0.75 * np.cos(phase) + rng.normal(0, 0.02, 2)
        if tick >= 2300:
            values[1] -= 0.75 * np.cos(phase[1])
        channels = (
            [("tutorial_mix", float(values.mean()))]
            if mixed else [("tutorial_scale", float(values[0])), ("tutorial_turn", float(values[1]))]
        )
        modes = bank.observe(tick * runtime_core.HOP_LENGTH, dt, 0, channels)
        if tick < 1400:
            continue
        if ids is None:
            candidates = [mode for mode in modes if mode.confidence > 0.8]
            pair = [
                min(candidates, key=lambda m: abs(m.frequency_hz - hz), default=None)
                for hz in frequencies
            ]
            first, second = pair
            if first is None or second is None or first.id == second.id:
                continue
            if max(abs(first.frequency_hz - frequencies[0]), abs(second.frequency_hz - frequencies[1])) > 0.08:
                continue
            ids = (first.id, second.id)
        by_id = {mode.id: mode for mode in modes if mode.confidence > 0.8}
        present = [
            identity in by_id and abs(by_id[identity].frequency_hz - hz) <= 0.08
            for identity, hz in zip(ids, frequencies)
        ]
        if tick >= 2300:
            dropout_availability.append((present[0], present[1]))
            continue
        if not all(present):
            observations.append(None)
            continue
        observations.append((time, [by_id[identity].phase for identity in ids]))
    if ids is None or not observations:
        raise RuntimeError("CycleBank did not recover both specified roles")
    coverage = sum(row is not None for row in observations) / len(observations)
    if coverage < 0.95:
        raise RuntimeError(f"Frozen binding coverage fell to {coverage:.1%}")
    dropout_counts = [
        sum(row[index] for row in dropout_availability[-96:]) for index in range(2)
    ]

    # Use the last contiguous block, checking on every causal tick that the
    # binding still refers to the same ID. Never silently select another mode.
    block = observations[-96:]
    if len(block) != 96 or any(row is None for row in block):
        raise RuntimeError("Frozen role unavailable in held-out replay block")
    valid = [row for row in block if row is not None]
    sample_times = np.asarray([row[0] for row in valid])
    estimated = np.asarray([row[1] for row in valid])
    # The known frequencies are evaluation labels here, not execution inputs.
    phase_error = estimated - 2 * np.pi * sample_times[:, None] * frequencies
    coherence = np.abs(np.exp(1j * phase_error).mean(axis=0))
    if min(coherence) < 0.95:
        raise RuntimeError(f"Recovered phases drifted on held-out ticks: {coherence}")
    signals = 0.75 * np.cos(estimated)
    window = signals[:32].T.reshape(1, 64).astype(np.float32)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    gains = session.run(["gains"], {"source_windows": window})[0][0].tolist()
    if min(gains) < 0.9:
        raise RuntimeError(f"Trained policy failed to enable both observed sources: {gains}")
    position = [-0.7569, 0.1439]
    replay = []
    for source in signals[32:]:
        phases = (0.00075 * source).tolist()
        step = json.loads(runtime_core.patchbay_tutorial_step_json(
            position[0], position[1], phases, gains, 0.15, dt,
        ))
        if step is None or step["measured"] is None or step["command"]["limited"]:
            raise RuntimeError("CycleBank replay left the available kinematic reference")
        np.testing.assert_allclose(step["measured"], step["command"]["requested"], atol=1e-7)
        replay.append(step)
        position = step["end"]
    report = {
        "source": "Synthetic mixed modulation" if mixed else "Synthetic separated modulation channels",
        "seed": seed,
        "execution": "Rust moving kinematic reference",
        "ids": ids,
        "frozen_binding_coverage": coverage,
        "held_out_phase_coherence": coherence.tolist(),
        "onnx_gains": gains,
        "dropout_final_96_ticks": {
            "scale_available": dropout_counts[0],
            "turn_available": dropout_counts[1],
            "passed": dropout_counts == [96, 0],
        },
        "replay": replay,
    }
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "replay"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--seed", type=int, default=789)
    args = parser.parse_args()
    run(args.model, args.output, mixed=args.mixed, seed=args.seed)
