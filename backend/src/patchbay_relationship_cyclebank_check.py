"""Measure causal CycleBank transfer for the synthetic 3:4 listening passage."""
import argparse
import json
from pathlib import Path

import numpy as np
import runtime_core


def source_phases(time: np.ndarray, tempos: tuple[float, float] = (1.5, 2.0)) -> np.ndarray:
    progress = np.clip((time - 33.0) / 2.0, 0, 1)
    drift = (np.pi / 3) * np.sin(np.pi * progress) ** 2
    return np.stack((2 * np.pi * tempos[0] * time, 2 * np.pi * tempos[1] * time + drift), axis=-1)


def audio(
    rate: int, duration: int, carriers: tuple[float, float], levels: tuple[float, float],
    tempos: tuple[float, float] = (1.5, 2.0),
) -> np.ndarray:
    time = np.arange(rate * duration) / rate
    phases = source_phases(time, tempos)
    signal = np.zeros_like(time)
    for i, (carrier, tempo, level) in enumerate(zip(carriers, tempos, levels, strict=True)):
        elapsed = np.remainder(phases[:, i], 2 * np.pi) / (2 * np.pi * tempo)
        pulse = np.minimum(elapsed / 0.006, 1) * np.exp(-elapsed / (0.080 if i == 0 else 0.046))
        signal += level * pulse * (np.sin(2 * np.pi * carrier * time) + 0.15 * np.sin(4 * np.pi * carrier * time))
    return signal.astype(np.float32)


from typing import TypedDict


class CapturedRoles(TypedDict):
    time: float
    phases: list[float | None]
    frequencies: list[float | None]


def run(output: Path, evidence: str, carriers: tuple[float, float], levels: tuple[float, float]) -> dict[str, object]:
    bank = runtime_core.CycleBank({"f_min_hz": 0.5, "f_max_hz": 5.0})
    rate = runtime_core.SAMPLE_RATE
    hop = runtime_core.HOP_LENGTH
    dt = hop / rate
    bindings = None
    selected_bands: list[int] = []
    capture: list[CapturedRoles] = []
    candidate_history = []

    def record(time: float, modes: list[runtime_core.CycleMode]) -> None:
        nonlocal bindings
        if time < 28:
            return
        eligible = [mode for mode in modes if mode.confidence >= 0.8 and mode.missing_observations == 0]
        if bindings is None and time < 33:
            nearest = [min(eligible, key=lambda mode: abs(mode.frequency_hz - hz), default=None) for hz in (1.5, 2.0)]
            first, second = nearest
            if (first is not None and second is not None and first.id != second.id
                    and abs(first.frequency_hz - 1.5) <= 0.08 and abs(second.frequency_hz - 2.0) <= 0.08):
                bindings = (first.id, second.id)
        candidate_history.append({"time": time, "modes": [
            [mode.id, mode.frequency_hz, mode.confidence] for mode in eligible
        ]})
        if bindings is not None:
            by_id = {mode.id: mode for mode in eligible}
            pair = [by_id.get(identity) for identity in bindings]
        else:
            pair = [None, None]
        capture.append({"time": time, "phases": [mode.phase if mode else None for mode in pair],
                        "frequencies": [mode.frequency_hz if mode else None for mode in pair]})

    if evidence == "band-probe":
        waveform = audio(rate, 42, carriers, levels)
        # Diagnostic only. These carriers come from the synthetic generator.
        # A hop uses its own samples and is timestamped at its right edge.
        offsets = np.arange(hop) / rate
        taper = np.hanning(hop)
        filters = np.exp(-2j * np.pi * np.array(carriers)[:, None] * offsets) * taper
        for end in range(hop, len(waveform) + 1, hop):
            energies = np.abs(filters @ waveform[end - hop:end]) / taper.sum()
            modes = bank.observe(end, dt, 0, [
                ("low_carrier", float(energies[0])),
                ("high_carrier", float(energies[1])),
            ])
            record(end / rate, modes)
    elif evidence in ("fixed-bands", "ranked-bands", "diverse-bands", "band-attacks"):
        waveform = audio(rate, 42, carriers, levels)
        taper = np.hanning(4 * hop)
        bins = np.fft.rfftfreq(4 * hop, 1 / rate)
        edges = [60, 180, 360, 720, 1440, 2880, 5760]
        bands = [(bins >= low) & (bins < high) for low, high in zip(edges, edges[1:])]
        band_ids = np.arange(len(bands))
        prefix_power = np.zeros(len(bands))
        prefix_envelopes = []
        attack_clocks = [runtime_core.PatchbayAttackClock(hz) for hz in (1.5, 2.0)] if evidence == "band-attacks" else []
        for end in range(4 * hop, len(waveform) + 1, hop):
            power = np.abs(np.fft.rfft(taper * waveform[end - 4 * hop:end])) ** 2
            energy = np.array([power[band].sum() for band in bands])
            if evidence != "fixed-bands" and end <= 4 * rate:
                prefix_power += energy
                prefix_envelopes.append(np.sqrt(energy))
                band_ids = np.argsort(-prefix_power)[:2]
                continue
            if not selected_bands and evidence in ("diverse-bands", "band-attacks"):
                first = band_ids[0]
                history = np.asarray(prefix_envelopes)
                centered = history - history.mean(axis=0)
                norms = np.linalg.norm(centered, axis=0)
                correlation = centered.T @ centered[:, first] / np.maximum(norms * norms[first], 1e-20)
                novelty = prefix_power * np.maximum(0.0, 1.0 - correlation ** 2)
                novelty[first] = -1
                band_ids = np.array([first, int(novelty.argmax())])
            if not selected_bands:
                selected_bands = [edges[index] for index in band_ids]
            channels = [(f"band_{edges[index]}", float(np.sqrt(energy[index]) / taper.sum()))
                        for index in band_ids]
            if evidence == "band-attacks":
                time = end / rate
                samples = [clock.observe(time, float(np.sqrt(energy[index])))
                           for clock, index in zip(attack_clocks, np.sort(band_ids), strict=True)]
                if time >= 28:
                    capture.append({"time": time,
                                    "phases": [sample[0] if sample else None for sample in samples],
                                    "frequencies": [sample[1] if sample else None for sample in samples]})
            else:
                record(end / rate, bank.observe(end, dt, 0, channels))
    elif evidence in ("pcm", "canonical-band-attacks"):
        waveform = audio(rate, 42, carriers, levels)
        timebase = runtime_core.AnalysisTimebase()
        if evidence == "canonical-band-attacks":
            selected_bands = [60, 360]
            clocks = [runtime_core.PatchbayAttackClock(hz) for hz in (1.5, 2.0)]
        for start in range(0, len(waveform), rate):
            for tick in timebase.ingest(waveform[start:start + rate], rate, start):
                time = tick["timeSeconds"]
                if evidence == "pcm":
                    record(time, bank.observe_tick(tick))
                    continue
                bands = tick["bandEnvelopes"]
                samples = [clock.observe(time, bands[index])
                           for clock, index in zip(clocks, (0, 2), strict=True)]
                if time >= 28:
                    capture.append({"time": time,
                                    "phases": [sample[0] if sample else None for sample in samples],
                                    "frequencies": [sample[1] if sample else None for sample in samples]})
    else:
        times = np.arange(round(42 / dt)) * dt
        rng = np.random.default_rng(78)
        synthetic_channels = 0.75 * np.cos(source_phases(times)) + rng.normal(0, 0.01, (len(times), 2))
        for i, (time, channel) in enumerate(zip(times, synthetic_channels, strict=True)):
            modes = bank.observe(i * hop, dt, 0, [("layer_a", float(channel[0])), ("layer_b", float(channel[1]))])
            record(float(time), modes)

    # Calibrate one fixed phase reference on the locked passage. Reusing it
    # through the drift and return exposes errors hidden by per-window coherence.
    weights = np.array([4, -3])
    # Fixed before scoring. Earlier diagnostics motivate the forecast horizon.
    forecast_horizon = 0.55
    locked = [
        row for row in capture
        if 30 <= row["time"] < 33 and all(phase is not None for phase in row["phases"])
    ]
    reference = None
    forecast_reference = None
    if locked:
        observed = np.asarray([row["phases"] for row in locked]) @ weights
        expected = source_phases(np.asarray([row["time"] for row in locked])) @ weights
        reference = float(np.angle(np.exp(1j * (observed - expected)).mean()))
        observed_rate = 2 * np.pi * (np.asarray([row["frequencies"] for row in locked]) @ weights)
        forecast_reference = float(np.angle(np.exp(
            1j * (observed + forecast_horizon * observed_rate - expected)
        ).mean()))

    intervals = {}
    for name, start, end in (("locked", 30, 33), ("drift", 33, 35), ("restored", 35, 38)):
        rows = [row for row in capture if start <= row["time"] < end]
        valid = [row for row in rows if all(phase is not None for phase in row["phases"])]
        guarded = [row for row in valid if all(f is not None and abs(f - target) <= 0.08 for f, target
                   in zip(row["frequencies"], (1.5, 2.0), strict=True))]
        coherence = None
        rmse = None
        stationary_rmse = None
        forecast_rmse = None
        lag_diagnostic = None
        if valid:
            measured = np.asarray([row["phases"] for row in valid]) @ weights
            times = np.asarray([row["time"] for row in valid])
            perfect = source_phases(times) @ weights
            coherence = float(np.abs(np.exp(1j * (measured - perfect)).mean()))
            if reference is not None and forecast_reference is not None:
                error = np.angle(np.exp(1j * (measured - perfect - reference)))
                stationary_error = np.angle(np.exp(-1j * perfect))
                rmse = float(np.sqrt(np.mean(error ** 2)))
                stationary_rmse = float(np.sqrt(np.mean(stationary_error ** 2)))
                frequencies = np.asarray([row["frequencies"] for row in valid])
                relationship_rate = 2 * np.pi * (frequencies @ weights)
                forecast_error = np.angle(np.exp(
                    1j * (measured + forecast_horizon * relationship_rate - perfect - forecast_reference)
                ))
                forecast_rmse = float(np.sqrt(np.mean(forecast_error ** 2)))
                if name == "drift":
                    # Offline fit to the teacher only. The deployed Player has
                    # no ground-truth phase and cannot apply this fit.
                    delays = np.arange(49) * dt
                    delayed_relationship = source_phases(times[:, None] - delays) @ weights
                    lag_errors = np.angle(np.exp(
                        1j * (measured[:, None] - delayed_relationship - reference)
                    ))
                    lag_rmse = np.sqrt(np.mean(lag_errors ** 2, axis=0))
                    best = int(lag_rmse.argmin())
                    lag_diagnostic = {"delay_seconds": float(delays[best]),
                                      "rmse_rad": float(lag_rmse[best]),
                                      "at_search_limit": best == len(delays) - 1}
        intervals[name] = {"ticks": len(rows), "trusted_pair": len(valid), "frequency_guarded_pair": len(guarded),
                           "relationship_phase_coherence": coherence,
                           "relationship_phase_rmse_rad": rmse,
                           "stationary_reference_rmse_rad": stationary_rmse,
                           "phase_forecast_rmse_rad": forecast_rmse,
                           "offline_lag_fit": lag_diagnostic}

    result: dict[str, object] = {"evidence": evidence, "bindings": bindings, "intervals": intervals,
              "selected_band_lower_edges_hz": selected_bands,
              "phase_forecast_horizon_seconds": forecast_horizon}
    output.write_text(json.dumps({**result, "capture": capture, "candidate_history": candidate_history}, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pcm", dest="evidence", action="store_const", const="pcm")
    modes.add_argument("--band-probe", dest="evidence", action="store_const", const="band-probe")
    modes.add_argument("--fixed-bands", dest="evidence", action="store_const", const="fixed-bands")
    modes.add_argument("--ranked-bands", dest="evidence", action="store_const", const="ranked-bands")
    modes.add_argument("--diverse-bands", dest="evidence", action="store_const", const="diverse-bands")
    modes.add_argument("--band-attacks", dest="evidence", action="store_const", const="band-attacks")
    modes.add_argument("--canonical-band-attacks", dest="evidence", action="store_const", const="canonical-band-attacks")
    parser.set_defaults(evidence="separated modulation")
    parser.add_argument("--carriers", type=float, nargs=2, default=(117, 573))
    parser.add_argument("--levels", type=float, nargs=2, default=(0.47, 0.26))
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.evidence, tuple(args.carriers), tuple(args.levels)), indent=2))
