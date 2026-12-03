"""Independent SciPy oracle for the bounded five-node analytic-bank experiment.

Offline test data only. Coefficients are reused byte-for-byte from the preceding
analytic-band fixture; no production designer or runtime implementation lives
here. A modulation child begins only after upstream history is eligible.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray
import scipy
from scipy import signal

from generate_analytic_band_reference import Profile, Reference

HERE = Path(__file__).resolve().parent
RATE = 48_000
COUNT = 28 * RATE
Kernel = Literal["fir", "sos"]
RealArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


class Point(TypedDict):
    source_offset: int
    phase_origin_offset: int
    re: float
    im: float
    history_ready: bool


class Stage(TypedDict):
    count: int
    history_ready_count: int
    phase_valid_count: int
    first_ready_source_offset: int | None
    phase_origin_offset: int | None
    checkpoints: list[Point]


class Channel(TypedDict):
    acoustic: Stage
    modulation: Stage


class Policy(TypedDict):
    name: str
    acoustic_kernel: Kernel
    modulation_kernel: Kernel
    acoustic_dc_delay_seconds: float
    acoustic_group_delay_at_40_seconds: float
    modulation_dc_delay_seconds: float
    acoustic_response_at_40: list[float]
    channels: list[Channel]


class BankReference(TypedDict):
    schema: str
    generator_sha256: str
    coefficient_reference_sha256: str
    numpy: str
    scipy: str
    source_sample_rate: int
    sample_count: int
    common_pre_roll_seconds: float
    input_recipe: str
    stimulus_events: dict[str, float]
    policies: list[Policy]


def input_samples() -> RealArray:
    n = np.arange(COUNT)
    t = n / RATE
    u = t - 18.0
    cycles1 = np.where((t >= 18.0) & (t < 20.0), 720.0 + 38.0 * u + u * u, 40.0 * t)
    cycles2 = np.where(t < 18.0, 8.0 * t, 144.0 + 40.0 * u)
    depth1 = np.where(t < 22.0, 0.06, 0.09)
    values = (
        (0.2 + depth1 * np.cos(2 * np.pi * cycles1)) * np.cos(2 * np.pi * 1000.0 * t + 0.37)
        + (0.2 + 0.06 * np.cos(2 * np.pi * cycles2)) * np.cos(2 * np.pi * 4000.0 * t - 0.23)
        + (0.15 + 0.05 * np.cos(2 * np.pi * 80.0 * t)) * np.cos(2 * np.pi * 20_000.0 * t + 0.19)
        + 0.03 * np.cos(2 * np.pi * 1800.0 * t + 0.11)
        + 0.03 * np.cos(2 * np.pi * 4800.0 * t + 0.07)
        + 0.03 * np.cos(2 * np.pi * 12_000.0 * t - 0.17)
    )
    values[(t >= 24.0) & (t < 26.0)] = 0.0
    assert np.max(np.abs(values)) < 1.0
    return values


def sections(profile: Profile) -> RealArray:
    return np.asarray([row["b"] + row["a"] for row in profile["sos_sections"]])


def startup(profile: Profile, kernel: Kernel) -> int:
    return len(profile["fir_taps"]) if kernel == "fir" else profile["sos_warmup_samples"]


def lowpass_decimated(values: ComplexArray, profile: Profile, kernel: Kernel) -> ComplexArray:
    d, p = profile["decimation"], profile["decimation_phase"]
    count = len(range(p, len(values), d))
    if kernel == "sos":
        return signal.sosfilt(sections(profile), values)[p::d]
    # Independent polyphase FIR evaluation. Padding shifts the decimation phase
    # without inventing future input; truncate all post-input filter-tail output.
    pad = (d - p) % d
    padded = np.concatenate((np.zeros(pad, dtype=np.complex128), values))
    first = (p + pad) // d
    return signal.upfirdn(np.asarray(profile["fir_taps"]), padded, down=d)[first:first + count]


def response(profile: Profile, kernel: Kernel, hz: float) -> complex:
    if kernel == "fir":
        return complex(signal.freqz(profile["fir_taps"], worN=[hz], fs=profile["source_sample_rate"])[1][0])
    return complex(signal.sosfreqz(sections(profile), worN=[hz], fs=profile["source_sample_rate"])[1][0])


def delay(profile: Profile, kernel: Kernel, hz: float) -> float:
    if kernel == "fir":
        return (len(profile["fir_taps"]) - 1) / (2.0 * profile["source_sample_rate"])
    z = np.exp(-2j * np.pi * hz / profile["source_sample_rate"])
    total = 0.0
    for b0, b1, b2, a0, a1, a2 in sections(profile):
        total += float(np.real((b1*z + 2*b2*z*z)/(b0 + b1*z + b2*z*z) - (a1*z + 2*a2*z*z)/(a0 + a1*z + a2*z*z)))
    return total / profile["source_sample_rate"]


def stage(indices: NDArray[np.int64], values: ComplexArray, ready: NDArray[np.bool_], origin: int) -> Stage:
    selected = set(np.linspace(0, len(indices) - 1, 121, dtype=int).tolist())
    selected.update(range(min(4, len(indices))))
    ready_indices = np.flatnonzero(ready)
    if len(ready_indices):
        boundary = int(ready_indices[0])
        selected.update(i for i in (boundary - 1, boundary, boundary + 1) if 0 <= i < len(indices))
    for seconds in (16, 18, 20, 22, 24, 26, 28):
        for delta in (-0.01, 0.0, 0.01, 0.1, 0.5, 1.0):
            i = int(np.searchsorted(indices, round((seconds + delta) * RATE)))
            selected.update(j for j in (i - 1, i) if 0 <= j < len(indices))
    return {
        "count": len(indices), "history_ready_count": int(np.sum(ready)),
        "phase_valid_count": int(np.sum(ready & (np.abs(values) > 1.0e-12))),
        "first_ready_source_offset": int(indices[ready_indices[0]]) if len(ready_indices) else None,
        "phase_origin_offset": origin,
        "checkpoints": [{"source_offset": int(indices[i]), "phase_origin_offset": origin,
                         "re": float(values[i].real), "im": float(values[i].imag), "history_ready": bool(ready[i])}
                        for i in sorted(selected)],
    }


def empty_stage() -> Stage:
    return {"count": 0, "history_ready_count": 0, "phase_valid_count": 0,
            "first_ready_source_offset": None, "phase_origin_offset": None, "checkpoints": []}


def policy(name: str, acoustic_kernel: Kernel, modulation_kernel: Kernel, profiles: list[Profile], pcm: RealArray) -> Policy:
    narrow = next(p for p in profiles if p["name"] == "48000Hz-1000Hz-100Hz")
    broad = next(p for p in profiles if p["name"] == "48000Hz-20000Hz-1000Hz")
    modulation = next(p for p in profiles if p["name"] == "800Hz-40Hz-10Hz")
    n = np.arange(COUNT)
    channels: list[Channel] = []
    for fc, profile, child in ((1000.0, narrow, True), (4000.0, narrow, True), (20_000.0, broad, False)):
        mixed = 2 * pcm * np.exp(-2j * np.pi * fc * n / RATE)
        output = lowpass_decimated(mixed, profile, acoustic_kernel)
        indices = np.arange(profile["decimation_phase"], COUNT, profile["decimation"])
        ready = indices + 1 >= startup(profile, acoustic_kernel)
        acoustic_stage = stage(indices, output, ready, 0)
        modulation_stage = empty_stage()
        if child:
            first_parent = int(np.flatnonzero(ready)[0])
            # Unready parent history is discarded, not zero-filled and not
            # counted toward child readiness. Zero/weak ready power is retained.
            envelope = np.abs(output[first_parent:]) ** 2
            local = np.arange(len(envelope))
            child_mixed = 2 * envelope * np.exp(-2j * np.pi * modulation["center_hz"] * local / modulation["source_sample_rate"])
            child_output = lowpass_decimated(child_mixed, modulation, modulation_kernel)
            child_indices = np.arange(modulation["decimation_phase"], len(envelope), modulation["decimation"])
            root_indices = indices[first_parent] + child_indices * profile["decimation"]
            child_ready = child_indices + 1 >= startup(modulation, modulation_kernel)
            modulation_stage = stage(root_indices, child_output, child_ready, int(indices[first_parent]))
            assert int(root_indices[np.flatnonzero(child_ready)[0]]) < 16 * RATE
        channels.append({"acoustic": acoustic_stage, "modulation": modulation_stage})
    h40 = response(narrow, acoustic_kernel, 40.0)
    return {
        "name": name, "acoustic_kernel": acoustic_kernel, "modulation_kernel": modulation_kernel,
        "acoustic_dc_delay_seconds": delay(narrow, acoustic_kernel, 0.0),
        "acoustic_group_delay_at_40_seconds": delay(narrow, acoustic_kernel, 40.0),
        "modulation_dc_delay_seconds": delay(modulation, modulation_kernel, 0.0),
        "acoustic_response_at_40": [h40.real, h40.imag], "channels": channels,
    }


def main() -> None:
    source = HERE / "analytic-band-reference.json"
    coefficients: Reference = json.loads(source.read_text())
    pcm = input_samples()
    result: BankReference = {
        "schema": "analytic-bank-scipy-reference/1",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "coefficient_reference_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "source_sample_rate": RATE, "sample_count": COUNT, "common_pre_roll_seconds": 16.0,
        "input_recipe": "five-node-am-events/1; see input_samples in generator; binary64 real PCM",
        "stimulus_events": {"score_start": 16.0, "chirp_and_rate_change": 18.0, "chirp_end": 20.0,
                            "depth_step": 22.0, "silence": 24.0, "resume": 26.0, "end": 28.0},
        "policies": [policy(name, a, m, coefficients["profiles"], pcm) for name, a, m in
                     (("fir_fir", "fir", "fir"), ("sos_sos", "sos", "sos"), ("fir_sos", "fir", "sos"))],
    }
    destination = HERE / "analytic-bank-reference.json"
    destination.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"wrote {destination} ({destination.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
