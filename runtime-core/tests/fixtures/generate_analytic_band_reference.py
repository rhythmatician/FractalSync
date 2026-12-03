"""Independent, offline SciPy oracle for the opt-in Rust analytic band.

This file is test-data generation, never runtime/training code. The FIR and
elliptic specifications reproduce PR #363. Coefficients are fixture inputs, not
a production filter designer. Run with the pinned adjacent requirements file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
from typing import TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray
import scipy
from scipy import signal

RealArray: TypeAlias = NDArray[np.float64]
ComplexArray: TypeAlias = NDArray[np.complex128]
class Section(TypedDict):
    b: list[float]
    a: list[float]


class Checkpoint(TypedDict):
    offset: int
    fir: list[float]
    sos: list[float]


class Profile(TypedDict):
    name: str
    source_sample_rate: int
    center_hz: float
    nominal_half_width_hz: float
    decimation: int
    decimation_phase: int
    sample_count: int
    alias_probe_hz: float
    fir_taps: list[float]
    sos_sections: list[Section]
    sos_warmup_samples: int
    fir_exactly_symmetric: bool
    alias_probe_expected_rms: dict[str, float]
    checkpoints: list[Checkpoint]


class RecursiveCheckpoint(TypedDict):
    offset: int
    re: float
    im: float


class Recursive(TypedDict):
    source_sample_count: int
    acoustic_profile: str
    modulation_profile: str
    checkpoints: dict[str, list[RecursiveCheckpoint]]


class Reference(TypedDict):
    schema: str
    description: str
    reference: str
    input_recipe: str
    warmup_policy: str
    generator_sha256: str
    python: str
    numpy: str
    scipy: str
    profiles: list[Profile]
    recursive: Recursive


DESTINATION = Path(__file__).with_name("analytic-band-reference.json")


def input_samples(fs: int, fc: float, width: float, count: int, alias_hz: float) -> RealArray:
    """An input recipe, independently reproduced in the Rust test fixture."""
    n = np.arange(count, dtype=np.float64)
    t = n / fs
    duration = count / fs
    chirp_cycles = 0.1 * width * t + 0.35 * width * t * t / duration
    envelope = 0.55 + 0.15 * np.cos(2.0 * np.pi * chirp_cycles)
    values = (
        envelope * np.cos(2.0 * np.pi * fc * t + 0.37)
        + 0.2 * np.cos(2.0 * np.pi * (fc + 0.4 * width) * t - 0.23)
        + 0.1 * np.cos(2.0 * np.pi * alias_hz * t + 0.19)
        + 0.05 * np.sin(2.0 * np.pi * (0.33 * fs) * t)
    )
    values[:17] = 0.0
    values[count // 3:count // 3 + 43] = 0.0
    return values


def select_checkpoints(indices: NDArray[np.int64], edges: list[int]) -> NDArray[np.int64]:
    selected = set(np.linspace(0, len(indices) - 1, 81, dtype=int).tolist())
    selected.update(range(min(4, len(indices))))
    for edge in edges:
        i = int(np.searchsorted(indices, edge))
        selected.update(j for j in (i - 1, i, i + 1) if 0 <= j < len(indices))
    return np.asarray(sorted(selected), dtype=np.int64)


def profile(fs: int, fc: float, width: float) -> Profile:
    decimation = max(1, int(fs // (8.0 * width)))
    phase = decimation // 3
    taps, beta = signal.kaiserord(80.0, (0.5 * width) / (fs / 2.0))
    fir = signal.firwin(taps | 1, 1.25 * width, window=("kaiser", beta), fs=fs)
    order, critical = signal.ellipord(width, 1.5 * width, 0.01, 80.0, fs=fs)
    sos = signal.ellip(order, 0.01, 80.0, critical, fs=fs, output="sos")
    radius = float(np.max(np.abs(signal.sos2zpk(sos)[1])))
    # An explicitly declared, conservative diagnostic horizon. It is not a
    # proven absolute error bound for arbitrary input/state or a product latency.
    warmup = int(np.ceil(-40.0 / np.log(radius)))
    count = max(warmup + fs // 10, fs // 3)
    alias_hz = fc + fs / decimation
    if alias_hz >= fs / 2:
        alias_hz = fc - fs / decimation
    assert 0 < alias_hz < fs / 2
    n = np.arange(count, dtype=np.int64)
    indices = n[phase::decimation]
    mixed = 2.0 * input_samples(fs, fc, width, count, alias_hz) * np.exp(-2j * np.pi * fc * n / fs)
    fir_output = signal.lfilter(fir, [1.0], mixed)[indices]
    sos_output = signal.sosfilt(sos, mixed)[indices]
    checkpoints = select_checkpoints(indices, [17, len(fir) - 1, warmup - 1, count // 3, count // 3 + 43])
    tone = 2.0 * np.cos(2.0 * np.pi * alias_hz * n / fs + 0.2) * np.exp(-2j * np.pi * fc * n / fs)
    ready = indices >= warmup - 1
    assert np.any(ready)
    fir_tone = signal.lfilter(fir, [1.0], tone)[indices][ready]
    sos_tone = signal.sosfilt(sos, tone)[indices][ready]
    fir_rms = float(np.sqrt(np.mean(np.abs(fir_tone) ** 2)))
    sos_rms = float(np.sqrt(np.mean(np.abs(sos_tone) ** 2)))
    assert fir_rms < 10 ** (-65 / 20) and sos_rms < 10 ** (-65 / 20)
    assert np.array_equal(fir, fir[::-1])
    return {
        "name": f"{fs}Hz-{int(fc)}Hz-{int(width)}Hz",
        "source_sample_rate": fs,
        "center_hz": fc,
        "nominal_half_width_hz": width,
        "decimation": decimation,
        "decimation_phase": phase,
        "sample_count": count,
        "alias_probe_hz": alias_hz,
        "fir_taps": [float(v) for v in fir],
        "sos_sections": [{"b": [float(v) for v in row[:3]], "a": [float(v) for v in row[3:]]} for row in sos],
        "sos_warmup_samples": warmup,
        "fir_exactly_symmetric": True,
        "alias_probe_expected_rms": {"fir": fir_rms, "sos": sos_rms},
        "checkpoints": [
            {"offset": int(indices[i]), "fir": [float(fir_output[i].real), float(fir_output[i].imag)],
             "sos": [float(sos_output[i].real), float(sos_output[i].imag)]}
            for i in checkpoints
        ],
    }


def recursive_fixture(profiles: list[Profile]) -> Recursive:
    acoustic = next(p for p in profiles if p["name"] == "48000Hz-1000Hz-100Hz")
    modulation = next(p for p in profiles if p["name"] == "800Hz-40Hz-10Hz")
    # Literal profile values below avoid untyped dynamic casts in this offline
    # oracle. These indices/configurations are checked in the Rust consumer.
    fs = 48_000
    count = 3 * fs
    n = np.arange(count)
    pcm = 0.5 * np.cos(2 * np.pi * 1000 * n / fs) + 0.5 * np.cos(2 * np.pi * 1040 * n / fs)
    mixed = 2.0 * pcm * np.exp(-2j * np.pi * 1000 * n / fs)
    first_indices = np.arange(count)[20::60]
    second_indices = np.arange(len(first_indices))[3::10]
    rows: dict[str, list[RecursiveCheckpoint]] = {}
    for kernel in ("fir", "sos"):
        if kernel == "fir":
            first = signal.lfilter(np.asarray(acoustic["fir_taps"], dtype=float), [1.0], mixed)[first_indices]
        else:
            first_sos = np.asarray([row["b"] + row["a"] for row in acoustic["sos_sections"]], dtype=float)
            first = signal.sosfilt(first_sos, mixed)[first_indices]
        envelope = np.abs(first) ** 2
        m = np.arange(len(envelope))
        second_mixed = 2.0 * envelope * np.exp(-2j * np.pi * 40 * m / 800)
        if kernel == "fir":
            second = signal.lfilter(np.asarray(modulation["fir_taps"], dtype=float), [1.0], second_mixed)[second_indices]
        else:
            second_sos = np.asarray([row["b"] + row["a"] for row in modulation["sos_sections"]], dtype=float)
            second = signal.sosfilt(second_sos, second_mixed)[second_indices]
        points = select_checkpoints(second_indices, [804, 11252])
        rows[kernel] = [{"offset": int(second_indices[i]), "re": float(second[i].real), "im": float(second[i].imag)} for i in points]
    return {"source_sample_count": count, "acoustic_profile": acoustic["name"], "modulation_profile": modulation["name"], "checkpoints": rows}


def main() -> None:
    profiles = [profile(fs, fc, width) for fs in (44_100, 48_000, 96_000) for fc, width in ((1000.0, 100.0), (20_000.0, 1000.0))]
    profiles.append(profile(800, 40.0, 10.0))
    result: Reference = {
        "schema": "analytic-band-scipy-reference/1",
        "description": "Independent test-only coefficient and output oracle; no production/runtime filter design authority.",
        "reference": "https://github.com/rhythmatician/FractalSync/pull/363",
        "input_recipe": "tone-am-chirp-silence/1; input_samples in the generator; IEEE binary64 real input",
        "warmup_policy": "ceil(-40/log(max_pole_radius)); diagnostic heuristic, not certified settling or perceptual validity",
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "profiles": profiles,
        "recursive": recursive_fixture(profiles),
    }
    DESTINATION.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"wrote {DESTINATION} ({DESTINATION.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
