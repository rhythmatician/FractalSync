"""Offline #109 filter comparison; never imported by training or runtime.

The canonical recurrence is validated by compiling the unchanged Rust source.
SciPy is an independent diagnostic/reference, not a second runtime authority.
Run from the repository root with its Python environment:
  python formal/checks/compare_cycle_filter_bank.py --output formal/checks/cycle-filter-comparison-results.json
Cargo builds the native probe offline; see run_native_cycle_filter_probe.py.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
import scipy
from scipy import optimize, signal

from check_native_rate_bank import Band
from run_native_cycle_filter_probe import run_probe_json

RealArray: TypeAlias = NDArray[np.float64]
ComplexArray: TypeAlias = NDArray[np.complex128]
Json: TypeAlias = str | int | float | bool | None | list["Json"] | dict[str, "Json"]
ROOT = Path(__file__).resolve().parents[2]
LABELS = {
    "fir": "Kaiser FIR reference",
    "q4": "CycleBank q=4",
    "matched_bandwidth": "Two poles, matched -3 dB width",
    "matched_delay": "Two poles, matched DC delay",
    "elliptic": "Elliptic 0.01/80 dB",
}
SWEEP_POINTS = 1 << 19


def db(value: RealArray | float) -> RealArray:
    return 20.0 * np.log10(np.maximum(np.asarray(value), 1.0e-15))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_description() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "not reported by host"


@dataclass
class Design:
    name: str
    fs: float
    fc: float
    width: float
    decimation: int
    h: RealArray | None = None
    rho: float | None = None
    q: float | None = None
    sos: RealArray | None = None
    order: int = 2

    def response(self, frequencies: RealArray) -> ComplexArray:
        if self.h is not None:
            return signal.freqz(self.h, worN=frequencies, fs=self.fs)[1]
        if self.sos is not None:
            return signal.sosfreqz(self.sos, worN=frequencies, fs=self.fs)[1]
        assert self.rho is not None
        return ((1.0 - self.rho) / (1.0 - self.rho * np.exp(-2j * np.pi * frequencies / self.fs))) ** 2

    def at(self, frequency: float) -> complex:
        return complex(self.response(np.asarray([frequency]))[0])

    def bandwidth_3db(self) -> float:
        if self.rho is not None:
            argument = (1-self.rho)*np.sqrt(np.sqrt(2)-1)/(2*np.sqrt(self.rho))
            if argument >= 1:
                raise ValueError("Two-pole response has no -3 dB crossing below Nyquist")
            return float(self.fs/np.pi*np.arcsin(argument))
        return float(optimize.brentq(lambda f: abs(self.at(f)) - 2**-0.5, 0.0, 2.0 * self.width))

    def delay_seconds(self, frequencies: RealArray) -> RealArray:
        if self.h is not None:
            return np.full_like(frequencies, (len(self.h) - 1) / (2.0 * self.fs))
        omega = 2.0 * np.pi * frequencies / self.fs
        if self.sos is not None:
            z = np.exp(-1j * omega)
            delay = np.zeros_like(frequencies)
            for b0, b1, b2, a0, a1, a2 in self.sos:
                delay += np.real((b1*z + 2*b2*z*z)/(b0 + b1*z + b2*z*z)
                                 - (a1*z + 2*a2*z*z)/(a0 + a1*z + a2*z*z))
            return delay / self.fs
        assert self.rho is not None
        r = self.rho
        denominator = (1-r)**2 + 4*r*np.sin(omega/2)**2
        return 2 * (r*np.cos(omega) - r*r) / denominator / self.fs

    def lowpass(self, values: ComplexArray) -> ComplexArray:
        if self.h is not None:
            return signal.lfilter(self.h, [1.0], values)
        if self.sos is not None:
            return signal.sosfilt(self.sos, values)
        assert self.rho is not None
        stage = signal.lfilter([1-self.rho], [1.0, -self.rho], values)
        return signal.lfilter([1-self.rho], [1.0, -self.rho], stage)

    def sample(self, pcm: RealArray) -> tuple[NDArray[np.int64], ComplexArray]:
        n = np.arange(len(pcm), dtype=np.int64)
        mixed = 2.0 * pcm * np.exp(-2j * np.pi * self.fc * n / self.fs)
        k = n[::self.decimation]
        if self.h is not None:
            # Do not flush the tail: outputs after the last received sample
            # would require an explicit end-of-stream zero-padding policy.
            return k, signal.upfirdn(self.h, mixed, down=self.decimation)[:len(k)]
        return k, self.lowpass(mixed)[::self.decimation]

    def settling_samples(self) -> int:
        if self.h is not None:
            return len(self.h) - 1
        if self.sos is not None:
            radius = float(np.max(np.abs(signal.sos2zpk(self.sos)[1])))
        else:
            assert self.rho is not None
            radius = self.rho
        # Conservative diagnostic horizon, followed by an explicit tail check.
        return int(np.ceil(-40.0 / np.log(radius)))


def designs(fs: float, fc: float, width: float, minimum_rate: float = 0.0) -> list[Design]:
    ref = Band(fs, fc, width, min_output_rate=minimum_rate)
    fir = Design("fir", fs, fc, width, ref.decimation, h=ref.h, order=len(ref.h)-1)
    bandwidth = fir.bandwidth_3db()
    alpha = 2*np.arcsinh(np.sin(np.pi*bandwidth/fs) / np.sqrt(np.sqrt(2)-1))
    rho_bandwidth = float(np.exp(-alpha))
    delay_samples = (len(ref.h) - 1) / 2
    rho_delay = delay_samples / (delay_samples + 2)
    result = [fir]
    for name, rho in (("q4", np.exp(-fc/(4*fs))), ("matched_bandwidth", rho_bandwidth), ("matched_delay", rho_delay)):
        result.append(Design(name, fs, fc, width, ref.decimation, rho=float(rho), q=float(-fc/(fs*np.log(rho)))))
    order, critical = signal.ellipord(width, 1.5*width, 0.01, 80, fs=fs)
    sos = signal.ellip(order, 0.01, 80, critical, fs=fs, output="sos")
    result.append(Design("elliptic", fs, fc, width, ref.decimation, sos=sos, order=int(order)))
    return result


def step_metrics(design: Design) -> dict[str, Json]:
    count = max(2*(design.settling_samples() + 2), int(0.04*design.fs))
    if design.h is not None:
        step = np.concatenate((np.cumsum(design.h), np.full(count-len(design.h), np.sum(design.h))))
    else:
        step = np.real(design.lowpass(np.ones(count, dtype=np.complex128)))
    dc = float(design.at(0.0).real)
    normalized = step / dc
    assert np.max(np.abs(normalized[-max(2, count//20):] - 1)) < 1.0e-8, (design.name, design.fs, design.width)
    result: dict[str, Json] = {}
    for level in (0.1, 0.5, 0.9):
        indices = np.flatnonzero(normalized >= level)
        result[f"first_{round(100*level)}_percent_ms"] = float(indices[0] / design.fs * 1000)
    outside = np.flatnonzero(np.abs(normalized-1) > 0.01)
    result["settles_within_1_percent_ms"] = float((outside[-1]+1)/design.fs*1000) if len(outside) else 0.0
    result["overshoot_percent"] = float(max(0, np.max(normalized)-1)*100)
    result["undershoot_percent"] = float(max(0, -np.min(normalized))*100)
    return result


def frequency_metrics(design: Design) -> dict[str, Json]:
    fs, fc, width, d = design.fs, design.fc, design.width, design.decimation
    if design.h is not None:
        freq, response = signal.freqz(design.h, worN=SWEEP_POINTS, fs=fs, include_nyquist=True)
    else:
        freq = np.linspace(0, fs/2, SWEEP_POINTS)
        response = design.response(freq)
    magnitude = np.abs(response)
    stop = freq >= 1.5*width
    output_rate = fs/d
    folded = (freq + output_rate/2) % output_rate - output_rate/2
    alias = (freq > output_rate/2) & (np.abs(folded) <= width)
    passfreq = np.linspace(0, width, 2049)
    passmag = np.abs(design.response(passfreq))
    delay = 1000 * design.delay_seconds(passfreq)
    offsets = np.linspace(-width, width, 1025)
    positive = np.abs(design.response(offsets))
    negative_image = np.abs(design.response(-2*fc-offsets))
    stopmax = max(float(np.max(magnitude[stop])), abs(design.at(1.5*width)))
    state_count = len(design.h)-1 if design.h is not None else (2*len(design.sos) if design.sos is not None else 2)
    cost: dict[str, Json]
    if design.h is not None:
        cost = {"real_multiplies_per_input_output_only": 2*len(design.h)/d,
                "real_multiplies_per_input_symmetric": 2*((len(design.h)+1)//2)/d,
                "fullrate_reference_real_multiplies_per_input": 2*len(design.h)}
    elif design.sos is not None:
        cost = {"real_multiplies_per_input_generic_sos": 10*len(design.sos)}
    else:
        cost = {"real_multiplies_per_input_canonical_loop": 8}
    full_history = None
    if design.h is not None:
        full_history = int(np.ceil((len(design.h)-1)/d))*d/fs*1000
    result: dict[str, Json] = {
        "design": design.name, "fs_hz": fs, "center_hz": fc, "nominal_half_width_hz": width,
        "output_rate_hz": output_rate, "decimation": d, "order": design.order,
        "q_cycles": design.q, "rho": design.rho,
        "bandwidth_3db_hz": design.bandwidth_3db(),
        "passband_gain_min": float(np.min(passmag)), "passband_gain_max": float(np.max(passmag)),
        "gain_at_0_8_width_db": float(db(abs(design.at(0.8*width)))),
        "dc_group_delay_ms": float(delay[0]), "passband_group_delay_min_ms": float(np.min(delay)),
        "passband_group_delay_max_ms": float(np.max(delay)),
        "sampled_stopband_worst_db": float(db(stopmax)),
        "sampled_alias_into_passband_worst_db": float(db(np.max(magnitude[alias]))) if np.any(alias) else None,
        "own_negative_image_worst_relative_db": float(db(np.max(negative_image / positive))),
        "own_negative_image_at_0_8_width_relative_db": float(db(abs(design.at(-2*fc-0.8*width))/abs(design.at(0.8*width)))),
        "complex_state_count_filter_only": state_count, "full_history_first_output_ms": full_history,
        "filter_cost_excludes_demodulator_and_estimator": cost,
        "step": step_metrics(design),
    }
    result["passes_reference_magnitude_and_rejection_gates"] = bool(
        np.min(passmag) >= 0.998 and np.max(passmag) <= 1.002
        and float(db(stopmax)) < -65
        and (not np.any(alias) or float(db(np.max(magnitude[alias]))) < -65)
        and float(db(np.max(negative_image/positive))) < -65
    )
    return result


def legacy_reference_check() -> dict[str, Json]:
    # Reproduce all six earlier carrier cases using the decimation-aware path.
    previous = json.loads((ROOT / "formal/checks/native-rate-bank-results.json").read_text())
    max_difference = 0.0
    for row in previous["rows"]:
        fs, fc, width = row["fs"], row["center"], row["half_width"]
        fir = designs(fs, fc, width)[0]
        assert fir.h is not None
        n = np.arange(fs//2)
        x = 0.7*np.cos(2*np.pi*(fc+0.8*width)*n/fs+0.37)
        k, z = fir.sample(x)
        valid = k >= len(fir.h)-1
        k, z = k[valid], z[valid]
        truth = 0.7*np.exp(1j*(2*np.pi*0.8*width*(k-(len(fir.h)-1)/2)/fs+0.37))
        gain = np.mean(z*np.conj(truth))/np.mean(np.abs(truth)**2)
        max_difference = max(max_difference, abs(abs(gain)-row["gain"]))
        assert abs(abs(gain)-row["gain"]) < 1e-11
        assert np.max(np.abs(z-truth))/0.7 < 0.002
    # Direct saved implementation establishes exact sample identity and causal
    # no-tail convention on one representative chunked stream.
    fs, fc, width = 48000, 1000, 100
    old = Band(fs, fc, width)
    rng = np.random.default_rng(109)
    x = rng.normal(0, 0.1, 12000)
    k, z = old.process(x)
    new_k, new_z = designs(fs, fc, width)[0].sample(x)
    keep = new_k >= 2*old.delay
    assert np.array_equal(k, new_k[keep])
    direct_error = float(np.max(np.abs(z-new_z[keep])))
    assert direct_error < 1e-12
    old.reset()
    parts = [old.process(x[i:i+997]) for i in range(0, len(x), 997)]
    assert np.array_equal(k, np.concatenate([p[0] for p in parts]))
    chunk_error = float(np.max(np.abs(z-np.concatenate([p[1] for p in parts]))))
    assert chunk_error < 1e-12
    return {"six_saved_carrier_gains_max_difference": float(max_difference),
            "direct_vs_output_only_max_complex_difference": direct_error,
            "direct_chunk_difference": chunk_error,
            "reference_git_blob": "61c0872a216a9feb36a2a0a24e3a985d19f41ff4"}


def fit_power(times: RealArray, power: RealArray, rate: float) -> tuple[float, complex, float]:
    matrix = np.column_stack((np.ones(len(times)), np.cos(2*np.pi*rate*times), np.sin(2*np.pi*rate*times)))
    dc, cosine, sine = np.linalg.lstsq(matrix, power, rcond=None)[0]
    residual = float(np.sqrt(np.mean((power-matrix @ np.asarray([dc, cosine, sine]))**2)))
    return float(dc), complex(cosine, -sine), residual


def beating_measurements() -> list[dict[str, Json]]:
    rows: list[dict[str, Json]] = []
    for width in (100.0, 10.0):
        bank = designs(48000, 1000, width, minimum_rate=400)
        warmup = max(b.settling_samples()/b.fs for b in bank)
        n = np.arange(int(np.ceil((warmup+1.0)*48000)))
        x = 0.5*np.cos(2*np.pi*1000*n/48000) + 0.5*np.cos(2*np.pi*1040*n/48000)
        for b in bank:
            k, z = b.sample(x)
            valid = k/b.fs >= warmup
            times, power = k[valid]/b.fs, np.abs(z[valid])**2
            dc, beat, residual = fit_power(times, power, 40)
            expected = 0.5*b.at(40)*np.conj(b.at(0))
            rows.append({"design": b.name, "nominal_half_width_hz": width,
                         "dc": dc, "beat_amplitude": abs(beat), "modulation_depth": abs(beat)/dc,
                         "beat_phase_at_availability_rad": float(np.angle(beat)),
                         "positive_branch_predicted_amplitude": abs(expected),
                         "residual_power_rms": residual, "common_warmup_seconds": warmup})
    return rows


def recursive_measurements() -> list[dict[str, Json]]:
    acoustic = designs(48000, 1000, 100)
    modulation = designs(800, 40, 10)
    warmup_acoustic = max(b.settling_samples()/b.fs for b in acoustic)
    warmup_modulation = max(b.settling_samples()/b.fs for b in modulation)
    total = warmup_acoustic + warmup_modulation + 1.0
    n = np.arange(int(np.ceil(total*48000)))
    x = 0.5*np.cos(2*np.pi*1000*n/48000) + 0.5*np.cos(2*np.pi*1040*n/48000)
    rows: list[dict[str, Json]] = []
    for a, m in zip(acoustic, modulation, strict=True):
        k, z = a.sample(x)
        power = np.abs(z)**2
        km, zm = m.sample(power)
        times = k[km]/48000
        valid = times >= warmup_acoustic+warmup_modulation
        t, y = times[valid], zm[valid]
        # Positive-only analytical value uses known stimulus frequencies. It
        # is an oracle for this fixture, never a runtime phase correction.
        beat = 0.5*a.at(40)*np.conj(a.at(0))
        desired = beat*m.at(0)
        average = complex(np.mean(y))
        phase_factor = np.exp(-1j*np.angle(desired))
        corrected_rmse = float(np.sqrt(np.mean(np.abs(y*phase_factor-0.5)**2)))
        ripple = float(np.sqrt(np.mean(np.abs(y-average)**2)))
        dc_leak = 2*(0.25*abs(a.at(0))**2+0.25*abs(a.at(40))**2)*abs(m.at(-40))
        image_leak = abs(beat)*abs(m.at(-80))
        rows.append({"design": a.name, "measured_mean_amplitude": abs(average),
                     "positive_branch_predicted_amplitude": abs(desired),
                     "complex_ripple_rms": ripple,
                     "oracle_phase_only_corrected_rmse_to_0_5": corrected_rmse,
                     "predicted_envelope_dc_leak_amplitude": dc_leak,
                     "predicted_modulation_image_leak_amplitude": image_leak,
                     "dc_group_delay_sum_ms": float(1000*(a.delay_seconds(np.asarray([0.0]))[0]+m.delay_seconds(np.asarray([0.0]))[0])),
                     "common_warmup_seconds": warmup_acoustic+warmup_modulation})
        assert np.all(np.diff(t) > 0)
    return rows


def dynamic_measurements() -> list[dict[str, Json]]:
    fs, fc = 48000, 1000
    bank = designs(fs, fc, 100)
    # AM rate sweeps 2 -> 80 Hz over three seconds. Exact phase integral.
    duration = 3.0
    warmup = max(b.settling_samples()/fs for b in bank)
    n = np.arange(int((warmup+duration)*fs))
    t = n/fs
    def envelope(time: RealArray) -> RealArray:
        relative = time-warmup
        # Stationary 2 Hz warmup, then a phase-continuous 2 -> 80 Hz sweep.
        phase = 2*np.pi*(2*relative + 0.5*(80-2)/duration*np.maximum(relative, 0)**2)
        return 0.6+0.2*np.cos(phase)
    x = envelope(t)*np.cos(2*np.pi*fc*t)
    rows: list[dict[str, Json]] = []
    for b in bank:
        k, z = b.sample(x)
        times = k/fs
        valid = times >= warmup
        y, times = z[valid], times[valid]
        delay = float(b.delay_seconds(np.asarray([0.0]))[0])
        availability_error = np.sqrt(np.mean(np.abs(y-envelope(times))**2))
        aligned_error = np.sqrt(np.mean(np.abs(y-envelope(times-delay))**2))
        rows.append({"design": b.name,
                     "complex_rmse_at_availability": float(availability_error),
                     "complex_rmse_after_dc_delay_alignment": float(aligned_error),
                     "alignment_delay_ms": 1000*delay, "evaluated_from_seconds": float(times[0]),
                     "scored_modulation_rate_start_hz": float(2+(80-2)/duration*(times[0]-warmup)),
                     "scored_modulation_rate_end_hz": float(2+(80-2)/duration*(times[-1]-warmup))})
    return rows


def native_measurements(profiles: list[list[Design]], benchmark: bool) -> dict[str, Json]:
    cases: list[dict[str, Json]] = []
    benchmarks: list[dict[str, Json]] = []
    expected: dict[str, tuple[ComplexArray, ComplexArray, Design]] = {}
    expected_fir_checksum: dict[str, complex] = {}
    rng = np.random.default_rng(109352)
    for index, bank in enumerate(profiles):
        for b in bank[1:4]:
            n = np.arange(12000)
            t = n/b.fs
            x = (0.6+0.2*np.sin(2*np.pi*7*t))*np.cos(2*np.pi*(b.fc+0.8*b.width)*t+0.37)
            x += rng.normal(0, 0.05, len(n))
            # Prefix/silence/discontinuity are present in each actual replay.
            x[:17] = 0
            x[6000:6200] = 0
            name = f"profile{index}_{b.name}"
            ell = bank[-1]
            assert ell.sos is not None and b.q is not None
            cases.append({"name": name, "fs": b.fs, "fc": b.fc, "q": b.q,
                          "samples": x.tolist(), "sos": ell.sos.tolist()})
            mixed = 2*x*np.exp(-2j*np.pi*b.fc*n/b.fs)
            expected[name] = (b.lowpass(mixed), ell.lowpass(mixed), b)
            if b.name == "matched_bandwidth":
                prefix_name = name+"_prefix"
                cases.append({"name": prefix_name, "fs": b.fs, "fc": b.fc, "q": b.q,
                              "samples": x[:4321].tolist(), "sos": ell.sos.tolist()})
                expected[prefix_name] = (expected[name][0][:4321], expected[name][1][:4321], b)
        if benchmark:
            fir, pair, ell = bank[0], bank[2], bank[-1]
            assert fir.h is not None and ell.sos is not None and pair.q is not None
            n = np.arange(max(int(pair.fs), 4*len(fir.h)))
            x = (0.6+0.2*np.cos(2*np.pi*7*n/pair.fs))*np.cos(2*np.pi*pair.fc*n/pair.fs)
            benchmarks.append({"name": f"profile{index}", "fs": pair.fs, "fc": pair.fc, "q": pair.q,
                               "samples": x.tolist(), "fir_taps": fir.h.tolist(), "decimation": fir.decimation,
                               "repeats": 7, "passes": 4, "sos": ell.sos.tolist()})
            mixed = x*np.exp(-2j*np.pi*pair.fc*(n+1)/pair.fs)
            expected_outputs = signal.upfirdn(fir.h, mixed, down=fir.decimation)
            first = int(np.ceil((len(fir.h)-1)/fir.decimation))
            last = (len(x)-1)//fir.decimation+1
            expected_fir_checksum[f"profile{index}"] = complex(np.sum(expected_outputs[first:last]))
    result = json.loads(run_probe_json(json.dumps({"cases": cases, "benchmarks": benchmarks}, allow_nan=False)))
    assert result["metadata"]["analytic_stages"] == 2
    assert result["metadata"]["canonical_source_sha256"] == sha256(ROOT/"runtime-core/src/cycle_bank.rs")
    assert result["metadata"]["cargo_lock_sha256"] == sha256(ROOT/"formal/checks/native-cycle-filter-probe.Cargo.lock")
    summaries: list[dict[str, Json]] = []
    outputs: dict[str, ComplexArray] = {}
    for row in result["cases"]:
        name = row["name"]
        ref, ell_ref, b = expected[name]
        raw = np.asarray(row.pop("raw_output"))
        out = 2*np.exp(2j*np.pi*b.fc/b.fs)*(raw[:, 0]+1j*raw[:, 1])
        raw_sos = np.asarray(row.pop("experimental_sos_output"))
        ell_out = 2*np.exp(2j*np.pi*b.fc/b.fs)*(raw_sos[:, 0]+1j*raw_sos[:, 1])
        pair_error = float(np.max(np.abs(out-ref)))
        ell_error = float(np.max(np.abs(ell_out-ell_ref)))
        assert pair_error < 2e-9 and ell_error < 2e-9, (name, pair_error, ell_error)
        assert row["max_filter_prefix_difference"] == 0
        assert row["max_cached_lowpass_difference"] == 0
        summaries.append({"name": name, "max_pair_vs_scipy_error": pair_error,
                          "max_sos_vs_scipy_error": ell_error,
                          "max_source_extracted_kernel_error": row["max_cached_lowpass_difference"]})
        outputs[name] = out
    prefix_error = 0.0
    for name, out in outputs.items():
        if name.endswith("_prefix"):
            prefix_error = max(prefix_error, float(np.max(np.abs(out-outputs[name[:-7]][:len(out)]))))
    assert prefix_error == 0
    for row in result["benchmarks"]:
        checksum = complex(*row["fir_direct_checksum"])
        error = float(abs(checksum-expected_fir_checksum[row["name"]]))
        assert error < 1e-8, (row["name"], error)
        assert row["fir_direct_symmetric_checksum_difference"] < 1e-8
        row["fir_checksum_vs_scipy_error"] = error
    result["cases"] = summaries
    result["max_native_prefix_error"] = prefix_error
    result["scope"] = "Actual private single-scale step_grid; no ridge/tracker, binding, browser or real-time acceptance."
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-benchmarks", action="store_true", help="still execute native parity; only omit nondeterministic timing")
    args = parser.parse_args()
    profiles = [designs(fs, fc, width) for fs in (44100, 48000, 96000)
                for fc, width in ((1000, 100), (20000, 1000))]
    profiles.append(designs(800, 40, 10))
    metrics = [frequency_metrics(b) for bank in profiles for b in bank]
    for bank in profiles:
        assert abs(bank[0].bandwidth_3db()-bank[2].bandwidth_3db()) < 1e-7
        assert abs(bank[0].delay_seconds(np.asarray([0.0]))[0]-bank[3].delay_seconds(np.asarray([0.0]))[0]) < 1e-9
    # The original selected-tone assertion is a 65 dB gate, not a claim that
    # the Kaiser approximation achieves its nominal 80 dB everywhere.
    for row in metrics:
        if row["design"] in ("fir", "elliptic"):
            assert row["sampled_stopband_worst_db"] < -65
            assert row["sampled_alias_into_passband_worst_db"] < -65
            assert row["passes_reference_magnitude_and_rejection_gates"]
        else:
            assert not row["passes_reference_magnitude_and_rejection_gates"]
    result: dict[str, Json] = {
        "schema": "cycle-filter-comparison/1", "scope": "Offline primitive comparison under #109; no runtime behavior or contract changes.",
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                        "platform": platform.platform(), "machine": platform.machine(),
                        "cpu": cpu_description(), "timing_context": "Shared host; no core affinity, frequency locking, or browser measurements."},
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in (
            ROOT/"runtime-core/src/cycle_bank.rs", ROOT/"formal/checks/check_native_rate_bank.py",
            Path(__file__).resolve(), ROOT/"formal/checks/native_cycle_filter_probe.rs", ROOT/"formal/checks/run_native_cycle_filter_probe.py",
            ROOT/"formal/checks/native-cycle-filter-probe.Cargo.lock", ROOT/"formal/checks/requirements-cycle-filter-comparison.txt")},
        "conventions": {"amplitude": "2*x*exp(-i*2*pi*fc*n/fs); normalized native raw coefficients by 2*exp(+i*2*pi*fc/fs).",
                        "timestamp": "Retained input index n is availability; FIR phase reference n-(L-1)/2. IIR has frequency-dependent group delay.",
                        "matching": "Independent matched -3 dB half-width and matched DC group delay; no claim of simultaneous bandwidth/delay/rejection equivalence.",
                        "sweep": f"{SWEEP_POINTS} samples on [0,fs/2] plus explicit edges; numerical sweep, not a certified supremum.",
                        "magnitude_rejection_gate": "Pass amplitude 0.998..1.002, stopband/alias/own-image below -65dB. This does not test linear phase or perceptual adequacy.",
                        "cost": "Same host/compiler, precomputed complex input; separate actual step_grid, extracted prefix, cached recurrence, FIR and experimental SOS kernels.",
                        "elliptic": "Separate experimental SOS, pass ripple0.01dB/stop80dB at B/1.5B; not a CycleBank retuning."},
        "legacy_reference": legacy_reference_check(),
        "frequency_metrics": metrics,
        "beating": beating_measurements(),
        "recursive_beating": recursive_measurements(),
        "am_chirp": dynamic_measurements(),
        "native": native_measurements(profiles, not args.skip_benchmarks),
        "checks_passed": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    print(f"Wrote {args.output}; {len(metrics)} frequency cases; actual Rust parity passed.")


if __name__ == "__main__":
    main()
