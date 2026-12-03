"""Independent offline phase-texture counterexample, outside runtime/training.

Capability: python:diagnostics (ADR 0001). This experiment uses circular ideal
Fourier selectors, not canonical Rust extraction, causal filters, or full JTFS.
It tests which statistics discard an exactly controlled phase relationship.
Run with the project interpreter and --out DIR.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from typing import TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray

RealArray: TypeAlias = NDArray[np.float64]
ComplexArray: TypeAlias = NDArray[np.complex128]


class ComplexValue(TypedDict):
    real: float
    imag: float
    magnitude: float


class PairComparison(TypedDict):
    power_relative_l2: float
    sorted_values_relative_l2: float
    ordinary_correlation_plus: ComplexValue
    ordinary_correlation_minus: ComplexValue
    harmonic_2_1_plus: ComplexValue
    harmonic_2_1_minus: ComplexValue
    harmonic_separation: float
    circular_shift_error: float
    gain_offset_error: float


def complex_value(z: complex) -> ComplexValue:
    return {"real": float(z.real), "imag": float(z.imag), "magnitude": abs(z)}


def relative_l2(reference: RealArray, other: RealArray) -> float:
    norm = float(np.linalg.norm(reference))
    if norm == 0:
        raise ValueError("The reference must have positive norm.")
    return float(np.linalg.norm(other - reference) / norm)


def harmonic(z: ComplexArray, order: int) -> ComplexArray:
    """H_k(z)=|z| exp(i k arg z), with an explicit zero definition."""
    amplitude = np.abs(z)
    unit = np.ones_like(z)
    np.divide(z, amplitude, out=unit, where=amplitude > 0)
    return np.asarray(amplitude * unit**order, dtype=np.complex128)


def raw_coherence(first: ComplexArray, second: ComplexArray, order: int) -> complex:
    """Analytic-energy normalized raw moment, not centered covariance or C2's scale."""
    denominator = float(np.sqrt(np.mean(np.abs(first)**2) * np.mean(np.abs(second)**2)))
    if denominator <= 0:
        raise ValueError("Both coefficient fields must have positive energy.")
    return complex(np.mean(harmonic(first, order) * np.conj(second)) / denominator)


def selected_mode(x: RealArray, index: tuple[int, ...]) -> ComplexArray:
    """Recover one positive-frequency component with its analytic amplitude."""
    spectrum = np.fft.fftn(x)
    selected = np.zeros_like(spectrum)
    selected[index] = 2 * spectrum[index]
    return np.asarray(np.fft.ifftn(selected), dtype=np.complex128)


def pair_comparison(
    plus: RealArray,
    minus: RealArray,
    first_index: tuple[int, ...],
    second_index: tuple[int, ...],
    shift: tuple[int, ...],
) -> PairComparison:
    first_plus = selected_mode(plus, first_index)
    second_plus = selected_mode(plus, second_index)
    first_minus = selected_mode(minus, first_index)
    second_minus = selected_mode(minus, second_index)
    gamma_plus = raw_coherence(first_plus, second_plus, 2)
    gamma_minus = raw_coherence(first_minus, second_minus, 2)
    shifted = np.roll(plus, shift, axis=tuple(range(plus.ndim)))
    rescaled = 2.5 * plus + 0.7
    shifted_gamma = raw_coherence(
        selected_mode(shifted, first_index), selected_mode(shifted, second_index), 2
    )
    rescaled_gamma = raw_coherence(
        selected_mode(rescaled, first_index), selected_mode(rescaled, second_index), 2
    )
    return {
        "power_relative_l2": relative_l2(
            np.abs(np.fft.fftn(plus - plus.mean()))**2,
            np.abs(np.fft.fftn(minus - minus.mean()))**2,
        ),
        "sorted_values_relative_l2": relative_l2(np.sort(plus.ravel()), np.sort(minus.ravel())),
        "ordinary_correlation_plus": complex_value(raw_coherence(first_plus, second_plus, 1)),
        "ordinary_correlation_minus": complex_value(raw_coherence(first_minus, second_minus, 1)),
        "harmonic_2_1_plus": complex_value(gamma_plus),
        "harmonic_2_1_minus": complex_value(gamma_minus),
        "harmonic_separation": abs(gamma_plus - gamma_minus),
        "circular_shift_error": abs(shifted_gamma - gamma_plus),
        "gain_offset_error": abs(rescaled_gamma - gamma_plus),
    }


def acoustic_envelope(pcm: RealArray, sample_rate: float) -> RealArray:
    """One deliberately wide analytic band containing the carrier and sidebands."""
    frequencies = np.fft.fftfreq(pcm.size, 1 / sample_rate)
    mask = (frequencies >= 900) & (frequencies <= 1100)
    return np.asarray(np.abs(np.fft.ifft(2 * np.fft.fft(pcm) * mask)), dtype=np.float64)


def make_figure(
    out: Path,
    time: RealArray,
    plus: RealArray,
    minus: RealArray,
    field_plus: RealArray,
    field_minus: RealArray,
    audio: PairComparison,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.3), layout="constrained")
    colors = ("#23649b", "#cc5c22")
    axes[0, 0].plot(time, plus, label="+π/2", color=colors[0])
    axes[0, 0].plot(time, minus, label="−π/2", color=colors[1], linestyle="--")
    axes[0, 0].set(xlim=(0, .5), xlabel="Time (s)", ylabel="Extracted envelope", title="Different temporal organization")
    axes[0, 0].legend(title="Second harmonic phase")
    frequencies = np.fft.rfftfreq(time.size, float(time[1] - time[0]))
    for y, color, label, style in zip((plus, minus), colors, ("+π/2", "−π/2"), ("-", "--")):
        power = np.abs(np.fft.rfft(y - y.mean()))**2
        axes[0, 1].plot(frequencies, power / power.max(), color=color, label=label, linestyle=style)
    axes[0, 1].set(xlim=(0, 12), xlabel="Modulation frequency (Hz)", ylabel="Normalized power", title="Same power and amplitude histogram")
    axes[0, 1].legend()
    phi = np.linspace(0, 2 * np.pi, 256)
    axes[0, 2].plot(np.cos(phi), np.sin(phi), color="0.75", linewidth=1)
    for key, color, label in zip(("harmonic_2_1_plus", "harmonic_2_1_minus"), colors, ("+π/2 → −i", "−π/2 → +i")):
        value = audio[key]
        axes[0, 2].arrow(0, 0, value["real"], value["imag"], color=color, width=.015, length_includes_head=True)
        axes[0, 2].scatter(value["real"], value["imag"], color=color, label=label)
    axes[0, 2].set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3), aspect="equal", xlabel="Real Γ₂,₁", ylabel="Imaginary Γ₂,₁", title="Complex relation retains the difference")
    axes[0, 2].legend(fontsize=8, loc="center left")
    for ax, field, sign in zip(axes[1, :2], (field_plus, field_minus), ("+π/2", "−π/2")):
        ax.imshow(field, origin="lower", extent=(0, 2 * np.pi, -2, 0), aspect="auto", cmap="cividis", vmin=.4, vmax=1.6)
        ax.set(xlabel="Angle θ (rad)", ylabel="Log radius u", title=f"Synthetic log-polar field: {sign}")
    axes[1, 2].axis("off")
    axes[1, 2].text(0, .95, "One statistic, two domains\n\nH₂(z) = |z| exp(2i arg z)\nΓ₂,₁ = ⟨H₂(z₁) conj(z₂)⟩ / √(E₁E₂)\n\nBoth |Γ| values equal 1.\nTheir phases differ by π.\n\nIdeal periodic selectors only.\nSynthetic visual fields are not Julia sets.\nNo perceptual correspondence is assumed.", va="top", fontsize=11, linespacing=1.4)
    fig.suptitle("Power and coherence magnitude can both miss phase organization", fontsize=14)
    fig.savefig(out / "phase-texture-bridge.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    sample_rate = 4096
    samples = 8192
    time = np.arange(samples, dtype=np.float64) / sample_rate
    phase = 2 * np.pi * 4 * time
    envelope_plus = 1 + .4 * np.cos(phase) + .2 * np.cos(2 * phase + np.pi / 2)
    envelope_minus = 1 + .4 * np.cos(phase) + .2 * np.cos(2 * phase - np.pi / 2)
    carrier = np.cos(2 * np.pi * 1000 * time)
    plus = acoustic_envelope(.5 * envelope_plus * carrier, sample_rate)
    minus = acoustic_envelope(.5 * envelope_minus * carrier, sample_rate)
    audio = pair_comparison(plus, minus, (8,), (16,), (137,))
    # Uniform cylindrical grid; radial periodicity is a manufactured control.
    # Physical log radius spans [-2,0); the Fourier radial index is 3 cycles.
    u = -2 + 2 * np.arange(192, dtype=np.float64) / 192
    theta = 2 * np.pi * np.arange(256, dtype=np.float64) / 256
    coordinate_phase = 2 * np.pi * 3 * (u[:, None] + 2) / 2 + 2 * theta[None, :]
    field_plus = 1 + .4 * np.cos(coordinate_phase) + .2 * np.cos(2 * coordinate_phase + np.pi / 2)
    field_minus = 1 + .4 * np.cos(coordinate_phase) + .2 * np.cos(2 * coordinate_phase - np.pi / 2)
    visual = pair_comparison(field_plus, field_minus, (3, 2), (6, 4), (13, 29))
    error_plus = relative_l2(.5 * envelope_plus, plus)
    error_minus = relative_l2(.5 * envelope_minus, minus)
    assert max(error_plus, error_minus) < 1e-10
    for result in (audio, visual):
        assert result["power_relative_l2"] < 1e-10
        assert result["sorted_values_relative_l2"] < 1e-10
        assert result["harmonic_separation"] > 1.999999
        assert result["ordinary_correlation_plus"]["magnitude"] < 1e-10
        assert result["ordinary_correlation_minus"]["magnitude"] < 1e-10
        assert abs(complex(result["harmonic_2_1_plus"]["real"], result["harmonic_2_1_plus"]["imag"]) + 1j) < 1e-10
        assert abs(complex(result["harmonic_2_1_minus"]["real"], result["harmonic_2_1_minus"]["imag"]) - 1j) < 1e-10
        assert result["circular_shift_error"] < 1e-10
        assert result["gain_offset_error"] < 1e-10
    data = {
        "scope": "offline ideal periodic Fourier selectors; no causal/native/JTFS/perceptual claim",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "convention": "Gamma21=mean(H2(first)*conj(second))/sqrt(mean(abs(first)^2)*mean(abs(second)^2)); raw moment",
        "config": {"audio_sample_rate": sample_rate, "audio_samples": samples, "carrier_hz": 1000, "modulation_hz": [4, 8], "envelope_coefficients": [1, .4, .2], "phase_offsets": [float(np.pi / 2), float(-np.pi / 2)], "audio_analytic_band_hz": [900, 1100], "visual_shape": [192, 256], "visual_log_radius_range": [-2, 0], "visual_mode_indices": [[3, 2], [6, 4]]},
        "envelope_recovery_relative_l2": [error_plus, error_minus],
        "audio": audio,
        "synthetic_cylindrical_field": visual,
    }
    (out / "phase-texture-bridge-results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    make_figure(out, time, plus, minus, field_plus, field_minus, audio)
    print(json.dumps({"envelope_error": max(error_plus, error_minus), "audio": audio, "visual": visual}, indent=2))


if __name__ == "__main__":
    main()
