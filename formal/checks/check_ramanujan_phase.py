"""Offline arithmetic/synthetic Ramanujan diagnostic for FractalSync #339.

Not a runtime period estimator, a Julia renderer, or a perceptual experiment.
Method and frozen finite ranges: docs/research/ramanujan-phase/README.md.
Only NumPy and Matplotlib are required; use the project Python environment.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import platform

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

RealArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]

ROOT = Path(__file__).resolve().parents[2]
RECORD_LENGTH = 60
SEED = 339
NOISE_RECORDS = 4096
Q_MAX = 64
K_MAX = 128
CUMULATIVE_K_MAX = 32
ORTHOGONALITY_Q_MAX = 24


@dataclass(frozen=True)
class Band:
    period_samples: int
    dimension: int
    energy_fraction: float
    energy_fraction_per_dimension: float


@dataclass(frozen=True)
class Fixture:
    name: str
    formula: str
    n_samples: int
    least_period_samples: int
    cycles_per_60_samples: tuple[float, ...]
    phases_radians: tuple[float, ...]
    samples: tuple[float, ...]
    bands: tuple[Band, ...]


@dataclass(frozen=True)
class CumulativeRow:
    maximum_denominator: int
    all_root_count: int
    primary_root_count: int
    mertens: int
    all_first_harmonic: int
    primary_first_harmonic: int
    normalized_all_first_harmonic: float
    normalized_primary_first_harmonic: float | None


@dataclass(frozen=True)
class Arithmetic:
    q_max: int
    k_min: int
    k_max: int
    primitive_sum_comparisons: int
    maximum_complex_sum_error: float
    first_harmonic_mobius_checks: int
    zeroth_harmonic_totient_checks: int
    exact_orthogonality_pairs: int
    orthogonality_q_max: int
    cumulative_identity_checks: int
    maximum_cumulative_complex_error: float
    cumulative_first_harmonics: tuple[CumulativeRow, ...]


@dataclass(frozen=True)
class PhaseSweep:
    phase_radians: tuple[float, ...]
    scalar_captured_energy_fraction: tuple[float, ...]
    full_subspace_energy_fraction: tuple[float, ...]
    quadrature_scalar_fraction: float
    quadrature_full_fraction: float
    maximum_scalar_cosine_squared_error: float


@dataclass(frozen=True)
class WindowCase:
    name: str
    n_samples: int
    cycles_per_60_samples: float
    window: str
    period_12_subspace_exists: bool
    period_12_energy_fraction: float | None
    periodic_embedding_applicable_to_underlying_tone: bool
    bands: tuple[Band, ...]


@dataclass(frozen=True)
class NoiseBand:
    period_samples: int
    dimension: int
    expected_fraction: float
    observed_mean_fraction: float
    expected_fraction_per_dimension: float
    observed_mean_fraction_per_dimension: float


@dataclass(frozen=True)
class SignalChecks:
    common_cycle_samples: int
    maximum_basis_gram_error: float
    maximum_component_inner_product: float
    maximum_reconstruction_error: float
    maximum_parseval_error: float
    maximum_circular_shift_energy_error: float
    maximum_ramanujan_projector_dft_matrix_error: float
    maximum_ramanujan_projector_application_error: float
    maximum_ramanujan_projector_idempotence_error: float
    maximum_ramanujan_projector_partition_error: float
    maximum_interference_power_difference_3_4_vs_5_6: float
    maximum_phase_change_band_energy_difference: float
    maximum_phase_change_fourier_magnitude_difference: float
    phase_changed_waveform_rms_difference: float
    original_locking_phase_radians: float
    changed_locking_phase_radians: float
    changed_locking_phase_modulo_turn_radians: float
    pure_period_3_primitive_6_fraction: float
    pure_period_3_all_6_periodic_fraction: float
    least_period_6_primitive_6_fraction: float
    least_period_6_support_lcm: int
    noise_seed: int
    noise_records: int
    noise_bands: tuple[NoiseBand, ...]
    maximum_noise_baseline_deviation: float


@dataclass(frozen=True)
class Report:
    schema: str
    script_sha256: str
    python_version: str
    numpy_version: str
    matplotlib_version: str
    scope: str
    root_weight: str
    root_angle_convention: str
    arithmetic: Arithmetic
    signal_checks: SignalChecks
    fixtures: tuple[Fixture, ...]
    phase_sweep: PhaseSweep
    window_cases: tuple[WindowCase, ...]


def divisors(n: int) -> tuple[int, ...]:
    """Positive divisors; this diagnostic only calls it for positive n."""
    if n <= 0:
        raise ValueError("divisor argument must be positive")
    return tuple(d for d in range(1, n + 1) if n % d == 0)


def mobius(n: int) -> int:
    if n < 1:
        raise ValueError("Möbius argument must be positive")
    sign, remaining, factor = 1, n, 2
    while factor * factor <= remaining:
        if remaining % factor == 0:
            remaining //= factor
            sign = -sign
            if remaining % factor == 0:
                return 0
        factor += 1
    return -sign if remaining > 1 else sign


def totient(q: int) -> int:
    return sum(math.gcd(a, q) == 1 for a in range(q))


def ramanujan(q: int, k: int) -> int:
    """Exact integer formula, including k=0 and negative k."""
    return sum(d * mobius(q // d) for d in divisors(q) if k % d == 0)


def complex_root_sum(q: int, k: int) -> complex:
    # Negative angle agrees with inverse turn; the sum is real and even in k.
    return sum(
        (complex(np.exp(-2j * np.pi * ((a * k) % q) / q))
         for a in range(q) if math.gcd(a, q) == 1),
        0j,
    )


def arithmetic_checks() -> Arithmetic:
    max_root_error = 0.0
    for q in range(1, Q_MAX + 1):
        assert ramanujan(q, 1) == mobius(q)
        assert ramanujan(q, 0) == totient(q)
        for k in range(-K_MAX, K_MAX + 1):
            value = ramanujan(q, k)
            assert value == ramanujan(q, -k)
            max_root_error = max(max_root_error, abs(complex_root_sum(q, k) - value))
    assert max_root_error < 1e-10

    for q in range(1, ORTHOGONALITY_Q_MAX + 1):
        for r in range(1, ORTHOGONALITY_Q_MAX + 1):
            length = math.lcm(q, r)
            inner = sum(ramanujan(q, n) * ramanujan(r, n) for n in range(length))
            assert inner == (length * totient(q) if q == r else 0)

    mertens = [0]
    for n in range(1, Q_MAX + 1):
        mertens.append(mertens[-1] + mobius(n))
    rows: list[CumulativeRow] = []
    max_cumulative_error = 0.0
    for n in range(1, Q_MAX + 1):
        for k in range(1, CUMULATIVE_K_MAX + 1):
            direct = sum(ramanujan(q, k) for q in range(1, n + 1))
            grouped = sum(d * mertens[n // d] for d in divisors(k))
            assert direct == grouped
            numeric = sum((complex_root_sum(q, k) for q in range(1, n + 1)), 0j)
            max_cumulative_error = max(max_cumulative_error, abs(numeric - grouped))
        count = sum(totient(q) for q in range(1, n + 1))
        first = sum(ramanujan(q, 1) for q in range(1, n + 1))
        primary = sum(ramanujan(q, 1) for q in range(2, n + 1))
        assert first == mertens[n] and primary == first - 1
        rows.append(CumulativeRow(n, count, count - 1, mertens[n], first, primary,
                                  first / count, primary / (count - 1) if n > 1 else None))
    assert max_cumulative_error < 1e-9
    return Arithmetic(Q_MAX, -K_MAX, K_MAX, Q_MAX * (2 * K_MAX + 1),
                      max_root_error, Q_MAX, Q_MAX, ORTHOGONALITY_Q_MAX**2,
                      ORTHOGONALITY_Q_MAX, Q_MAX * CUMULATIVE_K_MAX,
                      max_cumulative_error, tuple(rows))


def bin_indices(length: int, q: int) -> list[int]:
    return [k for k in range(length) if length // math.gcd(length, k) == q]


def component_and_bands(signal: RealArray) -> tuple[ComplexArray, tuple[Band, ...]]:
    """Orthogonal circular-record decomposition, only q dividing record length."""
    length = len(signal)
    transform = np.fft.fft(signal)
    total = float(np.sum(np.abs(transform) ** 2))
    if total == 0:
        raise ValueError("zero signal has no normalized energy distribution")
    components: list[ComplexArray] = []
    bands: list[Band] = []
    for q in divisors(length):
        bins = bin_indices(length, q)
        kept = np.zeros(length, dtype=np.complex128)
        kept[bins] = transform[bins]
        components.append(np.fft.ifft(kept))
        fraction = float(np.sum(np.abs(kept) ** 2) / total)
        bands.append(Band(q, len(bins), fraction, fraction / len(bins)))
    return np.stack(components), tuple(bands)


def band_fraction(bands: tuple[Band, ...], q: int) -> float:
    return next(b.energy_fraction for b in bands if b.period_samples == q)


def signal(cycles: tuple[float, ...], phases: tuple[float, ...], length: int = RECORD_LENGTH) -> RealArray:
    t = np.arange(length, dtype=np.float64) / RECORD_LENGTH
    return np.sum([np.cos(2 * np.pi * k * t + phase)
                   for k, phase in zip(cycles, phases, strict=True)], axis=0)


def fixture(name: str, formula: str, period: int, cycles: tuple[float, ...],
            phases: tuple[float, ...]) -> Fixture:
    values = signal(cycles, phases)
    _, bands = component_and_bands(values)
    # Verify the claimed exact synthetic least period to floating tolerance;
    # the formulas, not this sampled check, establish its conventional meaning.
    observed = next(q for q in divisors(RECORD_LENGTH)
                    if np.max(np.abs(values - np.roll(values, q))) < 1e-10)
    assert observed == period
    return Fixture(name, formula, RECORD_LENGTH, period, cycles, phases,
                   tuple(float(x) for x in values), bands)


def synthetic_checks() -> tuple[SignalChecks, tuple[Fixture, ...], PhaseSweep, tuple[WindowCase, ...]]:
    fixtures = (
        fixture("3:4", "cos(3 theta) + cos(4 theta)", 60, (3., 4.), (0., 0.)),
        fixture("5:6", "cos(5 theta) + cos(6 theta)", 60, (5., 6.), (0., 0.)),
        fixture("3:4 changed relation phase", "cos(3 theta) + cos(4 theta + pi/2)",
                60, (3., 4.), (0., np.pi / 2)),
        fixture("pure period 3", "cos(2 pi n/3)", 3, (20.,), (0.,)),
        fixture("least period 6 without primitive-6 energy", "cos(pi n) + cos(2 pi n/3)",
                6, (30., 20.), (0., 0.)),
    )
    t = np.arange(RECORD_LENGTH, dtype=np.float64) / RECORD_LENGTH
    characters = np.exp(2j * np.pi * np.outer(np.arange(RECORD_LENGTH), t))
    gram_error = float(np.max(np.abs(characters @ characters.conj().T / RECORD_LENGTH
                                     - np.eye(RECORD_LENGTH))))
    # Verification added after the initial experiment: independently construct
    # the full projectors from exact integer Ramanujan kernels, then compare
    # matrices and actual projected fixtures against the DFT implementation.
    projectors = np.array([
        [[ramanujan(q, n - j) / RECORD_LENGTH for j in range(RECORD_LENGTH)]
         for n in range(RECORD_LENGTH)] for q in divisors(RECORD_LENGTH)
    ], dtype=np.float64)
    projector_matrix_error = projector_application_error = projector_idempotence_error = 0.0
    for q, projector in zip(divisors(RECORD_LENGTH), projectors, strict=True):
        basis = characters[bin_indices(RECORD_LENGTH, q)]
        dft_matrix = basis.T @ basis.conj() / RECORD_LENGTH
        projector_matrix_error = max(projector_matrix_error, float(np.max(np.abs(projector - dft_matrix))))
        projector_idempotence_error = max(projector_idempotence_error,
                                          float(np.max(np.abs(projector @ projector - projector))))
    projector_partition_error = float(np.max(np.abs(projectors.sum(axis=0) - np.eye(RECORD_LENGTH))))
    reconstruction_error = parseval_error = shift_error = component_inner = 0.0
    for item in fixtures:
        values = np.array(item.samples, dtype=np.float64)
        components, bands = component_and_bands(values)
        projector_application_error = max(projector_application_error,
                                           float(np.max(np.abs(projectors @ values - components))))
        reconstruction_error = max(reconstruction_error, float(np.max(np.abs(components.sum(axis=0) - values))))
        parseval_error = max(parseval_error, abs(sum(b.energy_fraction for b in bands) - 1))
        component_gram = components @ components.conj().T / RECORD_LENGTH
        component_inner = max(component_inner,
                              float(np.max(np.abs(component_gram - np.diag(np.diag(component_gram))))))
        for offset in range(RECORD_LENGTH):
            _, moved = component_and_bands(np.roll(values, offset))
            shift_error = max(shift_error, max(abs(a.energy_fraction - b.energy_fraction)
                                               for a, b in zip(bands, moved, strict=True)))
    assert max(gram_error, reconstruction_error, parseval_error, shift_error, component_inner) < 1e-10
    assert max(projector_matrix_error, projector_application_error, projector_idempotence_error,
               projector_partition_error) < 1e-10

    theta = 2 * np.pi * t
    z34 = np.exp(3j * theta) + np.exp(4j * theta)
    z56 = np.exp(5j * theta) + np.exp(6j * theta)
    interference_error = float(np.max(np.abs(np.abs(z34) ** 2 - np.abs(z56) ** 2)))
    assert interference_error < 1e-10
    assert band_fraction(fixtures[0].bands, 20) > .499999999
    assert band_fraction(fixtures[0].bands, 15) > .499999999
    assert band_fraction(fixtures[1].bands, 12) > .499999999
    assert band_fraction(fixtures[1].bands, 10) > .499999999

    original, changed = (np.array(fixtures[i].samples) for i in (0, 2))
    energy_difference = max(abs(a.energy_fraction - b.energy_fraction)
                            for a, b in zip(fixtures[0].bands, fixtures[2].bands, strict=True))
    magnitude_difference = float(np.max(np.abs(np.abs(np.fft.fft(original))
                                               - np.abs(np.fft.fft(changed)))) / RECORD_LENGTH)
    waveform_difference = float(np.sqrt(np.mean((original - changed) ** 2)))
    assert max(energy_difference, magnitude_difference) < 1e-10

    phases = np.linspace(0, 2 * np.pi, 129)
    kernel = np.array([ramanujan(4, n) for n in range(RECORD_LENGTH)], dtype=np.float64)
    scalar: list[float] = []
    full: list[float] = []
    for phase in phases:
        values = signal((15.,), (float(phase),))
        scalar.append(float(np.dot(values, kernel) ** 2 / (np.dot(values, values) * np.dot(kernel, kernel))))
        _, bands = component_and_bands(values)
        full.append(band_fraction(bands, 4))
    cosine_error = float(np.max(np.abs(np.array(scalar) - np.cos(phases) ** 2)))
    assert cosine_error < 1e-10 and scalar[32] < 1e-20 and full[32] > 1 - 1e-10
    sweep = PhaseSweep(tuple(float(p) for p in phases), tuple(scalar), tuple(full),
                       scalar[32], full[32], cosine_error)

    period3 = fixtures[3].bands
    period6 = fixtures[4].bands
    support_lcm = math.lcm(*(b.period_samples for b in period6 if b.energy_fraction > 1e-10))
    assert band_fraction(period6, 6) < 1e-20 and support_lcm == 6
    all6 = sum(b.energy_fraction for b in period3 if 6 % b.period_samples == 0)
    assert band_fraction(period3, 6) < 1e-20 and all6 > 1 - 1e-10

    cases: list[WindowCase] = []
    for delta in (0., .05, .2, .5):
        for taper in ("rectangular", "periodic Hann"):
            values = signal((5 + delta,), (0.,))
            if taper == "periodic Hann":
                values *= .5 - .5 * np.cos(theta)
            _, bands = component_and_bands(values)
            cases.append(WindowCase(f"offset {delta:g}, {taper}", RECORD_LENGTH, 5 + delta, taper,
                                    True, band_fraction(bands, 12), delta == 0, bands))
    _, cropped_bands = component_and_bands(signal((5.,), (0.,), 53))
    cases.append(WindowCase("truncate to 53 samples", 53, 5., "rectangular", False,
                            None, False, cropped_bands))

    rng = np.random.default_rng(SEED)
    noise = rng.standard_normal((NOISE_RECORDS, RECORD_LENGTH))
    noise_power = np.abs(np.fft.fft(noise, axis=1)) ** 2
    noise_total = noise_power.sum(axis=1)
    noise_bands: list[NoiseBand] = []
    for q in divisors(RECORD_LENGTH):
        bins = bin_indices(RECORD_LENGTH, q)
        assert len(bins) == totient(q)
        observed = float(np.mean(noise_power[:, bins].sum(axis=1) / noise_total))
        noise_bands.append(NoiseBand(q, len(bins), len(bins) / RECORD_LENGTH, observed,
                                    1 / RECORD_LENGTH, observed / len(bins)))
    noise_deviation = max(abs(b.expected_fraction - b.observed_mean_fraction) for b in noise_bands)
    checks = SignalChecks(RECORD_LENGTH, gram_error, component_inner, reconstruction_error,
                          parseval_error, shift_error, projector_matrix_error, projector_application_error,
                          projector_idempotence_error, projector_partition_error, interference_error, energy_difference,
                          magnitude_difference, waveform_difference, 0., -3 * np.pi / 2,
                          np.pi / 2, band_fraction(period3, 6), all6, band_fraction(period6, 6),
                          support_lcm, SEED, NOISE_RECORDS, tuple(noise_bands), noise_deviation)
    return checks, fixtures, sweep, tuple(cases)


def plot_report(report: Report, directory: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), constrained_layout=True)
    root_ax, phase_ax, period_ax, window_ax = axes.flat
    for q in range(2, 11):
        positions = [((-a / q) % 1) for a in range(q) if math.gcd(a, q) == 1]
        root_ax.scatter(positions, [q] * len(positions), s=34, color="#176b8c")
    root_ax.scatter([0], [1], s=45, facecolors="none", edgecolors="#b05522", marker="D")
    root_ax.set(xlim=(-.03, 1.03), ylim=(.4, 10.7), xlabel="Inverse turn T / (2π), modulo 1",
                ylabel="Primitive multiplier order q", title="A. Rational root catalog on S = 0")
    root_ax.set_xticks([0, .25, .5, .75, 1], ["0", "¼", "½", "¾", "1"])
    root_ax.set_yticks(range(1, 11))
    root_ax.annotate("cusp reference", (0, 1), (.12, 1), va="center", color="#8a4219")
    root_ax.annotate("q = 6: two sites", (5 / 6, 6), (.35, 6.05), color="#13536c",
                     arrowprops={"arrowstyle": "-", "color": "#13536c"})
    root_ax.grid(axis="x", alpha=.15)

    sweep = report.phase_sweep
    turns = np.array(sweep.phase_radians) / (2 * np.pi)
    phase_ax.plot(turns, sweep.full_subspace_energy_fraction, label="full q = 4 subspace", color="#176b8c", lw=2.5)
    phase_ax.plot(turns, sweep.scalar_captured_energy_fraction, label="one unshifted c₄ correlation", color="#c1662b", lw=2)
    phase_ax.set(xlim=(0, 1), ylim=(-.03, 1.08), xlabel="Starting phase / (2π)", ylabel="Captured signal energy fraction",
                 title="B. Scalar correlation can miss all the energy")
    phase_ax.legend(loc="lower center", fontsize=9)
    phase_ax.grid(alpha=.15)

    selected = (10, 12, 15, 20)
    positions = np.arange(len(selected))
    for offset, item, color in ((-.18, report.fixtures[0], "#176b8c"), (.18, report.fixtures[1], "#c1662b")):
        period_ax.bar(positions + offset, [band_fraction(item.bands, q) for q in selected],
                      width=.34, label=item.name, color=color)
    period_ax.set_xticks(positions, [f"{q}\n({60 // q} cycles)" for q in selected])
    period_ax.set(xlabel="Primitive sample-period q (60 samples per common cycle)",
                  ylabel="Energy fraction", ylim=(0, .65),
                  title="C. Same interference envelope, distinct supports")
    period_ax.legend()
    period_ax.grid(axis="y", alpha=.15)

    for taper, color in (("rectangular", "#176b8c"), ("periodic Hann", "#c1662b")):
        cases = [case for case in report.window_cases if case.n_samples == 60 and case.window == taper]
        window_ax.plot([case.cycles_per_60_samples - 5 for case in cases],
                       [case.period_12_energy_fraction for case in cases], "o-", label=taper, color=color, lw=2)
    window_ax.set(xlabel="Additional cycles within the 60-sample record", ylabel="Energy retained in nominal q = 12",
                  title="D. Window and tempo choices change the score", ylim=(0, 1.08))
    window_ax.legend()
    window_ax.grid(alpha=.15)
    fig.suptitle("Ramanujan phase structure: exact arithmetic, synthetic signals", fontsize=16)
    fig.savefig(directory / "ramanujan-phase-diagnostics.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "formal/checks/ramanujan-phase-results.json")
    parser.add_argument("--figures", type=Path, default=ROOT / "docs/research/ramanujan-phase")
    args = parser.parse_args()
    arithmetic = arithmetic_checks()
    checks, fixtures, sweep, windows = synthetic_checks()
    report = Report("ramanujan-phase-offline/1", hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    platform.python_version(), np.__version__, matplotlib.__version__,
                    "Finite arithmetic checks and analytic synthetic records only; no rendered or perceptual evidence.",
                    "One per reduced root; no bulb-size or perceptual weighting.",
                    "T/(2*pi) = -a/q modulo 1; q=1 is a cusp reference excluded from the marked chart.",
                    arithmetic, checks, fixtures, sweep, windows)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(asdict(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_report(report, args.figures)
    print(json.dumps({"results": str(args.results), "figures": str(args.figures),
                      "complex_sum_max_error": arithmetic.maximum_complex_sum_error,
                      "reconstruction_max_error": checks.maximum_reconstruction_error,
                      "quadrature_scalar_fraction": sweep.quadrature_scalar_fraction,
                      "quadrature_full_fraction": sweep.quadrature_full_fraction,
                      "noise_baseline_max_deviation": checks.maximum_noise_baseline_deviation}, indent=2))


if __name__ == "__main__":
    main()
