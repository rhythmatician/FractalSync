"""Offline log-polar geometry probes; no runtime, renderer, or perceptual authority.

The image registration uses finite radial support and circular angle, not a
periodic radial FFT. An ideal cylinder roll is a separately labelled algebra
check. Julia images are direct reference escape-field evaluations followed by
bilinear raster sampling. No Koenigs coordinate is computed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import platform
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
import matplotlib
import scipy
from scipy.ndimage import map_coordinates

RealArray: TypeAlias = NDArray[np.float64]
ComplexArray: TypeAlias = NDArray[np.complex128]
JSON: TypeAlias = None | bool | int | float | str | list["JSON"] | dict[str, "JSON"]


@dataclass(frozen=True)
class Config:
    pixels: int = 384
    half_width: float = 0.66
    iterations: int = 240
    escape_radius: float = 4.0
    radial_samples: int = 128
    angular_samples: int = 256
    r_min: float = 0.025
    r_max: float = 0.60
    radial_search: int = 12


@dataclass(frozen=True)
class Match:
    raw_standardized_rmse: float
    registered_standardized_rmse: float
    registered_relative_rmse: float
    log_radius_shift: float
    angle_shift_rad: float
    selected_radial_index: int
    selected_angular_index: int
    tested_shifts: int


def marked_multiplier(c: complex) -> complex:
    """Independent exact-formula reference of the runtime's selected branch."""
    disc = 1.0 - 4.0 * c
    if disc.imag == 0.0 and disc.real <= 0.0:
        raise ValueError("marked square-root branch cut")
    multiplier = 1.0 - complex(np.sqrt(disc))
    if abs(multiplier) <= 1.0:
        raise ValueError("selected fixed point is not repelling")
    return multiplier


def escape_field(c: complex, initial: ComplexArray, cfg: Config) -> RealArray:
    z = initial.copy()
    live = np.ones(z.shape, dtype=bool)
    field = np.ones(z.shape, dtype=np.float64)
    for k in range(cfg.iterations):
        z[live] = z[live] ** 2 + c
        gone = live & (np.abs(z) > cfg.escape_radius)
        nu = k + 2.0 - np.log2(np.log(np.abs(z[gone])))
        field[gone] = 1.0 - np.exp(-np.maximum(nu, 0.0) / 12.0)
        live[gone] = False
        if not bool(live.any()):
            break
    return field


def raster(c: complex, cfg: Config, scale_log: float = 0.0,
           rotation: float = 0.0) -> RealArray:
    """New raster samples of the transformed continuous reference field."""
    p = marked_multiplier(c) / 2.0
    q = (np.arange(cfg.pixels) + 0.5) * (2.0 * cfg.half_width / cfg.pixels) - cfg.half_width
    screen = q[None, :] + 1j * q[:, None]
    original = p + np.exp(-scale_log - 1j * rotation) * screen
    return escape_field(c, np.asarray(original, dtype=np.complex128), cfg)


def cylinder(image: RealArray, cfg: Config, center_error: complex = 0j) -> RealArray:
    u = np.linspace(np.log(cfg.r_min), np.log(cfg.r_max), cfg.radial_samples)
    theta = np.arange(cfg.angular_samples) * (2.0 * np.pi / cfg.angular_samples)
    z = np.exp(u[:, None] + 1j * theta[None, :]) + center_error
    pixel_size = 2.0 * cfg.half_width / cfg.pixels
    coordinates = np.stack(((z.imag + cfg.half_width) / pixel_size - 0.5,
                            (z.real + cfg.half_width) / pixel_size - 0.5))
    values = np.asarray(map_coordinates(image, coordinates, order=1, mode="constant",
                                       cval=np.nan, prefilter=False), dtype=np.float64)
    if not bool(np.isfinite(values).all()):
        raise ValueError("annulus extends outside raster; no silent fill is permitted")
    return values


def normalized(x: RealArray) -> RealArray:
    std = float(np.std(x))
    if std < 1e-10:
        raise ValueError("degenerate image support")
    return (x - np.mean(x)) / std


def full_window_power_distance(a: RealArray, b: RealArray) -> float:
    """Finite-window descriptor sensitivity, with a radial Hann taper.

    Different annuli contain different physical points. This comparison is
    intentionally not a claimed scale-invariant Fourier-Mellin descriptor.
    """
    taper = np.hanning(a.shape[0])[:, None]
    pa = np.abs(np.fft.fft2(normalized(a) * taper)) ** 2
    pb = np.abs(np.fft.fft2(normalized(b) * taper)) ** 2
    pa /= np.sum(pa)
    pb /= np.sum(pb)
    return float(np.linalg.norm(pa - pb) / np.linalg.norm(pa))


def match(a: RealArray, b: RealArray, cfg: Config) -> Match:
    """Oracle finite shift fit, with the same fixed support for all candidates.

    Radial shifts do not wrap. All angular offsets are allowed; no score is
    called predictive, causal, or a cross-modal perceptual measure.
    """
    margin = cfg.radial_search
    stop = a.shape[0] - margin
    core = a[margin:stop]
    an = normalized(core)
    spectrum = np.fft.fft(an, axis=1)
    best_corr, best_r, best_angle = -np.inf, 0, 0
    for radial in range(-margin, margin + 1):
        bn = normalized(b[margin + radial:stop + radial])
        correlation = np.fft.ifft(
            np.sum(spectrum * np.conj(np.fft.fft(bn, axis=1)), axis=0)
        ).real / an.size
        angle = int(np.argmax(correlation))
        if float(correlation[angle]) > best_corr:
            best_corr = float(correlation[angle])
            best_r, best_angle = radial, angle
    aligned = np.roll(b[margin + best_r:stop + best_r], best_angle, axis=1)
    angular_sample = -best_angle
    angular_sample = (angular_sample + a.shape[1] // 2) % a.shape[1] - a.shape[1] // 2
    du = np.log(cfg.r_max / cfg.r_min) / (cfg.radial_samples - 1)
    return Match(
        raw_standardized_rmse=float(np.sqrt(np.mean((an - normalized(b[margin:stop])) ** 2))),
        registered_standardized_rmse=float(np.sqrt(np.mean((an - normalized(aligned)) ** 2))),
        registered_relative_rmse=float(np.sqrt(np.mean((core - aligned) ** 2)) / np.std(core)),
        log_radius_shift=best_r * float(du),
        angle_shift_rad=angular_sample * (2.0 * np.pi / cfg.angular_samples),
        selected_radial_index=best_r,
        selected_angular_index=angular_sample,
        tested_shifts=(2 * margin + 1) * cfg.angular_samples,
    )


def ideal_characters() -> dict[str, JSON]:
    """Exact periodic-cylinder shift law, separate from finite Julia images."""
    nr, na = 128, 256
    u = np.arange(nr)[:, None] / nr
    theta = np.arange(na)[None, :] / na
    modes = [(3, 5, 1.0), (7, -4, 0.7), (11, 2, 0.4)]
    x = sum(amp * np.cos(2.0 * np.pi * (k * u + m * theta) + 0.31 * k)
            for k, m, amp in modes)
    shifts = (9, 17)
    y = np.roll(x, shifts, axis=(0, 1))
    a, b = np.fft.fft2(x), np.fft.fft2(y)
    k = np.fft.fftfreq(nr)[:, None]
    m = np.fft.fftfreq(na)[None, :]
    predicted = a * np.exp(-2j * np.pi * (k * shifts[0] + m * shifts[1]))
    phase_error = float(np.linalg.norm(b - predicted) / np.linalg.norm(a))
    power_error = float(np.linalg.norm(np.abs(a) ** 2 - np.abs(b) ** 2)
                        / np.linalg.norm(np.abs(a) ** 2))
    assert phase_error < 1e-12 and power_error < 1e-12
    return {
        "scope": "artificial periodic log-radius; algebra sanity check only",
        "complex_phase_law_relative_l2": phase_error,
        "power_relative_l2": power_error,
        "unregistered_complex_relative_l2": float(np.linalg.norm(a - b) / np.linalg.norm(a)),
        "radial_shift_samples": shifts[0], "angular_shift_samples": shifts[1],
    }


def local_return(c: complex) -> dict[str, JSON]:
    multiplier = marked_multiplier(c)
    p = multiplier / 2.0
    radii = np.geomspace(1e-7, 0.20, 18)
    theta = 2.0 * np.pi * np.arange(512) / 512
    forward_errors: list[JSON] = []
    inverse_errors: list[JSON] = []
    coordinate_bounds: list[JSON] = []
    for radius in radii:
        w = radius * np.exp(1j * theta)
        # Relative forward error is exactly |w| / |multiplier|.
        relative = np.abs((multiplier * w + w * w) - multiplier * w) / np.abs(multiplier * w)
        assert bool(np.allclose(relative, radius / abs(multiplier), rtol=0.0, atol=5e-15))
        forward_errors.append(float(np.max(relative)))
        # Select the root nearest p, then rationalize to avoid subtraction.
        root = np.sqrt(p * p + w)
        root = np.where(np.abs(root - p) <= np.abs(-root - p), root, -root)
        inverse = w / (root + p)
        # This ratio removes the chosen branch of log(mu) from the comparison.
        inverse_errors.append(float(np.max(np.abs(np.log(multiplier * inverse / w)))))
        coordinate_bounds.append(float(-np.log1p(-radius / abs(multiplier))))
    return {
        "scope": "direct-coordinate local map; no Koenigs map evaluated",
        "c": [c.real, c.imag], "multiplier": [multiplier.real, multiplier.imag],
        "inverse_log_scale": float(-np.log(abs(multiplier))),
        "inverse_turn_rad": float(-np.angle(multiplier)),
        "radii": [float(r) for r in radii],
        "max_forward_relative_error": forward_errors,
        "exact_forward_error_r_over_abs_mu": [float(r / abs(multiplier)) for r in radii],
        "max_inverse_complex_log_error": inverse_errors,
        "forward_complex_log_bound": coordinate_bounds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    du = np.log(cfg.r_max / cfg.r_min) / (cfg.radial_samples - 1)
    beta, alpha = 9.0 * du, 17.0 * 2.0 * np.pi / cfg.angular_samples
    parameters = [-0.8 + 0.156j, -0.9 + 0.22j, -1.1 + 0.15j, -0.12 + 0.72j]
    rows: list[JSON] = []
    example: dict[str, RealArray] = {}
    for index, c in enumerate(parameters):
        base_raster = raster(c, cfg)
        base = cylinder(base_raster, cfg)
        transformed_raster = raster(c, cfg, beta, alpha)
        transformed = cylinder(transformed_raster, cfg)
        c_changed = c + 0.01
        changed_raster = raster(c_changed, cfg)
        changed = cylinder(changed_raster, cfg)
        cases: dict[str, RealArray] = {
            "known_similarity": transformed,
            "parameter_delta_real_0.002": cylinder(raster(c + 0.002, cfg), cfg),
            "parameter_delta_real_0.01": changed,
            "parameter_delta_imag_0.01": cylinder(raster(c + 0.01j, cfg), cfg),
            "landmark_offset_0.002": cylinder(base_raster, cfg, 0.002 + 0j),
            "landmark_offset_0.01": cylinder(base_raster, cfg, 0.01 + 0j),
            "landmark_offset_0.03": cylinder(base_raster, cfg, 0.03 + 0j),
        }
        high_cfg = Config(pixels=768)
        cases["resolution_384_to_768"] = cylinder(raster(c, high_cfg), high_cfg)
        long_cfg = Config(iterations=480)
        cases["escape_cap_240_to_480"] = cylinder(raster(c, long_cfg), long_cfg)
        # Move the radial window inward on the identical image. Alignment
        # compares only common physical samples; full-window statistics need
        # not remain unchanged because the observed annulus has changed.
        crop_factor = float(np.exp(-6.0 * du))
        crop_cfg = replace(cfg, r_min=cfg.r_min * crop_factor, r_max=cfg.r_max * crop_factor)
        cases["radial_window_inward_6_samples"] = cylinder(base_raster, crop_cfg)
        comparisons: dict[str, JSON] = {}
        for name, field in cases.items():
            fitted = match(base, field, cfg)
            if name == "known_similarity":
                assert (fitted.selected_radial_index, fitted.selected_angular_index) == (9, 17)
            if name == "radial_window_inward_6_samples":
                assert (fitted.selected_radial_index, fitted.selected_angular_index) == (6, 0)
                assert fitted.registered_standardized_rmse < 1e-12
            metrics: dict[str, JSON] = asdict(fitted)
            metrics["full_window_normalized_power_relative_l2"] = full_window_power_distance(base, field)
            comparisons[name] = metrics
        multiplier = marked_multiplier(c)
        rows.append({"c": [c.real, c.imag], "multiplier": [multiplier.real, multiplier.imag],
                     "raster_nonescaped_fraction": float(np.mean(base_raster == 1.0)),
                     "comparisons": comparisons})
        if index == 0:
            example = {"raster": base_raster, "similarity": transformed_raster,
                       "changed": changed_raster, "cylinder": base,
                       "landmark": cases["landmark_offset_0.01"]}
    # Coordinate sensitivity bound, not a bound on fractal image intensity.
    r = np.geomspace(0.012, 0.6, 40)
    delta = 0.01
    angles = 2.0 * np.pi * np.arange(512) / 512
    error = np.max(np.abs(np.log(1.0 - delta / (r[:, None] * np.exp(1j * angles)))), axis=1)
    error_bound = -np.log1p(-delta / r)
    assert bool(np.all(error <= error_bound + 5e-15))
    local = local_return(parameters[0])
    results: dict[str, JSON] = {
        "scope": "independent offline coordinate and image diagnostics; no runtime or human validation",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "config": asdict(cfg),
        "known_similarity": {"log_scale": float(beta), "scale": float(np.exp(beta)),
                             "rotation_rad": float(alpha), "log_radius_samples": 9,
                             "angle_samples": 17},
        "comparison_contract": {
            "support": "same radial core [12:116] and all 256 angles for every candidate",
            "angular_boundary": "circular", "radial_boundary": "never wraps",
            "annulus_measure": "uniform d(log r) d(theta), not Cartesian pixel area",
            "registration": "best standardized correlation over 25 radial and 256 angular integer shifts",
            "meaning": "oracle within-modality fit; no held-out registration or perceptual score",
            "chart": "raster center follows p(c)=(1-sqrt(1-4c))/2; no Koenigs coordinate",
            "core_fraction_of_radial_samples": float((cfg.radial_samples - 2 * cfg.radial_search) / cfg.radial_samples),
            "power_descriptor": "full-window radial-Hann FFT power; normalized sum; changing annuli changes support",
            "cap_limit": "1-exp(-nu/12) nearly saturates by 240 iterations; cap control is weak by construction",
        },
        "ideal_character_law": ideal_characters(),
        "julia_cases": rows, "local_inverse_return": local,
        "self_checks": {
            "ideal_character_phase_and_power_errors_below_1e_12": True,
            "known_similarity_shift_recovered_in_all_four_cases": True,
            "forward_relative_identity_absolute_tolerance_5e_15": True,
            "landmark_log_error_bound_absolute_tolerance_5e_15": True,
        },
        "landmark_coordinate_error": {
            "offset": delta, "radii": [float(x) for x in r],
            "max_abs_complex_log_error": [float(x) for x in error],
            "upper_bound_minus_log_one_minus_delta_over_r": [float(x) for x in error_bound],
            "scope": "coordinate error only; image-value error has no such fractal-uniform bound",
        },
    }
    (args.out / "logpolar-results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13.3, 8.0), layout="constrained")
    for ax, key, title in [(axes[0, 0], "raster", "Reference Julia field"),
                           (axes[0, 1], "similarity", "Known scale + rotation"),
                           (axes[0, 2], "changed", "Parameter changed: c + 0.01")]:
        ax.imshow(example[key], origin="lower", cmap="gray", extent=[-0.66, 0.66, -0.66, 0.66], vmin=0.0, vmax=1.0)
        ax.plot(0, 0, "+", color="tab:red", ms=9)
        ax.set(title=title, xlabel="Re(z − p)", ylabel="Im(z − p)")
    axes[1, 0].imshow(example["cylinder"], origin="lower", aspect="auto", cmap="gray",
                      extent=[0, 360, np.log(cfg.r_min), np.log(cfg.r_max)], vmin=0, vmax=1)
    axes[1, 0].set(title="Finite log-polar annulus", xlabel="Angle (degrees)", ylabel="ln radius")
    names = ["known_similarity", "parameter_delta_real_0.01", "landmark_offset_0.01",
             "resolution_384_to_768", "radial_window_inward_6_samples"]
    labels = ["Similarity", "Δc = .01", "Center +.01", "Resolution", "Radial crop"]
    raw: list[list[float]] = []
    registered: list[list[float]] = []
    # Recompute the small summary from rows using a typed extraction from JSON.
    for name in names:
        raw_values: list[float] = []
        registered_values: list[float] = []
        for row in rows:
            assert isinstance(row, dict)
            comparisons = row["comparisons"]
            assert isinstance(comparisons, dict)
            item = comparisons[name]
            assert isinstance(item, dict)
            raw_value, registered_value = item["raw_standardized_rmse"], item["registered_standardized_rmse"]
            assert isinstance(raw_value, float) and isinstance(registered_value, float)
            raw_values.append(raw_value)
            registered_values.append(registered_value)
        raw.append(raw_values)
        registered.append(registered_values)
    x = np.arange(len(names))
    for values, offset, label, color in [(raw, -0.16, "Unregistered", "#e69f00"),
                                         (registered, 0.16, "Registered", "#0072b2")]:
        median = np.median(values, axis=1)
        axes[1, 1].bar(x + offset, median, 0.31, label=label, color=color)
        axes[1, 1].vlines(x + offset, np.min(values, axis=1), np.max(values, axis=1), color="black", lw=1)
    axes[1, 1].set_xticks(x, labels, rotation=30, ha="right")
    axes[1, 1].set(title="Four parameters: median and range", ylabel="Standardized field RMSE")
    axes[1, 1].legend(fontsize=8)
    local_r = np.asarray(local["radii"], dtype=np.float64)
    axes[1, 2].loglog(local_r, np.asarray(local["max_forward_relative_error"], dtype=np.float64),
                      label="Forward linearization error")
    axes[1, 2].loglog(local_r, np.asarray(local["max_inverse_complex_log_error"], dtype=np.float64),
                      label="Inverse log-coordinate error")
    axes[1, 2].set(title="Return translation is locally approximate", xlabel="Radius from marked fixed point", ylabel="Maximum error (512 angles)")
    axes[1, 2].legend(fontsize=8)
    fig.suptitle("Log-polar structure: useful similarity coordinates, sensitive finite observations")
    fig.savefig(args.out / "logpolar-diagnostics.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
