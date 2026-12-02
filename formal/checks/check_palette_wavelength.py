"""Issue #315: isolated exact-formula diagnostics, not a production shader port.

Run from the repository root with its Python environment:
    .venv/bin/python formal/checks/check_palette_wavelength.py

Requires Pillow 12.1.0 from formal/checks/requirements.txt for the comparison
panel. Default outputs are formal/checks/palette-wavelength-results.json and
docs/research/assets/palette-wavelength/comparison.png. Use --output and
--image to put a repeat run elsewhere without replacing the committed evidence.
All orbit/color arithmetic is Python binary64. The bailout-seam calculation
uses Decimal at 70 digits. No GPU, lighting, antialiasing, perceptual judgments,
or floating-point certification is supplied. No runtime module imports this.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from decimal import Decimal, localcontext
from pathlib import Path
from typing import TypeAlias

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs/research/assets/palette-wavelength"
OUTPUT = ROOT / "formal/checks/palette-wavelength-results.json"
SOURCE_COMMIT = "6798be8b35dbbf9a0a9148c72a6c455b0ed48a31"
WIDTH, HEIGHT = 240, 180
CAP = 500
RADIUS = 100_000.0
OFFSETS = (0.0, 0.15, 0.25)
LIPSCHITZ = math.pi * math.sqrt(2.0)
Color: TypeAlias = tuple[float, float, float]
Json: TypeAlias = (
    None | bool | int | float | str | list["Json"] | dict[str, "Json"]
)


@dataclass(frozen=True)
class Fixture:
    name: str
    c: complex
    width: float


FIXTURES = (
    Fixture("default seed", complex(-0.7269, 0.1889), 3.2),
    Fixture("Lateralus seed, new fixed view", complex(-0.745, 0.113), 3.2),
    Fixture("fast-escape comparison", complex(0.3, 0.6), 3.2),
)


def palette(q: float) -> Color:
    """The shader's unaccented, full-saturation sine palette, before lighting."""
    return (
        0.5 + 0.5 * math.sin(math.tau * (q + OFFSETS[0])),
        0.5 + 0.5 * math.sin(math.tau * (q + OFFSETS[1])),
        0.5 + 0.5 * math.sin(math.tau * (q + OFFSETS[2])),
    )


def slope_squared(q: float) -> float:
    return math.pi**2 * math.fsum(
        math.cos(math.tau * (q + d)) ** 2 for d in OFFSETS
    )


def metric(record: dict[str, Json], key: str) -> float:
    value = record[key]
    assert isinstance(value, (int, float))
    return float(value)


def norm(v: Color) -> float:
    return math.sqrt(math.fsum(x * x for x in v))


def difference(x: Color, y: Color) -> Color:
    return x[0] - y[0], x[1] - y[1], x[2] - y[2]


def smooth_count(z: complex, c: complex, cap: int = CAP) -> float | None:
    """Literal isolated scalar formula from shader lines 269--297.

    Return None for unresolved samples; that is not a membership decision.
    Python complex arithmetic does not reproduce GPU arithmetic.
    """
    for i in range(min(cap, 1024)):
        z = z * z + c
        if z.real * z.real + z.imag * z.imag > RADIUS * RADIUS:
            log_ratio = math.log(abs(z)) / math.log(RADIUS)
            return i + 1.0 - math.log2(max(log_ratio, 1e-30))
    return None


def field(fixture: Fixture) -> list[float | None]:
    values: list[float | None] = []
    for row in range(HEIGHT):
        y = (HEIGHT / 2 - row - 0.5) * fixture.width / WIDTH
        for col in range(WIDTH):
            x = (col + 0.5 - WIDTH / 2) * fixture.width / WIDTH
            n = smooth_count(complex(x, y), fixture.c)
            # The shader also masks escaped samples with nonpositive n. These
            # fixtures have none: fail explicitly instead of counting such a
            # sample as cap-unresolved or implying that it is inside the set.
            assert n is None or n > 0, "Fixture has a nonpositive escaped smooth count"
            values.append(math.sqrt(n) if n is not None else None)
    return values


def weighted_statistics(
    values: list[float], weights: list[float], wavelength: float, phase: float
) -> dict[str, Json]:
    """Use the actual weighted value distribution, with no uniformity premise."""
    assert len(values) == len(weights) and values
    assert all(w >= 0 for w in weights)
    total = math.fsum(weights)
    assert total > 0
    normalized = [w / total for w in weights]
    colors = [palette(u / wavelength + phase) for u in values]
    mean: Color = (
        math.fsum(w * color[0] for w, color in zip(normalized, colors)),
        math.fsum(w * color[1] for w, color in zip(normalized, colors)),
        math.fsum(w * color[2] for w, color in zip(normalized, colors)),
    )
    first = complex(
        math.fsum(w * math.cos(math.tau * u / wavelength) for w, u in zip(normalized, values)),
        math.fsum(w * math.sin(math.tau * u / wavelength) for w, u in zip(normalized, values)),
    )
    second = complex(
        math.fsum(w * math.cos(2 * math.tau * u / wavelength) for w, u in zip(normalized, values)),
        math.fsum(w * math.sin(2 * math.tau * u / wavelength) for w, u in zip(normalized, values)),
    )
    predicted_mean: list[float] = []
    predicted_variance = 0.0
    for d in OFFSETS:
        angle = math.tau * (phase + d)
        e1 = complex(math.cos(angle), math.sin(angle))
        e2 = complex(math.cos(2 * angle), math.sin(2 * angle))
        sin_mean = (e1 * first).imag
        channel_mean = 0.5 + 0.5 * sin_mean
        predicted_mean.append(channel_mean)
        second_moment = 0.375 + 0.5 * sin_mean - 0.125 * (e2 * second).real
        predicted_variance += second_moment - channel_mean**2
    variance = math.fsum(w * norm(difference(color, mean)) ** 2 for w, color in zip(normalized, colors))
    mean_u = math.fsum(w * u for w, u in zip(normalized, values))
    variance_u = math.fsum(w * (u - mean_u)**2 for w, u in zip(normalized, values))
    bound = LIPSCHITZ**2 * variance_u / wavelength**2
    assert max(abs(a - b) for a, b in zip(mean, predicted_mean)) < 2e-13
    assert abs(variance - predicted_variance) < 2e-13
    assert variance <= bound + 2e-13
    return {
        "mean_rgb": list(mean),
        "rgb_variance_sum": variance,
        "weighted_scalar_variance": variance_u,
        "rgb_variance_lipschitz_bound": bound,
        "first_harmonic": [first.real, first.imag],
        "second_harmonic": [second.real, second.imag],
        "circular_concentration": abs(first),
        "mean_rgb_harmonic_identity_max_error": max(abs(a - b) for a, b in zip(mean, predicted_mean)),
        "variance_harmonic_identity_error": abs(variance - predicted_variance),
    }


def diagnostic_checks() -> dict[str, Json]:
    lam = math.sqrt(32.0)
    assert math.isclose(math.sqrt(288.0) / lam, 3.0, rel_tol=1e-15)
    # A generic single-channel periodic palette need not flatten pointwise.
    scalar_old = math.tau * math.cos(math.tau / 4)
    scalar_new = math.tau / 3 * math.cos(math.tau / 12)
    assert abs(scalar_old) < 1e-14 and scalar_new > 1.8
    # The literal RGB palette is stronger: its first and third slopes are
    # quadrature. The sum of their squares is pi^2 for every phase.
    identity_error = max(
        abs(slope_squared(k / 1000) - math.pi**2 * (1 + math.cos(math.tau * (k / 1000 + 0.15))**2))
        for k in range(1001)
    )
    assert identity_error < 3e-14
    ratios = [math.sqrt(slope_squared(u / (3 * lam)) / slope_squared(u / lam)) / 3
              for u in (i / 100 for i in range(10001))]
    assert min(ratios) >= 1 / (3 * math.sqrt(2)) - 1e-14
    assert max(ratios) <= math.sqrt(2) / 3 + 1e-14
    # Smaller wavelength changes can increase even this particular RGB slope.
    small_ratios = [math.sqrt(slope_squared(u / math.sqrt(40)) / slope_squared(u / lam))
                    * lam / math.sqrt(40) for u in (i / 100 for i in range(10001))]
    assert max(small_ratios) > 1.2
    # Endpoint colors/coherence are not monotone: initially both samples are
    # exactly a cycle apart, but after stretching they are one third apart.
    two_points = [lam, 2 * lam]
    two_old = weighted_statistics(two_points, [1.0, 1.0], lam, 0.0)
    two_new = weighted_statistics(two_points, [1.0, 1.0], 3 * lam, 0.0)
    assert metric(two_old, "rgb_variance_sum") < 1e-28
    assert metric(two_new, "rgb_variance_sum") > 0.18
    assert abs(metric(two_new, "circular_concentration") - 0.5) < 1e-14
    weighted = weighted_statistics([0, 0.25, 0.5, 0.75], [7, 1, 1, 1], 1.0, 0.17)
    uniform = weighted_statistics([0, 0.25, 0.5, 0.75], [1, 1, 1, 1], 1.0, 0.17)
    assert abs(metric(weighted, "circular_concentration") - 0.6) < 1e-14
    assert metric(uniform, "circular_concentration") < 1e-14
    # Exact adjacent-branch discrepancy at z_n=R, c=1. The next branch
    # uses z_(n+1)=R^2+1, not R^2; finite smoothing is not exact gluing.
    with localcontext() as context:
        context.prec = 70
        radius, one, two = Decimal(100000), Decimal(1), Decimal(2)
        jump = one - (((radius**2 + one).ln() / radius.ln()).ln() / two.ln())
        assert Decimal("-6.3e-12") < jump < Decimal("-6.2e-12")
        adjacent_branch_jump = str(jump)
    # Same shader palette, full saturation, step=0, accent=1, harmony=0,
    # hue=0.5, brightness=0.5 (identity overlay). At t=1^- the amplitude
    # factor is 1.25; at t=0 it is 1. All channels are below clipping here.
    base_at_wrap = palette(0.5)
    accent_wrap_jump = norm((0.25 * base_at_wrap[0], 0.25 * base_at_wrap[1], 0.25 * base_at_wrap[2]))
    assert accent_wrap_jump > 0.12
    bounded_values = [0.0, 0.5, 1.0, 3.0, 7.0]
    convergence: list[Json] = []
    for wavelength in (1.0, 10.0, 100.0, 1000.0):
        deviation = max(norm(difference(palette(u / wavelength + 0.17), palette(0.17)))
                        for u in bounded_values)
        envelope = LIPSCHITZ * max(bounded_values) / wavelength
        assert deviation <= envelope + 1e-14
        convergence.append({"wavelength": wavelength, "max_rgb_deviation_from_phase_color": deviation,
                            "bounded_field_envelope": envelope})
    return {
        "wavelength_ratio_32_to_288": math.sqrt(288.0) / lam,
        "unwrapped_spatial_derivative_ratio_32_to_288": lam / math.sqrt(288.0),
        "generic_scalar_palette_counterexample": {
            "palette": "sin(2*pi*q), u(x)=x, x=1/4, phase=0",
            "lambda1_derivative": scalar_old, "lambda3_derivative": scalar_new,
        },
        "literal_rgb_palette_slope": {
            "identity": "||P'(q)||^2 = pi^2 * (1 + cos(2*pi*(q+0.15))^2)",
            "sampled_identity_max_error": identity_error,
            "lambda_tripling_ratio_theoretical_bounds": [1 / (3 * math.sqrt(2)), math.sqrt(2) / 3],
            "lambda_tripling_ratio_sampled_range": [min(ratios), max(ratios)],
            "N32_to_N40_sampled_max_slope_ratio": max(small_ratios),
            "scope": "Unaccented, unquantized, unlit RGB before saturation; same differentiable scalar field.",
        },
        "nonmonotone_sampled_coherence": {"u_values": two_points, "N32": two_old, "N288": two_new},
        "nonuniform_distribution": {"u_values": [0, 0.25, 0.5, 0.75], "weights": [7, 1, 1, 1],
                                    "actual_weighted": weighted, "incorrect_uniform_substitute": uniform},
        "finite_bailout_branch_seam": {
            "R": RADIUS, "c": 1, "boundary_value": "z_n=R (positive real)",
            "formula": "1 - log2(log(R^2+c)/log(R))", "decimal_precision": 70,
            "next_branch_minus_current_branch_limit": adjacent_branch_jump,
            "meaning": "Nonzero mismatch between adjacent ideal finite-bailout formulas at a radius threshold; not a global discontinuity theorem or GPU measurement.",
        },
        "accent_fract_seam": {"accent": 1, "harmony_phase": 0, "hue": 0.5,
                              "saturation": 1, "step": 0, "brightness": 0.5,
                              "limit_rgb_jump_norm": accent_wrap_jump},
        "bounded_field_collapse": convergence,
    }


def render_case(values: list[float | None], ncycle: float, phase: float) -> tuple[Image.Image, dict[str, Json]]:
    wavelength = math.sqrt(ncycle)
    colors = [palette(u / wavelength + phase) if u is not None else (0.0, 0.0, 0.0) for u in values]
    pixels = bytes(round(255 * min(1.0, max(0.0, channel))) for color in colors for channel in color)
    image = Image.frombytes("RGB", (WIDTH, HEIGHT), pixels)
    resolved = [u for u in values if u is not None]
    statistics_out = weighted_statistics(resolved, [1.0] * len(resolved), wavelength, phase)
    edge_squared: list[float] = []
    edge_bounds: list[float] = []
    for row in range(HEIGHT):
        for col in range(WIDTH):
            i = row * WIDTH + col
            for j in ((i + 1,) if col + 1 < WIDTH else ()) + ((i + WIDTH,) if row + 1 < HEIGHT else ()):
                ui, uj = values[i], values[j]
                if ui is None or uj is None:
                    continue
                squared = norm(difference(colors[i], colors[j]))**2
                bound = (LIPSCHITZ * abs(ui - uj) / wavelength)**2
                assert squared <= bound + 1e-12
                edge_squared.append(squared)
                edge_bounds.append(bound)
    statistics_out.update({
        "N": ncycle, "wavelength": wavelength, "phase": phase,
        "resolved_neighbor_edge_count": len(edge_squared),
        "resolved_neighbor_rgb_rms_difference": math.sqrt(statistics.fmean(edge_squared)),
        "resolved_neighbor_lipschitz_rms_envelope": math.sqrt(statistics.fmean(edge_bounds)),
        "unwrapped_full_range_cycles": (max(resolved) - min(resolved)) / wavelength,
    })
    return image, statistics_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="JSON result path")
    parser.add_argument("--image", type=Path, default=ASSETS / "comparison.png", help="PNG panel path")
    options = parser.parse_args()
    output_path = Path(options.output)
    image_path = Path(options.image)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=14)
    small = ImageFont.load_default(size=12)
    panel = Image.new("RGB", (4 * (WIDTH + 12) + 12, 3 * (HEIGHT + 74) + 110), "#111827")
    draw = ImageDraw.Draw(panel)
    draw.text((12, 12), "Palette wavelength on frozen finite Julia fields", font=ImageFont.load_default(size=23), fill="white")
    draw.text((12, 43), "Isolated sine RGB, binary64, R=100000, cap=500. No accent, steps, lighting or AA.", font=font, fill="#cbd5e1")
    draw.text((12, 64), "Black = unresolved within cap. These are new fixtures, not a reconstruction of the approved rehearsal.", font=font, fill="#cbd5e1")
    rows: list[Json] = []
    for row, fixture in enumerate(FIXTURES):
        values = field(fixture)
        resolved = [u for u in values if u is not None]
        anchor = statistics.median(resolved)
        phase_anchored = anchor / math.sqrt(32) - anchor / math.sqrt(288)
        cases = [(32.0, 0.0, "N=32; phase=0"),
                 (288.0, 0.0, "N=288; phase=0"),
                 (288.0, phase_anchored, "N=288; median color anchored"),
                 (8192.0, 0.0, "N=8192; phase=0")]
        results: list[Json] = []
        y = 98 + row * (HEIGHT + 74)
        draw.text((12, y), f"{fixture.name}: c={fixture.c.real:+.4f}{fixture.c.imag:+.4f}i; width={fixture.width:g}", font=font, fill="white")
        for col, (ncycle, phase, label) in enumerate(cases):
            image, statistics_out = render_case(values, ncycle, phase)
            x = 12 + col * (WIDTH + 12)
            draw.text((x, y + 22), label, font=small, fill="#dbeafe")
            panel.paste(image, (x, y + 42))
            draw.text((x, y + 45 + HEIGHT),
                      f"RGB var {metric(statistics_out, 'rgb_variance_sum'):.5f}; |S1| {metric(statistics_out, 'circular_concentration'):.4f}",
                      font=small, fill="#cbd5e1")
            results.append(statistics_out)
        assert norm(difference(palette(anchor / math.sqrt(32)), palette(anchor / math.sqrt(288) + phase_anchored))) < 1e-14
        rows.append({
            "name": fixture.name, "c": [fixture.c.real, fixture.c.imag],
            "center": [0, 0], "horizontal_width": fixture.width,
            "dimensions": [WIDTH, HEIGHT], "resolved_pixels": len(resolved),
            "unresolved_fraction": 1 - len(resolved) / len(values),
            "nonpositive_escaped_count": 0,
            "nonpositive_escaped_count_checked": True,
            "sqrt_count_range": [min(resolved), max(resolved)],
            "median_sqrt_count_anchor": anchor, "cases": results,
        })
    panel.save(image_path, optimize=True)
    shader = ROOT / "shared/shaders/julia.frag"
    output: dict[str, Json] = {
        "issue": 315, "source_commit": SOURCE_COMMIT,
        "shader_path": "shared/shaders/julia.frag",
        "shader_sha256": hashlib.sha256(shader.read_bytes()).hexdigest(),
        "scalar_field_protocol": {
            "recurrence": "z_(n+1)=z_n^2+c; z_0 is the pixel-center coordinate",
            "escape_test": "|z_(i+1)|^2 > 1e10, checked after the update",
            "escape_radius": RADIUS,
            "iteration_cap": CAP,
            "shader_hard_cap": 1024,
            "smooth_count": "i+1-log2(log(|z_(i+1)|)/log(R)); i starts at zero",
            "scalar_palette_input": "sqrt(smooth_count) for positive, resolved samples",
            "sampling": "one midpoint sample per pixel; no antialiasing",
            "arithmetic": "Python complex/float binary64; libm transcendental functions",
            "palette_rgb_offsets": list(OFFSETS),
            "saturation": 1,
            "accent": 0,
            "steps": 0,
            "lighting": "omitted",
        },
        "source_formula_locations": {
            "radius_squared": "58", "sine_palette": "206-210", "finite_iteration_and_smoothing": "269-297",
            "unresolved_black": "350,391-392", "cycle_clamp_and_fract": "394-397",
            "step_quantization": "399-404", "phase_and_time_drift": "406-409",
            "nonperiodic_accent": "411-414", "saturation": "416-417", "lighting_overlay": "465-514",
        },
        "trust_boundary": [
            "Exact-formula diagnostics with sampled binary64 arithmetic, not a verified GPU implementation.",
            "The palette-only comparison reuses the current scalar formula and sine offsets; every other shader effect is omitted.",
            "Finite nonescape is unresolved, not evidence of connectedness or Julia membership.",
            "The Lateralus label identifies a recorded seed only. No claim to recover its human cue, camera, phase or image.",
            "RGB variance, edge differences and harmonic concentration are diagnostics, not validated measures of perception.",
            "Mean/variance/harmonic formulas use the actual sampled distribution and arbitrary nonnegative normalized weights.",
        ],
        "synthetic_and_analytic_checks": diagnostic_checks(),
        "sampled_julia_fields": rows,
        "comparison_asset": "docs/research/assets/palette-wavelength/comparison.png",
        "reproduction": {
            "command": ".venv/bin/python formal/checks/check_palette_wavelength.py",
            "image_dependency": "pillow==12.1.0 (formal/checks/requirements.txt)",
            "alternate_output_options": "--output PATH --image PATH",
        },
    }
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {output_path} and {image_path}")
    for row in rows:
        assert isinstance(row, dict)
        print(row["name"], "unresolved fraction", row["unresolved_fraction"])


if __name__ == "__main__":
    main()
