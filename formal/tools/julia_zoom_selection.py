#!/usr/bin/env python3
"""Offline #310 return/window selection and sampled-motion experiment.

This is a research policy, not runtime authority. Optional dependencies are
NumPy, Pillow, and mpmath. The direct Julia renderer is reused without changing
its palette, recurrence or cap semantics. No approximate return map renders a
pixel in this experiment.

Run from the repository root:
    python formal/tools/julia_zoom_selection.py

The binary64 selector estimates the proved scalar majorant. Independent interval
checks validate accepted sample windows and critical escape, but do not certify
continuous parameter segments, IEEE operation correspondence, visual quality,
or the full policy in Lean. Policy thresholds are exploratory design choices.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Literal, TypeAlias

from mpmath import iv, mp
from mpmath.ctx_iv import ivmpc
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from reproduce_julia_critical_zoom import colorize, escape_samples

C0 = complex(-0.743643887037151, 0.131825904205330)
ROOT = Path(__file__).resolve().parents[2]
FloatArray = NDArray[np.float64]
ByteArray = NDArray[np.uint8]
JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


@dataclass(frozen=True)
class Policy:
    max_return: int = 128
    escape_cap: int = 4096
    error_tolerance: float = 0.05
    entry_error_fraction: float = 0.9
    normalized_long_side: float = 3.0
    min_coefficient: float = 2.0
    max_effective_parameter: float = 2.0
    min_normalized_radius: float = 0.5
    retain_effective_parameter_factor: float = 1.1
    retain_minimum_factor: float = 0.9
    challenger_width_factor: float = 1.2
    max_log_width_step: float = 0.08
    fallback_width: float = 3.2
    occupancy_delay: int = 256
    occupancy_target: float = 0.5
    occupancy_grid_size: int = 25
    render_cap: int = 10000


@dataclass(frozen=True)
class Candidate:
    n: int
    width: float
    hold_width: float
    abs_a: float
    abs_b: float
    effective_real: float
    effective_imag: float
    rotation: float
    eta: float
    normalized_radius: float
    effective_escape_step: int | None


@dataclass(frozen=True)
class EscapeCheck:
    status: Literal["escaped", "unresolved"]
    step: int | None
    precision_digits: int


@dataclass(frozen=True)
class View:
    n: int | None
    width: float
    orientation: float
    status: str
    eta: float | None
    hard_clamp: bool = False


def critical_orbit(c: complex, max_return: int) -> tuple[list[complex], list[complex]]:
    """Index N is exactly the N-th iterate, with a_0=0 only as a sentinel."""
    a, b = c, complex(1)
    aa, bb = [0j, a], [0j, b]
    for _ in range(2, max_return + 2):
        a, b = a * a + c, 2 * a * b
        aa.append(a)
        bb.append(b)
        if abs(a) > max(2, abs(c)):
            break
    return aa, bb


def eta_estimate(aa: list[complex], bb: list[complex], n: int, radius: float) -> float:
    """Binary64 estimate of the exact-real recurrence; overflow means unavailable."""
    m, r2 = 0.0, radius * radius
    r4 = r2 * r2
    for k in range(1, n):
        q = abs(bb[k])
        m = q * q + 2 * abs(aa[k]) * m + 2 * q * r2 * m + r4 * m * m
        if not math.isfinite(m):
            return math.inf
    return r2 * m / abs(bb[n]) if bb[n] else math.inf


def max_radius(aa: list[complex], bb: list[complex], n: int, ceiling: float,
               tolerance: float) -> float:
    """Monotone bisection, with a finite iteration budget and a known safe zero."""
    if eta_estimate(aa, bb, n, ceiling) <= tolerance:
        return ceiling
    lo, hi = 0.0, ceiling
    for _ in range(48):
        mid = (lo + hi) / 2
        if eta_estimate(aa, bb, n, mid) <= tolerance:
            lo = mid
        else:
            hi = mid
    return lo


def candidates(c: complex, policy: Policy, retain_n: int | None = None) -> list[Candidate]:
    aa, bb = critical_orbit(c, policy.max_return)
    result: list[Candidate] = []
    for n in range(2, len(aa) - 1):
        a, b = aa[n], bb[n]
        q, effective = abs(b), a * b
        retain = n == retain_n
        min_q = policy.min_coefficient * (policy.retain_minimum_factor if retain else 1)
        max_eff = policy.max_effective_parameter * (
            policy.retain_effective_parameter_factor if retain else 1)
        min_radius = policy.min_normalized_radius * (
            policy.retain_minimum_factor if retain else 1)
        if not (abs(a) <= abs(aa[n - 1]) and abs(a) < abs(aa[n + 1])):
            continue
        if q < min_q or abs(effective) > max_eff:
            continue
        target = 5 * policy.normalized_long_side / (8 * q)
        radius = max_radius(aa, bb, n, target,
                            policy.error_tolerance * policy.entry_error_fraction)
        # Leave a strict numerical margin for the independent interval check.
        hold_radius = max_radius(aa, bb, n, target, policy.error_tolerance * 0.999)
        if q * radius < min_radius:
            continue
        result.append(Candidate(
            n=n, width=8 * radius / 5, hold_width=8 * hold_radius / 5,
            abs_a=abs(a), abs_b=q,
            effective_real=effective.real, effective_imag=effective.imag,
            rotation=math.atan2(b.imag, b.real),
            eta=eta_estimate(aa, bb, n, radius), normalized_radius=q * radius,
            effective_escape_step=point_escape(effective, policy.max_return),
        ))
    return sorted(result, key=lambda item: (-item.width, item.n))


def point_escape(c: complex, cap: int) -> int | None:
    radius = max(2.0, abs(c))
    z = 0j
    for n in range(1, cap + 1):
        z = z * z + c
        if abs(z) > radius:
            return n
    return None


def interval_complex(c: complex) -> ivmpc:
    """Construct the exact binary64 parameter as rational dyadic intervals."""
    rn, rd = c.real.as_integer_ratio()
    inn, ind = c.imag.as_integer_ratio()
    return iv.mpc(iv.mpf(rn) / rd, iv.mpf(inn) / ind)


def interval_escape(c: complex, cap: int) -> EscapeCheck:
    # Screening avoids spending interval work on visibly unresolved examples.
    if point_escape(c, cap) is None:
        return EscapeCheck("unresolved", None, 0)
    for precision in (128, 512, 1024):
        iv.dps = precision
        ci, z = interval_complex(c), iv.mpc(0)
        radius = max(2, math.ceil(abs(c)))
        if (abs(ci) <= radius) is not True:
            continue
        for n in range(1, cap + 1):
            z = z * z + ci
            if (abs(z) > radius) is True:
                return EscapeCheck("escaped", n, precision)
            if (abs(z) < radius) is not True:
                break
    return EscapeCheck("unresolved", None, 1024)


def interval_window(c: complex, n: int, width: float, tolerance: float) -> bool:
    iv.dps = 96
    ci = interval_complex(c)
    wn, wd = width.as_integer_ratio()
    radius = (iv.mpf(wn) / wd) * 5 / 8
    a, b, m = ci, iv.mpc(1), iv.mpf(0)
    for _ in range(1, n):
        m = abs(b)**2 + 2 * abs(a) * m + 2 * abs(b) * radius**2 * m + radius**4 * m**2
        a, b = a * a + ci, 2 * a * b
    return (radius**2 * m / abs(b) < iv.mpf(str(tolerance))) is True


def direct_view(c: complex, width: float, nx: int, ny: int,
                cap: int) -> tuple[FloatArray, ByteArray]:
    real = width * ((np.arange(nx) + 0.5) / nx - 0.5)
    imag = width * ((ny / 2 - np.arange(ny) - 0.5) / nx)
    xx = np.broadcast_to(real, (ny, nx)).copy()
    yy = np.broadcast_to(imag[:, None], (ny, nx)).copy()
    mu = escape_samples(xx, yy, np.full_like(xx, c.real), np.full_like(yy, c.imag), cap)
    pixels = np.rint(np.clip(colorize(mu, cap, 1000), 0, 255)).astype(np.uint8)
    return mu, pixels


def image_metrics(mu: FloatArray, policy: Policy) -> dict[str, float]:
    log_field = np.log1p(mu)
    return {
        "delay_occupancy": float(np.mean(mu >= policy.occupancy_delay)),
        "unresolved_fraction": float(np.mean(mu >= policy.render_cap)),
        "log_escape_standard_deviation": float(np.std(log_field)),
        "mean_neighbor_log_escape_difference": float((
            np.mean(np.abs(np.diff(log_field, axis=0))) +
            np.mean(np.abs(np.diff(log_field, axis=1)))) / 2),
    }


def occupancy_choice(c: complex, policy: Policy) -> tuple[float, dict[str, float]]:
    # Occupancy is not monotone in width. Evaluate every predeclared log-grid view.
    rows: list[tuple[float, dict[str, float]]] = []
    for width in np.geomspace(policy.fallback_width, 1e-4, policy.occupancy_grid_size):
        mu, _ = direct_view(c, float(width), 64, 48, policy.render_cap)
        rows.append((float(width), image_metrics(mu, policy)))
    return min(rows, key=lambda row: (abs(row[1]["delay_occupancy"] - policy.occupancy_target),
                                     -row[0]))


def closest_return(c: complex, policy: Policy) -> View:
    """Deliberately naive baseline: proximity, no residual/framing acceptance."""
    aa, bb = critical_orbit(c, policy.max_return)
    indices = [n for n in range(2, len(aa) - 1)
               if abs(aa[n]) <= abs(aa[n - 1]) and abs(aa[n]) < abs(aa[n + 1])
               and abs(bb[n]) >= policy.min_coefficient]
    if not indices:
        return View(None, policy.fallback_width, 0, "no_return", None)
    n = min(indices, key=lambda index: (abs(aa[index]), index))
    width = policy.normalized_long_side / abs(bb[n])
    return View(n, width, -math.atan2(bb[n].imag, bb[n].real), "naive",
                eta_estimate(aa, bb, n, 5 * width / 8))


def unwrap_angle(value: float, previous: float) -> float:
    return previous + math.remainder(value - previous, 2 * math.pi)


def select_raw(c: complex, check: EscapeCheck, policy: Policy) -> View:
    if check.status != "escaped":
        return View(None, policy.fallback_width, 0, "escape_unresolved", None)
    available = candidates(c, policy)
    if not available:
        return View(None, policy.fallback_width, 0, "no_useful_return", None)
    best = available[0]
    return View(best.n, best.width, -best.rotation, "selected", best.eta)


def select_hysteretic(c: complex, check: EscapeCheck, policy: Policy,
                      previous: View | None) -> View:
    if check.status != "escaped":
        return View(None, policy.fallback_width, 0, "escape_unresolved", None,
                    previous is not None and previous.n is not None)
    ordinary = candidates(c, policy)
    incumbent = None if previous is None else next(
        (item for item in candidates(c, policy, previous.n) if item.n == previous.n), None)
    if incumbent is None and not ordinary:
        return View(None, policy.fallback_width, 0, "no_useful_return", None,
                    previous is not None and previous.n is not None)
    best = ordinary[0] if ordinary else incumbent
    assert best is not None
    chosen = incumbent if (incumbent is not None and
        best.width < policy.challenger_width_factor * incumbent.width) else best
    orientation = -chosen.rotation
    if previous is None or previous.n is None or incumbent is None:
        return View(chosen.n, chosen.width, orientation, "selected_or_reset", chosen.eta,
                    previous is not None)
    orientation = unwrap_angle(orientation, previous.orientation)
    # Before switching, shrink into the intersection of the two current-c disks.
    # All intermediate widths <= min(hold caps) satisfy both scalar certificates.
    if chosen.n != previous.n and previous.width > min(incumbent.hold_width, chosen.hold_width):
        target = min(incumbent.hold_width, chosen.hold_width)
        width = max(target, previous.width * math.exp(-policy.max_log_width_step))
        width = min(width, incumbent.hold_width)
        aa, bb = critical_orbit(c, policy.max_return)
        eta = eta_estimate(aa, bb, incumbent.n, 5 * width / 8)
        return View(incumbent.n, width, unwrap_angle(-incumbent.rotation, previous.orientation),
                    "shrinking_before_switch", eta,
                    width < previous.width * math.exp(-policy.max_log_width_step) * (1 - 1e-12))
    delta = max(-policy.max_log_width_step, min(policy.max_log_width_step,
                                               math.log(chosen.width / previous.width)))
    unconstrained_width = previous.width * math.exp(delta)
    width = min(unconstrained_width, chosen.hold_width)
    aa, bb = critical_orbit(c, policy.max_return)
    eta = eta_estimate(aa, bb, chosen.n, 5 * width / 8)
    return View(chosen.n, width, orientation, "retained_or_transitioning", eta,
                width < unconstrained_width * (1 - 1e-12))


def finite_json(value: float | None) -> float | None:
    return value if value is None or math.isfinite(value) else None


def view_record(view: View) -> dict[str, int | float | str | bool | None]:
    return {"return": view.n, "width": view.width, "orientation": view.orientation,
            "status": view.status, "eta_estimate": finite_json(view.eta),
            "hard_clamp": view.hard_clamp}


def pane(pixels: ByteArray, lines: list[str], scale: int = 2) -> Image.Image:
    ny, nx = pixels.shape[:2]
    image = Image.new("RGB", (nx * scale, ny * scale + 44), (16, 18, 26))
    image.paste(Image.fromarray(pixels).resize((nx * scale, ny * scale), Image.Resampling.NEAREST), (0, 44))
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(lines[:3]):
        draw.text((7, 3 + 13 * i), line, fill=(232, 235, 245))
    return image


def join_panes(panes: list[Image.Image]) -> Image.Image:
    image = Image.new("RGB", (sum(item.width for item in panes), max(item.height for item in panes)))
    x = 0
    for item in panes:
        image.paste(item, (x, 0))
        x += item.width
    return image


def switch_threshold() -> float:
    lo, hi = -1.47, -1.46
    for _ in range(56):
        x = (lo + hi) / 2
        c = complex(x, 0.002)
        if abs(2 * c * (c * c + c)) > 2:
            lo = x
        else:
            hi = x
    return (lo + hi) / 2


def trace_summary(views: list[View], images: list[ByteArray]) -> dict[str, float | int]:
    log_steps = [abs(math.log(b.width / a.width)) for a, b in zip(views, views[1:])]
    color_steps = [float(np.mean(np.abs(b.astype(float) - a.astype(float))))
                   for a, b in zip(images, images[1:])]
    angle_steps = [abs(math.remainder(b.orientation - a.orientation, 2 * math.pi))
                   for a, b in zip(views, views[1:]) if a.n is not None and b.n is not None]
    halfturn_steps = [abs(math.remainder(b.orientation - a.orientation, math.pi))
                     for a, b in zip(views, views[1:]) if a.n is not None and b.n is not None]
    return {
        "return_index_changes": sum(a.n != b.n for a, b in zip(views, views[1:])),
        "selected_frames": sum(view.n is not None for view in views),
        "hard_clamps": sum(view.hard_clamp for view in views),
        "maximum_absolute_log_width_step": max(log_steps, default=0),
        "maximum_canonical_orientation_step_radians": max(angle_steps, default=0),
        "maximum_halfturn_equivalent_orientation_step_radians": max(halfturn_steps, default=0),
        "mean_adjacent_rgb_absolute_difference": float(np.mean(color_steps)) if color_steps else 0,
        "maximum_adjacent_rgb_absolute_difference": max(color_steps, default=0),
    }


def motion_trace(name: str, parameters: list[complex], policy: Policy,
                 assets: Path, fixed_width: float, make_gif: bool) -> dict[str, JsonValue]:
    raw_views: list[View] = []
    held_views: list[View] = []
    fixed_views: list[View] = []
    raw_images: list[ByteArray] = []
    held_images: list[ByteArray] = []
    fixed_images: list[ByteArray] = []
    frames: list[Image.Image] = []
    records: list[JsonValue] = []
    checks = [interval_escape(c, policy.escape_cap) for c in parameters]
    for i, (c, check) in enumerate(zip(parameters, checks)):
        raw = select_raw(c, check, policy)
        held = select_hysteretic(c, check, policy, held_views[-1] if held_views else None)
        fixed = View(None, fixed_width, 0, "fixed_view_baseline", None)
        raw_views.append(raw)
        held_views.append(held)
        fixed_views.append(fixed)
        panels = []
        windows: dict[str, bool | None] = {}
        metrics: dict[str, dict[str, float]] = {}
        for label, view, collection in (("raw selector", raw, raw_images),
                                        ("hysteresis + width slew", held, held_images),
                                        ("fixed view", fixed, fixed_images)):
            mu, pixels = direct_view(c, view.width, 96, 72, policy.render_cap)
            collection.append(pixels)
            metrics[label] = image_metrics(mu, policy)
            windows[label] = (interval_window(c, view.n, view.width, policy.error_tolerance)
                              if view.n is not None else None)
            display_status = {"selected_or_reset": "start/reset",
                              "retained_or_transitioning": "hold/transition",
                              "shrinking_before_switch": "shrink before switch",
                              "fixed_view_baseline": "fixed baseline",
                              "escape_unresolved": "escape unresolved",
                              "no_useful_return": "fallback"}.get(view.status, view.status)
            panels.append(pane(pixels, [label, f"N={view.n}  width={view.width:.6g}",
                                        f"{i + 1}/{len(parameters)}  {display_status}"]))
        if any(valid is False for valid in windows.values()):
            raise AssertionError(f"Interval window check failed: {name} frame {i}")
        if make_gif:
            frames.append(join_panes(panels))
        records.append({"frame": i, "parameter": [c.real, c.imag], "escape": asdict(check),
                        "raw": view_record(raw), "hysteretic": view_record(held),
                        "interval_window_checks": windows, "image_metrics": metrics})
    if frames:
        frames[0].save(assets / f"{name}.gif", save_all=True, append_images=frames[1:],
                       duration=120, loop=0, optimize=False, disposal=2)
        selected = [0, len(frames) // 4, len(frames) // 2, 3 * len(frames) // 4, len(frames) - 1]
        sheet = Image.new("RGB", (frames[0].width, frames[0].height * len(selected)))
        for row, index in enumerate(selected):
            sheet.paste(frames[index], (0, row * frames[0].height))
        sheet.save(assets / f"{name}-contact-sheet.png")
    return {"name": name, "frame_count": len(parameters),
            "interval_established_escape_frames": sum(check.status == "escaped" for check in checks),
            "raw_summary": trace_summary(raw_views, raw_images),
            "hysteretic_summary": trace_summary(held_views, held_images),
            "fixed_summary": trace_summary(fixed_views, fixed_images), "frames": records}


def fixture_comparison(c: complex, policy: Policy, assets: Path) -> dict[str, JsonValue]:
    check = interval_escape(c, policy.escape_cap)
    chosen = select_raw(c, check, policy)
    nearest = closest_return(c, policy)
    occupancy_width, occupancy_metrics = occupancy_choice(c, policy)
    methods = [("full view", View(None, policy.fallback_width, 0, "baseline", None)),
               ("return + whole-residual bound", chosen),
               ("closest return only", nearest),
               ("sampled delay occupancy", View(None, occupancy_width, 0, "baseline", None))]
    records: dict[str, JsonValue] = {}
    panes = []
    for name, view in methods:
        mu, pixels = direct_view(c, view.width, 160, 120, policy.render_cap)
        records[name] = {**view_record(view), "image_metrics": image_metrics(mu, policy)}
        panes.append(pane(pixels, [name, f"N={view.n}  width={view.width:.6g}",
                                  f"eta={view.eta:.4g}" if view.eta is not None else "no return-map certificate"]))
    top, bottom = join_panes(panes[:2]), join_panes(panes[2:])
    image = Image.new("RGB", (top.width, top.height + bottom.height))
    image.paste(top, (0, 0)); image.paste(bottom, (0, top.height))
    image.save(assets / "fixture-method-comparison.png")
    return {"escape": asdict(check), "candidates": [asdict(item) for item in candidates(c, policy)],
            "methods": records, "occupancy_search_resolution": [64, 48],
            "occupancy_search_metrics": occupancy_metrics}


def fixed_parameter_handoff(policy: Policy) -> dict[str, JsonValue]:
    """A commanded smaller-window handoff, distinct from widest-window selection.

    With c fixed, radial monotonicity covers the continuous interpolating path
    from its endpoint bounds. Parameter motion would require new certificates.
    """
    c = complex(switch_threshold() + 1e-4, .002)
    available = candidates(c, policy)
    source = next(item for item in available if item.n == 2)
    target = next(item for item in available if item.n == 6)
    common = min(source.width, target.width)
    steps = math.ceil(abs(math.log(source.width / common)) / policy.max_log_width_step)
    views = [View(source.n, float(width), 0, "shrink_under_source", None)
             for width in np.geomspace(source.width, common, steps + 1)]
    first_switch = len(views)
    views.append(View(target.n, common, 0, "switch_at_same_camera", None))
    second_switch = len(views)
    views.append(View(source.n, common, 0, "switch_back_at_same_camera", None))
    views.extend(View(source.n, float(width), 0, "expand_under_source", None)
                 for width in np.geomspace(common, source.width, steps + 1)[1:])
    checks = [interval_window(c, view.n, view.width, policy.error_tolerance)
              for view in views if view.n is not None]
    if not all(checks):
        raise AssertionError("Fixed-c handoff leaves an accepted window")
    return {"parameter": [c.real, c.imag], "escape": asdict(interval_escape(c, policy.escape_cap)),
            "source_return": source.n, "target_return": target.n,
            "source_width": source.width, "target_width": target.width,
            "common_width": common, "frame_count": len(views),
            "interval_window_checks_passed": len(checks),
            "switch_frames": [first_switch, second_switch],
            "camera_width_change_at_switches": [views[index].width - views[index - 1].width
                                                for index in (first_switch, second_switch)],
            "maximum_absolute_log_width_step": max(abs(math.log(b.width / a.width))
                                                   for a, b in zip(views, views[1:])),
            "scope": "A controlled fixed-parameter radius bridge. It demonstrates both smaller-window and larger-window handoffs, not an automatic decision to visit the deeper return. View center and orientation stay fixed; only the return label changes at each switch.",
            "frames": [view_record(view) for view in views]}


def parameter_sensitivity(c: complex, n: int) -> dict[str, JsonValue]:
    """Conventional derivative recurrences, evaluated independently of camera policy.

    These point diagnostics are not interval bounds or a pixel-sensitivity proof.
    Uppercase A and B differentiate a_N and b_N with respect to complex c.
    """
    with mp.workdps(80):
        ci = mp.mpc(c.real, c.imag)
        a, b, aa, bb = ci, mp.mpc(1), mp.mpc(1), mp.mpc(0)
        for _ in range(1, n):
            a, b, aa, bb = a*a+ci, 2*a*b, 2*a*aa+1, 2*(aa*b+a*bb)
        values = {"a_prime": aa, "b_prime": bb,
                  "effective_parameter_prime": aa*b+a*bb, "b_prime_over_b": bb/b}
        result: dict[str, JsonValue] = {
            "return": n, "decimal_precision": 80,
            "recurrences": "A_1=1, B_1=0; A_next=2*a*A+1; B_next=2*(A*b+a*B)",
            "interpretation": "d(a*b)=(A*b+a*B)dc; d(log|b|)=Re((B/b)dc); d(arg b)=Im((B/b)dc). These are local derivatives, not finite-change or pixel-error bounds.",
        }
        for name, value in values.items():
            result[name] = {"real": mp.nstr(value.real, 30), "imag": mp.nstr(value.imag, 30),
                            "modulus": mp.nstr(abs(value), 30)}
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "formal/checks/julia-zoom-selection-results.json")
    parser.add_argument("--assets", type=Path,
                        default=ROOT / "docs/research/assets/julia-zoom-selection")
    args = parser.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    policy = Policy()
    boundary = switch_threshold()
    # These paths are disclosed stress tests, not a sampled music-performance trace.
    fixture_path = [C0 + complex(1e-12 * float(t), 0) for t in np.linspace(-1, 1, 33)]
    chatter_path = [complex(boundary + 2e-4 * math.sin(10 * math.pi * float(t) - math.pi / 2), .002)
                    for t in np.linspace(0, 1, 41)]
    fallback_path = [C0 + complex(1e-6 * float(t), 0) for t in np.linspace(-1, 1, 17)]
    print("Comparing the fixed-parameter framing rules", flush=True)
    comparison = fixture_comparison(C0, policy, args.assets)
    traces = []
    for name, path, width, gif in (("local-parameter-motion", fixture_path, .010296416, True),
                                    ("return-switch-stress", chatter_path, .3, True),
                                    ("escape-gate-stress", fallback_path, .010296416, False)):
        print(f"Evaluating {name}: {len(path)} frames", flush=True)
        traces.append(motion_trace(name, path, policy, args.assets, width, gif))
    controls = []
    for name, c in (("fast_escape", 1+1j), ("moderate_escape", .5+.5j),
                    ("bounded_critical_orbit_control", 0j),
                    ("period_three_neighborhood", complex(-1.78, .002))):
        check = interval_escape(c, policy.escape_cap)
        view = select_raw(c, check, policy)
        controls.append({"name": name, "parameter": [c.real, c.imag],
                         "escape": asdict(check), "selection": view_record(view)})
    report = {"schema_version": 1, "issue": 310, "policy": asdict(policy),
        "parameter_semantics": "Every parameter is the exact dyadic value of the listed binary64 real/imaginary values; interval construction uses integer ratios.",
        "method": "Local minima of the critical orbit; useful coefficient/effective-parameter gates; largest admissible radius under normalized framing target; choose widest accepted physical viewport, tie lower N. No N=1 candidate.",
        "policy_status": "Exploratory policy thresholds, not a theorem of visual optimality or an independently tuned validation set.",
        "interval_scope": "Critical escape and selected windows are checked at each sampled parameter. No continuous parameter segment or runtime IEEE error certificate is claimed.",
        "rendering": {"arithmetic": "binary64 direct quadratic recurrence", "preview_pixels": [96,72],
                      "comparison_pixels": [160,120], "supersampling": 1,
                      "iterations": policy.render_cap, "radius": 16, "palette_offset": 1000,
                      "camera_rotation": "Held at zero in actual images; canonical branch angle is recorded separately. This avoids conflating zoom with rotation. GIF palette quantization is illustrative only; metrics use original RGB arrays."},
        "occupancy_definition": "Fraction of sampled pixels with smooth escape value >=256 at cap 10000. It is a delay proxy, not set membership. A fixed 25-point log-width grid from 3.2 to 1e-4 targets fraction 0.5; occupancy is not assumed monotone.",
        "hysteresis": "Enter policy gates at |ab|<=2; retain <=2.2 and 90% minimum coefficient/framing gates. A challenger needs 20% greater current admissible width. Entry error limit is 0.9 times tolerance; hold limit is 0.999 times tolerance. Log width slew<=.08/frame except hard recertification clamps or fallback/reset. Current-c escape and residual certificates are rechecked every frame. Before a smaller-window switch, shrink into both current-c admissible disks.",
        "path_construction": {"local": "33 equally spaced real offsets from −1e−12 to +1e−12 around the fixture", "switch_boundary_real": boundary,
             "switch_stress": "41 frames x=boundary+0.0002sin(10πt−π/2), y=.002, t∈[0,1]; chosen explicitly to cross an eligibility threshold repeatedly", "escape_gate": "17 equally spaced real offsets from −1e−6 to +1e−6 around the fixture; unresolved frames deliberately exercise fallback"},
        "fixture_comparison": comparison, "motion_traces": traces, "controls": controls,
        "fixed_parameter_handoff": fixed_parameter_handoff(policy),
        "fixture_parameter_sensitivity": parameter_sensitivity(C0, 39),
        "limitations": ["A small whole-return residual does not certify Julia-set distance, pixel fidelity, or temporal perceptual quality.",
            "Finite nonescape and interval enclosure failure remain unresolved; no connectedness classification is inferred.",
            "The widest eligible window is a declared policy, not a mathematical visual optimum; occupancy is a rendering-dependent baseline.",
            "Parameter jumps can invalidate an existing view. An unconditional camera slew limit and unconditional validity cannot both be promised under arbitrary parameter motion; forced clamps/resets are counted.",
            "Scalar disk bounds are invariant under orientation, so safe camera angle interpolation can be decoupled from the model's canonical arg(b). No frame rotates its actual pixels in these experiments.",
            "Julia geometry and the scalar escape field have exact half-turn symmetry, permitting camera angles modulo pi for compatible appearance channels. Directional lighting, derivative normals, or traps observing initial z can break rendered RGB symmetry; no universal production-shader gauge is claimed.",
            "The tests are short sampled paths. No audio-driven replay, global continuous selector, runtime integration, or certified segment tracking is provided."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "fixture_candidates": comparison["candidates"],
                      "traces": [{key: value for key,value in trace.items() if key != "frames"} for trace in traces]}, indent=2))


if __name__ == "__main__":
    main()
