"""Direct-render a specified Bezier flight and repeat temporal controls.

SPDX-License-Identifier: GPL-3.0-only
Offline evidence only. Exact control evaluation is shared with flight_enclosure;
conversion to binary floats, shader operations, and finite-tolerance hits are
not covered by its exact-real swept-ball argument. No runtime authority changes.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from typing import Sequence, TypedDict

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from depth_window import Window, window_scene, window_values
from flight_enclosure import BezierCurve, FlightSpec, load_spec
from morphology_motion import encode_video
from shell_policy import Coverage, Renderer, UniformValue, coverage, positive_hit
from visible_recursion import BASE, Array, Parameters, TraceReport, quantiles, signed_field, trace

HERE = Path(__file__).resolve().parent
REFINEMENT = {"step_scale": .35, "pixel_tolerance_factor": .25,
              "minimum_tolerance": 2.5e-8, "max_steps": 1024}


@dataclass(frozen=True)
class Camera:
    up: Array
    mode: str
    direction: Array | None
    look_ahead: float
    fov: float


@dataclass(frozen=True)
class Settings:
    name: str
    width: int
    height: int
    fps: int
    camera: Camera


@dataclass(frozen=True)
class State:
    time: Fraction
    segment: int
    local_t: Fraction
    eye: Array
    target: Array
    up: Array
    forward: Array
    up_projection_norm: float
    orientation_source: str
    k: float
    r: float
    parameters: Parameters


class FrameRecord(TypedDict):
    time_seconds: float
    exact_time: str
    segment: int
    local_t: str
    eye: list[float]
    target: list[float]
    up: list[float]
    forward: list[float]
    up_projection_norm: float
    orientation_source: str
    k: float
    r: float
    size: float
    constant_x: float
    camera_signed_layers: list[float]
    camera_min_abs_field: float
    camera_trace: TraceReport
    coverage: Coverage
    full_window_at_last_evaluation: float
    partial_window_at_last_evaluation: float
    empty_window_at_last_evaluation: float


@dataclass
class Rendered:
    record: FrameRecord
    image: Image.Image
    diagnostic: NDArray[np.float32]


def array(values: Sequence[str | int | float]) -> Array:
    if len(values) != 3:
        raise ValueError("Camera vectors need three coordinates")
    return np.array([float(Fraction(str(v))) for v in values], dtype=np.float64)


def normalized(value: Array, label: str) -> Array:
    length = float(np.linalg.norm(value))
    if not np.isfinite(length) or length <= 1e-12:
        raise ValueError(f"Undefined {label}")
    return value / length


def read_settings(path: Path) -> Settings:
    raw = json.loads(path.read_text())
    render = raw.get("render", {})
    camera = raw["camera"]
    width, height, fps = (int(render.get(key, default))
                          for key, default in (("width", 480), ("height", 320), ("fps", 30)))
    if min(width, height) < 16 or fps < 1 or width % 2 or height % 2:
        raise ValueError("Need positive fps and even video dimensions >=16")
    mode = camera.get("mode", "tangent")
    if mode not in ("tangent", "fixed_direction"):
        raise ValueError("Unknown camera orientation mode")
    up = normalized(array(camera["up"]), "reference up")
    direction = normalized(array(camera["direction"]), "fixed direction") if mode == "fixed_direction" else None
    ahead, fov = float(camera.get("look_ahead", .1)), float(camera.get("fov", .6))
    if not np.isfinite([ahead, fov]).all() or ahead <= 0 or fov <= 0:
        raise ValueError("Need positive finite look_ahead and fov")
    return Settings(str(raw.get("name", path.stem)), width, height, fps,
                    Camera(up, mode, direction, ahead, fov))


def curve_tangent(curve: BezierCurve, t: Fraction) -> tuple[Array, str]:
    controls = curve.controls
    if len(controls) < 2:
        raise ValueError("A stationary path needs fixed_direction camera mode")
    tangent = np.array([float(x) for x in curve.derivative().evaluate(t)])
    if np.linalg.norm(tangent) > 1e-12:
        return normalized(tangent, "path tangent"), "path_tangent"
    # Endpoint easing may have zero velocity. Its first nonzero endpoint chord
    # gives the one-sided tangent direction; an interior stationary point fails.
    if t == 0:
        candidates = [tuple(b - a for a, b in zip(controls[0], point)) for point in controls[1:]]
    elif t == 1:
        candidates = [tuple(b - a for a, b in zip(point, controls[-1])) for point in reversed(controls[:-1])]
    else:
        raise ValueError("Interior stationary point has no defined camera tangent")
    for chord in candidates:
        if any(chord):
            return normalized(np.array([float(x) for x in chord]), "endpoint tangent"), "endpoint_control_chord"
    raise ValueError("Stationary segment has no defined camera tangent")


def state_at(spec: FlightSpec, settings: Settings, time: Fraction) -> State:
    if not 0 <= time <= spec.duration:
        raise ValueError("Flight time outside specification")
    elapsed = Fraction(0)
    for index, segment in enumerate(spec.segments):
        if time <= elapsed + segment.duration or index == len(spec.segments) - 1:
            local = (time - elapsed) / segment.duration
            break
        elapsed += segment.duration
    else:
        raise ValueError("Empty flight")
    eye = np.array([float(v) for v in segment.position.evaluate(local)])
    k, r = (float(v) for v in segment.native.evaluate(local))
    if not k > 1 or not np.isfinite([k, r]).all():
        raise ValueError("Native chart needs finite k>1 and r")
    rho = float(np.linalg.norm(BASE.constant[1:]))
    v = rho / (k - 1)
    constant = BASE.constant.copy()
    constant[0] = 2 * BASE.csize[0] - (k + 1) * v * r
    parameters = replace(BASE, size=k * v * v * (1 + r * r), constant=constant)
    if settings.camera.direction is not None:
        forward, source = settings.camera.direction, "fixed_direction"
    else:
        forward, source = curve_tangent(segment.position, local)
    up = settings.camera.up - float(settings.camera.up @ forward) * forward
    projection = float(np.linalg.norm(up))
    up = normalized(up, "camera up projection")
    target = eye + settings.camera.look_ahead * forward
    return State(time, index, local, eye, target, up, forward, projection, source, k, r, parameters)


def uniforms(width: int, height: int, state: State, settings: Settings,
             refined: bool = False) -> dict[str, UniformValue]:
    values = window_values(width, height, Window(11, 1), refined)
    values.update(PK_Size=state.parameters.size, PK_C=state.parameters.constant,
                  Eye=state.eye, Target=state.target, Up=state.up, FOV=settings.camera.fov)
    return values


def render_state(renderer: Renderer, spec: FlightSpec, settings: Settings,
                 time: Fraction, refined: bool = False) -> Rendered:
    state = state_at(spec, settings, time)
    values = uniforms(renderer.width, renderer.height, state, settings, refined)
    values["uMode"] = 1
    diagnostic = renderer.render_float(values)
    values["uMode"] = 6
    stages = renderer.render_float(values)
    values["uMode"] = 0
    image = Image.fromarray(renderer.render(values))
    fields = [float(signed_field(state.eye[None, :], depth, 0., state.parameters)[0]) for depth in (11, 12)]
    counts = stages[:, :, 0]
    record: FrameRecord = {
        "time_seconds": float(time), "exact_time": str(time), "segment": state.segment,
        "local_t": str(state.local_t), "eye": state.eye.tolist(), "target": state.target.tolist(),
        "up": state.up.tolist(), "forward": state.forward.tolist(),
        "up_projection_norm": state.up_projection_norm, "orientation_source": state.orientation_source,
        "k": state.k, "r": state.r, "size": state.parameters.size,
        "constant_x": float(state.parameters.constant[0]), "camera_signed_layers": fields,
        "camera_min_abs_field": min(abs(x) for x in fields),
        "camera_trace": trace(state.eye[None, :], 12, state.parameters), "coverage": coverage(diagnostic),
        "full_window_at_last_evaluation": float((counts == 2).mean()),
        "partial_window_at_last_evaluation": float((counts == 1).mean()),
        "empty_window_at_last_evaluation": float((counts == 0).mean())}
    return Rendered(record, image, diagnostic)


def change(first: Rendered, second: Rendered) -> dict:
    """Same normalized RGB/depth definitions used in morphology_motion."""
    ah, bh = positive_hit(first.diagnostic), positive_hit(second.diagnostic)
    common = ah & bh
    left, right = first.diagnostic[:, :, 0][common].astype(float), second.diagnostic[:, :, 0][common].astype(float)
    rgb = np.abs(np.asarray(first.image).astype(float) - np.asarray(second.image).astype(float)) / 255
    return {"encoded_rgb_mean_abs_change": float(rgb.mean()),
            "encoded_rgb_p95_abs_change": float(np.quantile(rgb, .95)),
            "hit_mask_change_fraction": float((ah != bh).mean()),
            "common_hit_fraction": float(common.mean()),
            "relative_depth_change": quantiles(2 * np.abs(right - left) / (left + right)) if len(left) else None}


def depth_persistence(a: Rendered, b: Rendered, ra: Rendered, rb: Rendered) -> dict:
    common = positive_hit(a.diagnostic) & positive_hit(b.diagnostic) & positive_hit(ra.diagnostic) & positive_hit(rb.diagnostic)
    x, y, rx, ry = (v.diagnostic[:, :, 0][common].astype(float) for v in (a, b, ra, rb))
    coarse, tight = 2 * (y - x) / (x + y), 2 * (ry - rx) / (rx + ry)
    changed = np.abs(coarse) > .02
    retained = changed & (np.abs(tight) > .02) & (np.sign(coarse) == np.sign(tight))
    count, persist = int(changed.sum()), int(retained.sum())
    return {"common_all_four_fraction": float(common.mean()),
            "standard_depth_changes_over_2pct": count,
            "changes_persisting_over_2pct_same_direction": persist,
            "persistence_fraction": persist / count if count else None}


def provenance(spec_path: Path) -> dict[str, str]:
    paths = {"spec_sha256": spec_path, "render_source_sha256": Path(__file__),
             "enclosure_source_sha256": HERE / "flight_enclosure.py",
             "base_enclosure_source_sha256": HERE / "morphology_enclosure.py",
             "depth_window_source_sha256": HERE / "depth_window.py",
             "renderer_helper_source_sha256": HERE / "shell_policy.py",
             "field_helper_source_sha256": HERE / "visible_recursion.py",
             "video_helper_source_sha256": HERE / "morphology_motion.py"}
    result = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    result["standard_scene_sha256"] = hashlib.sha256(window_scene().encode()).hexdigest()
    result["refined_scene_sha256"] = hashlib.sha256(window_scene(True).encode()).hexdigest()
    return result


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def sheet(path: Path, panels: Sequence[tuple[str, Rendered]], title: str, subtitle: str,
          columns: int = 3) -> None:
    width, height = panels[0][1].image.size
    rows = (len(panels) + columns - 1) // columns
    heading, description = font(16), font(13)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))

    def wrap(text: str, face: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> list[str]:
        lines: list[str] = []
        current = ""
        for word in text.split():
            candidate = f"{current} {word}".strip()
            box = measure.textbbox((0, 0), candidate, font=face)
            if current and box[2] - box[0] > columns * width - 20:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines

    titles, subtitles = wrap(title, heading), wrap(subtitle, description)
    header = 20 + 21 * len(titles) + 18 * len(subtitles)
    canvas = Image.new("RGB", (columns * width, header + rows * (height + 44)), (18, 24, 31))
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(titles):
        draw.text((10, 8 + 21 * i), line, font=heading, fill=(235, 240, 244))
    for i, line in enumerate(subtitles):
        draw.text((10, 10 + 21 * len(titles) + 18 * i), line, font=description, fill=(175, 191, 202))
    for i, (label, value) in enumerate(panels):
        x, y = i % columns * width, header + i // columns * (height + 44)
        canvas.paste(value.image, (x, y))
        draw.text((x + 6, y + height + 3), label, font=font(13), fill=(225, 232, 238))
        draw.text((x + 6, y + height + 22), f"Foreground {value.record['coverage']['positive_hit']:.2%}; k={value.record['k']:.6f}; r={value.record['r']:.5f}", font=font(12), fill=(225, 232, 238))
    canvas.save(path)


def write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def pilot(spec_path: Path, spec: FlightSpec, settings: Settings, out: Path) -> None:
    panels = []
    with Renderer(300, 200, window_scene()) as renderer:
        info = renderer.info
        for j in range(9):
            time = spec.duration * Fraction(j, 8)
            value = render_state(renderer, spec, settings, time)
            panels.append((f"t={float(time):.2f}s", value))
            print(json.dumps({"pilot_time": float(time), "coverage": value.record["coverage"]}), flush=True)
    sheet(out / "flight_pilot_contact_sheet.png", panels, settings.name,
          "Direct flight samples; specified camera orientation; clearance result reported separately.")
    write(out / "flight_pilot.json", {"name": settings.name, "renderer": info,
          **provenance(spec_path), "records": [value.record for _, value in panels],
          "scope": "Sampled render evidence, not a swept-volume or floating-point certificate."})


def motion_controls(spec_path: Path, spec: FlightSpec, settings: Settings, out: Path) -> None:
    """Repeat five poses with initial morphology frozen, including its failures."""
    reference_native = spec.segments[0].native.controls[0]
    frozen = replace(spec, segments=tuple(replace(segment, native=BezierCurve((reference_native,)))
                                          for segment in spec.segments))
    records, panels = [], []
    with Renderer(300, 200, window_scene()) as renderer:
        info = renderer.info
        for j in range(5):
            time = spec.duration * Fraction(j, 4)
            dynamic = render_state(renderer, spec, settings, time)
            static = render_state(renderer, frozen, settings, time)
            for key in ("eye", "target", "up"):
                if dynamic.record[key] != static.record[key]:
                    raise AssertionError("Counterfactual morphology changed camera pose")
            records.append({"time_seconds": float(time), "dynamic": dynamic.record,
                            "frozen": static.record, "image_change": change(dynamic, static)})
            panels.extend([(f"t={float(time):.2f}s paired morphology", dynamic),
                           (f"t={float(time):.2f}s frozen start morphology", static)])
            print(json.dumps({"motion_control_time": float(time),
                              "rgb_difference": records[-1]["image_change"]["encoded_rgb_mean_abs_change"]}), flush=True)
    sheet(out / "flight_motion_controls.png", panels, "Same camera poses: paired versus frozen morphology",
          "The frozen counterfactual may intersect geometry; only the paired path is a certificate target.", 2)
    write(out / "flight_motion_controls.json", {"name": settings.name, **provenance(spec_path),
          "renderer": info, "frozen_native_coordinates": [str(v) for v in reference_native],
          "records": records, "scope": "Matched camera poses isolate the observed effect of morphology. Frozen-morphology poses are counterfactual samples, not a certified static flight."})


def clip(spec_path: Path, spec: FlightSpec, settings: Settings, out: Path, cache: Path) -> None:
    count_exact = spec.duration * settings.fps
    if count_exact.denominator != 1:
        raise ValueError("duration * fps must be an integer")
    count = int(count_exact)
    if count < 8:
        raise ValueError("Need at least eight frames")
    cache.mkdir(exist_ok=True, parents=True)
    records, panels = [], []
    selected = set(np.linspace(0, count - 1, 8, dtype=int).tolist())
    previous: Rendered | None = None
    with Renderer(settings.width, settings.height, window_scene()) as renderer:
        info = renderer.info
        for index in range(count):
            time = Fraction(index, settings.fps)
            value = render_state(renderer, spec, settings, time)
            value.image.save(cache / f"frame_{index:04d}.png")
            if index == 0:
                value.image.save(out / "flight_poster.png")
            records.append({"frame": index, "render": value.record,
                            "change_from_previous": change(previous, value) if previous is not None else None})
            if index in selected:
                panels.append((f"t={float(time):.2f}s", value))
            if index % 15 == 0 or index == count - 1:
                write(out / "flight_frames_progress.json", {"frames": records})
                print(json.dumps({"flight_frame": index, "total": count, "coverage": value.record["coverage"]}), flush=True)
            previous = value
        endpoint = render_state(renderer, spec, settings, spec.duration)
        endpoint.image.save(out / "flight_endpoint.png")
    video = out / "flight_opening.mp4"
    stream = encode_video(cache, video, settings.width, settings.height, settings.fps, count)
    report = {"name": settings.name, **provenance(spec_path), "renderer": info,
              "width": settings.width, "height": settings.height, "fps": settings.fps,
              "duration_seconds": float(spec.duration), "frame_count": count,
              "camera_mode": settings.camera.mode, "requested_radius": str(spec.camera_radius),
              "frames": records, "endpoint": endpoint.record, "encoded_video_stream": stream,
              "scope": "Direct frames with exact-rational Bezier state evaluation followed by floating-point uniforms and shader evaluation. No crossfade, temporal accumulation or image interpolation. Clearance certificate is separate; field residuals are not Euclidean distances."}
    write(out / "flight_frames.json", report)
    sheet(out / "flight_contact_sheet.png", panels, settings.name,
          f"Direct {settings.fps} fps flight; paired morphology and camera path; no image interpolation.", 4)
    (out / "flight_frames_progress.json").unlink(missing_ok=True)


def temporal(spec_path: Path, spec: FlightSpec, settings: Settings, out: Path, cache: Path) -> None:
    movie = json.loads((out / "flight_frames.json").read_text())
    if movie["spec_sha256"] != provenance(spec_path)["spec_sha256"]:
        raise ValueError("Movie specification differs from current specification")
    frames = movie["frames"]
    count = len(frames)
    starts = sorted(set(min(count - 2, j * count // 4) for j in range(4)))
    ranked = sorted(range(1, count), key=lambda i: frames[i]["change_from_previous"]["encoded_rgb_mean_abs_change"], reverse=True)
    for end in ranked:
        start = end - 1
        if all(abs(start - existing) >= 4 for existing in starts):
            starts.append(start)
        if len(starts) == 7:
            break
    starts.sort()
    standard: dict[int, list[Rendered]] = {}
    with Renderer(settings.width, settings.height, window_scene()) as renderer:
        for start in starts:
            values = [render_state(renderer, spec, settings, Fraction(2 * start + offset, 2 * settings.fps)) for offset in (0, 1, 2)]
            for offset, value in ((0, values[0]), (1, values[2])):
                cached = np.asarray(Image.open(cache / f"frame_{start + offset:04d}.png"))
                if not np.array_equal(cached, np.asarray(value.image)):
                    raise AssertionError("Repeated endpoint differs from movie source PNG")
            standard[start] = values
    records, panels = [], []
    with Renderer(settings.width, settings.height, window_scene(True)) as renderer:
        for start in starts:
            times = [Fraction(2 * start + offset, 2 * settings.fps) for offset in (0, 1, 2)]
            tighter = [render_state(renderer, spec, settings, time, True) for time in times]
            original = standard[start]
            normal_invalid = []
            for time in times:
                values = uniforms(settings.width, settings.height, state_at(spec, settings, time), settings, True)
                values["uMode"] = 5
                flags = renderer.render_float(values)
                normal_invalid.append(float((flags[:, :, 3] == 2).mean()))
            step, tight_step = change(original[0], original[2]), change(tighter[0], tighter[2])
            half = [change(original[0], original[1]), change(original[1], original[2])]
            tight_half = [change(tighter[0], tighter[1]), change(tighter[1], tighter[2])]
            step_rgb, tight_rgb = step["encoded_rgb_mean_abs_change"], tight_step["encoded_rgb_mean_abs_change"]
            record = {"start_frame": start, "times": [float(time) for time in times],
                      "standard_step": step, "standard_halfsteps": half,
                      "refined_step": tight_step, "refined_halfsteps": tight_half,
                      "standard_halfstep_total_variation_ratio": sum(x["encoded_rgb_mean_abs_change"] for x in half) / step_rgb if step_rgb else None,
                      "refined_halfstep_total_variation_ratio": sum(x["encoded_rgb_mean_abs_change"] for x in tight_half) / tight_rgb if tight_rgb else None,
                      "same_parameter_standard_vs_refined": [change(a, b) for a, b in zip(original, tighter)],
                      "depth_persistence": depth_persistence(original[0], original[2], tighter[0], tighter[2]),
                      "refined_records": [v.record for v in tighter],
                      "refined_invalid_normal_fractions": normal_invalid}
            records.append(record)
            if start in (starts[0], starts[len(starts) // 2], starts[-1]):
                panels.extend([(f"t={float(times[0]):.3f}s standard", original[0]),
                               (f"t={float(times[0]):.3f}s tighter", tighter[0])])
            write(out / "flight_temporal_progress.json", {"intervals": records})
            print(json.dumps({"temporal_start_frame": start,
                              "same_parameter_rgb": record["same_parameter_standard_vs_refined"][0]["encoded_rgb_mean_abs_change"],
                              "depth_persistence": record["depth_persistence"]["persistence_fraction"]}), flush=True)
    changed = sum(r["depth_persistence"]["standard_depth_changes_over_2pct"] for r in records)
    retained = sum(r["depth_persistence"]["changes_persisting_over_2pct_same_direction"] for r in records)
    write(out / "flight_temporal.json", {"name": settings.name, **provenance(spec_path),
          "selected_start_frames": starts, "coarse_fps": settings.fps, "fine_fps": 2 * settings.fps,
          "selection_rule": "Four quarter-clip intervals plus three largest adjacent RGB changes separated by at least four frames; actual midpoint state rendered in every interval.",
          "refinement": REFINEMENT, "endpoint_rerenders_equal_to_movie_sources": True,
          "pooled_depth_changes_over_2pct": changed, "pooled_persistent_depth_changes": retained,
          "pooled_depth_change_persistence": retained / changed if changed else None,
          "intervals": records,
          "scope": "Same-parameter refinement measures numerical sensitivity. Same-pixel depth agreement is not material-point tracking or exact occlusion verification. True half-step states measure unresolved temporal variation; no images are interpolated."})
    sheet(out / "flight_refinement_contact_sheet.png", panels,
          "Same flight states: standard versus tighter march",
          "Paired camera and geometry values; identical state, changed numerical settings.", 2)
    (out / "flight_temporal_progress.json").unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--stage", choices=("pilot", "clip", "temporal", "motion-controls"), default="pilot")
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    parser.add_argument("--cache", type=Path, default=HERE.parents[3] / "intentional_flight_frames")
    args = parser.parse_args()
    spec, settings = load_spec(args.spec), read_settings(args.spec)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "pilot":
        pilot(args.spec, spec, settings, args.out)
    elif args.stage == "clip":
        clip(args.spec, spec, settings, args.out, args.cache)
    elif args.stage == "motion-controls":
        motion_controls(args.spec, spec, settings, args.out)
    else:
        temporal(args.spec, spec, settings, args.out, args.cache)


if __name__ == "__main__":
    main()
