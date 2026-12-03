"""Continuous native-chart morphology of the finite two-layer D window.

SPDX-License-Identifier: GPL-3.0-only
Offline experiment. Shared path helpers are imported by the passage study.
The fixed world camera separates morphology from camera motion. No temporal
accumulation, crossfade, or modification of the reference renderer is used.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from math import cos, pi, sin
from pathlib import Path
import subprocess
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

from depth_window import Window, window_scene, window_values
from shell_policy import Coverage, Renderer, UniformValue, coverage, positive_hit
from visible_recursion import (BASE, Array, Parameters, inverse_branch, mark,
                               quantiles, signed_field, trace)

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ReferenceFrame:
    k0: float
    r0: float
    rho: float
    m: float
    center: Array
    eye: Array
    target: Array
    up: Array
    ex: Array
    e: Array
    normal: Array


def _reference_frame() -> ReferenceFrame:
    center,k0,_,e = mark()
    rho = float(np.linalg.norm(BASE.constant[1:]))
    m = float(2*BASE.csize[0])
    r0 = (m-BASE.constant[0])*(k0-1)/(rho*(k0+1))
    ex = np.array([1.,0.,0.])
    normal = np.cross(ex,e)
    return ReferenceFrame(k0,float(r0),rho,m,center,center+.1*normal,
                          center.copy(),e.copy(),ex,e,normal)


REFERENCE = _reference_frame()


def reference_frame() -> ReferenceFrame:
    """Frozen world frame; ex/e span the marked rotation plane."""
    return REFERENCE


def chart_at(phase: float, a: float, b: float) -> tuple[float,float]:
    """Anchored closed loop: k-1 scales sinusoidally, r follows 1-cos."""
    if not 0. <= phase <= 1. or not 0. <= a < 1. or not b >= 0.:
        raise ValueError("Need phase in [0,1], amplitude a in [0,1), and b>=0")
    angle = 0. if phase == 1. else 2*pi*phase
    k = 1+(REFERENCE.k0-1)*(1+a*sin(angle))
    r = REFERENCE.r0+b*(1-cos(angle))
    return k,r


def parameters_at(phase: float, a: float, b: float) -> Parameters:
    """Literal D parameters, with only Cx and Size changed by the chart."""
    k,r = chart_at(phase,a,b)
    v = REFERENCE.rho/(k-1)
    cx = REFERENCE.m-(k+1)*v*r
    size = k*v*v*(1+r*r)
    constant = BASE.constant.copy()
    constant[0] = cx
    return replace(BASE,size=size,constant=constant)


def mark_at(phase: float, a: float, b: float) -> Array:
    k,r = chart_at(phase,a,b)
    v = REFERENCE.rho/(k-1)
    return (REFERENCE.m-v*r)*REFERENCE.ex+v*REFERENCE.e


def mark_margins(phase: float, a: float, b: float) -> dict[str,float]:
    p = parameters_at(phase,a,b)
    x = mark_at(phase,a,b)
    y = 2*np.clip(x,-p.csize,p.csize)-x
    r2 = float(y@y)
    actual_k = max(p.size/max(r2,1e-30),1.)
    k,_ = chart_at(phase,a,b)
    return {"x_positive_fold":float(x[0]-p.csize[0]),
            "y_inside_fold":float(p.csize[1]-abs(x[1])),
            "z_inside_fold":float(p.csize[2]-abs(x[2])),
            "inversion_size_minus_radius_squared":p.size-r2,
            "folded_radius_squared_minus_floor":r2-1e-30,
            "bailout_margin":float(60-np.max(np.abs(x))),
            "multiplier_minus_one":k-1,
            "fixed_point_error":float(np.linalg.norm(actual_k*y+p.constant-x)),
            "multiplier_error":abs(actual_k-k)}


AMPLITUDES: dict[str,tuple[float,float]] = {
    "static":(0.,0.),"small":(.0075,.0075),"modest":(.015,.015),
    "medium":(.03,.03),"larger":(.04,.04)}
PILOT_PHASES = [j/8 for j in range(9)]


def write_spec(out: Path) -> None:
    frame = reference_frame()
    p0 = parameters_at(0.,0.,0.)
    amplitudes = []
    for name,(a,b) in AMPLITUDES.items():
        kmin,kmax = 1+(frame.k0-1)*(1-a),1+(frame.k0-1)*(1+a)
        rmin,rmax = frame.r0,frame.r0+2*b
        amplitudes.append({"name":name,"a":a,"b":b,"k_interval":[kmin,kmax],
                           "r_interval":[rmin,rmax],
                           "pilot_mark_margins":[{"phase":phase,**mark_margins(phase,a,b)} for phase in PILOT_PHASES]})
    report = {"path":"k(s)=1+(k0-1)*(1+a*sin(2*pi*s)); r(s)=r0+b*(1-cos(2*pi*s)); s in [0,1]",
              "parameter_map":"Cx=m-(k+1)*rho*r/(k-1); Size=k*rho^2*(1+r^2)/(k-1)^2; other geometry parameters fixed",
              "k0":frame.k0,"r0":frame.r0,"rho":frame.rho,"m":frame.m,
              "mark0":frame.center.tolist(),"eye0":frame.eye.tolist(),
              "target0":frame.target.tolist(),"up0":frame.up.tolist(),
              "ex":frame.ex.tolist(),"e0":frame.e.tolist(),"normal0":frame.normal.tolist(),
              "FOV":.6,"window_start":11,"window_width":1,"terminal_epsilon":0.,
              "outer_count_cap":32,"outer_bailout":60.,"inversion_floor":1e-30,
              "pilot_phases":PILOT_PHASES,"amplitudes":amplitudes,
              "render_trial_names":["modest","larger"],
              "reference_parameter_reconstruction_error":{"size":abs(p0.size-BASE.size),
                                                           "constant_max":float(np.abs(p0.constant-BASE.constant).max())},
              "proposed_clip":{"duration_seconds":8,"fps":24,"width":480,"height":320,
                               "frames":192,"phase_of_frame":"j/192 for j=0..191; endpoint phase1 checked separately"},
              "scope":"Shared floating-point path specification; sampled strict margins are evidence, not an interval proof or camera clearance."}
    (out / "morphology_motion_spec.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


class MotionRecord(TypedDict):
    phase: float
    a: float
    b: float
    k: float
    r: float
    size: float
    constant_x: float
    marked_point: list[float]
    mark_margins: dict[str,float]
    camera_signed_layers: list[float]
    camera_min_abs_field: float
    coverage: Coverage
    full_window_at_last_evaluation: float
    partial_window_at_last_evaluation: float
    empty_window_at_last_evaluation: float


@dataclass
class MotionRender:
    record: MotionRecord
    image: Image.Image
    diagnostic: NDArray[np.float32]


def motion_values(width: int,height: int,phase: float,a: float,b: float,
                  refined: bool = False,camera_eye: Array | None = None) -> dict[str,UniformValue]:
    p = parameters_at(phase,a,b)
    values = window_values(width,height,Window(11,1),refined)
    values.update(PK_Size=p.size,PK_C=p.constant,
                  Eye=REFERENCE.eye,Target=REFERENCE.target,Up=REFERENCE.up)
    if camera_eye is not None:
        values.update(Eye=camera_eye,Target=camera_eye-.1*REFERENCE.normal)
    return values


def render_phase(renderer: Renderer,phase: float,a: float,b: float,
                 refined: bool = False,camera_eye: Array | None = None) -> MotionRender:
    values = motion_values(renderer.width,renderer.height,phase,a,b,refined,camera_eye)
    values["uMode"] = 1
    diagnostic = renderer.render_float(values)
    values["uMode"] = 6
    stages = renderer.render_float(values)
    values["uMode"] = 0
    image = Image.fromarray(renderer.render(values))
    p = parameters_at(phase,a,b)
    k,r = chart_at(phase,a,b)
    eye=REFERENCE.eye if camera_eye is None else camera_eye
    eye_fields = [float(signed_field(eye[None,:],n,0.,p)[0]) for n in [11,12]]
    counts=stages[:,:,0]
    record: MotionRecord = {"phase":phase,"a":a,"b":b,"k":k,"r":r,
                            "size":p.size,"constant_x":float(p.constant[0]),
                            "marked_point":mark_at(phase,a,b).tolist(),
                            "mark_margins":mark_margins(phase,a,b),
                            "camera_signed_layers":eye_fields,
                            "camera_min_abs_field":min(abs(v) for v in eye_fields),
                            "coverage":coverage(diagnostic),
                            "full_window_at_last_evaluation":float((counts==2).mean()),
                            "partial_window_at_last_evaluation":float((counts==1).mean()),
                            "empty_window_at_last_evaluation":float((counts==0).mean())}
    return MotionRender(record,image,diagnostic)


def pilot(out: Path) -> None:
    width,height=320,216
    trials=[]
    panels=[]
    with Renderer(width,height,window_scene()) as renderer:
        renderer_info=renderer.info
        for name in ["modest","larger"]:
            a,b=AMPLITUDES[name]
            records=[]
            first_pixels: NDArray[np.uint8] | None = None
            last_pixels: NDArray[np.uint8] | None = None
            for phase in PILOT_PHASES:
                value=render_phase(renderer,phase,a,b)
                records.append(value.record)
                pixels=np.asarray(value.image)
                if first_pixels is None:
                    first_pixels=pixels.copy()
                last_pixels=pixels
                if phase<1.:
                    panels.append((name,value))
                print(json.dumps({"trial":name,"phase":phase,"coverage":value.record["coverage"],
                                  "camera_min_abs_field":value.record["camera_min_abs_field"]}),flush=True)
                (out / "morphology_motion_pilot_progress.json").write_text(
                    json.dumps({"completed_trials":trials,"current_trial":name,"current_records":records},indent=2)+"\n")
            trials.append({"name":name,"a":a,"b":b,"records":records,
                           "closure_pixels_identical":bool(np.array_equal(first_pixels,last_pixels))})
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
    small=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",14)
    sheet=Image.new("RGB",(4*width,70+4*(height+46)),(18,24,31))
    draw=ImageDraw.Draw(sheet)
    draw.text((12,8),"Continuous chart excursions: fixed world camera, two-depth window, zero terminal offset",font=font,fill=(235,240,244))
    draw.text((12,36),"Top two rows: modest a=b=.015. Bottom two: larger a=b=.04. Phases 0, 1/8, ..., 7/8.",font=small,fill=(175,191,202))
    for index,(name,value) in enumerate(panels):
        x,y=index%4*width,70+index//4*(height+46)
        sheet.paste(value.image,(x,y))
        draw.text((x+8,y+height+3),f"{name}; phase {value.record['phase']:.3f}; k={value.record['k']:.6f}",font=small,fill=(225,232,238))
        draw.text((x+8,y+height+24),f"Foreground {value.record['coverage']['positive_hit']:.2%}; r={value.record['r']:.5f}",font=small,fill=(225,232,238))
    sheet.save(out / "morphology_motion_pilot_contact_sheet.png")
    report={"width":width,"height":height,"renderer":renderer_info,"trials":trials,
            "scene_sha256":hashlib.sha256(window_scene().encode()).hexdigest(),
            "scope":"Two predeclared amplitudes, same fixed world camera; camera field proximity is not physical clearance."}
    (out / "morphology_motion_pilot.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    (out / "morphology_motion_pilot_progress.json").unlink(missing_ok=True)


def temporal_change(a: MotionRender,b: MotionRender) -> dict:
    ah,bh=positive_hit(a.diagnostic),positive_hit(b.diagnostic)
    both=ah & bh
    ta,tb=a.diagnostic[:,:,0][both].astype(float),b.diagnostic[:,:,0][both].astype(float)
    relative=2*np.abs(tb-ta)/(ta+tb)
    colors=np.abs(np.asarray(b.image).astype(float)-np.asarray(a.image).astype(float))/255.
    return {"common_hit_fraction":float(both.mean()),"hit_mask_disagreement":float((ah!=bh).mean()),
            "relative_depth_change":quantiles(relative) if len(relative) else None,
            "common_hits_depth_change_over_2pct":float((relative>.02).mean()) if len(relative) else None,
            "encoded_rgb_mean_abs_change":float(colors.mean()),
            "pixels_mean_channel_change_over_10pct":float((colors.mean(axis=-1)>.1).mean())}


def reference_landmarks(value: MotionRender) -> tuple[Array,list[dict[str,int]]]:
    """Fixed world points from a predeclared 3x3 screen grid of initial hits."""
    width,height=value.image.size
    forward=(REFERENCE.target-REFERENCE.eye)/np.linalg.norm(REFERENCE.target-REFERENCE.eye)
    right=np.cross(forward,REFERENCE.up)
    right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    points=[]
    pixels=[]
    for yf in [.25,.5,.75]:
        for xf in [.25,.5,.75]:
            x,y=int(xf*width),int(yf*height)
            t,_,status,_=value.diagnostic[y,x]
            if status != 1 or t<=0:
                continue
            uv=np.array([2*(x+.5)-width,2*(height-y-.5)-height])/height
            direction=forward+.6*(uv[0]*right+uv[1]*up)
            direction/=np.linalg.norm(direction)
            points.append(REFERENCE.eye+float(t)*direction)
            pixels.append({"x":x,"y":y})
    return np.array(points),pixels


def track_fields(phase: float,a: float,b: float,landmarks: Array) -> dict:
    p=parameters_at(phase,a,b)
    landmark_layers=np.stack([signed_field(landmarks,n,0.,p) for n in [11,12]],axis=1)
    # This point follows the changing marked branch, not a material wall.
    point=(mark_at(phase,a,b)+.01*(.8*REFERENCE.ex+.6*REFERENCE.e))[None,:]
    pulled,k,valid=inverse_branch(point,p)
    source_layers=np.array([signed_field(point,n,0.,p)[0] for n in [11,12]])
    target_layers=np.array([signed_field(pulled,n,0.,p)[0] for n in [12,13]])
    layer_error=np.abs(target_layers-source_layers/k[0])
    window_error=abs(float(np.min(np.abs(target_layers))-np.min(np.abs(source_layers))/k[0]))
    return {"phase":phase,"fixed_world_landmark_signed_layers":landmark_layers.tolist(),
            "chart_relative_point":point[0].tolist(),"inverse_point":pulled[0].tolist(),
            "inverse_admissible":bool(valid[0]),"forward_multiplier":float(k[0]),
            "source_signed_layers_11_12":source_layers.tolist(),
            "target_signed_layers_12_13":target_layers.tolist(),
            "layer_identity_max_abs_error":float(layer_error.max()),
            "window_identity_abs_error":window_error,
            "source_trace":trace(point,12,p),"target_trace":trace(pulled,13,p)}


def encode_video(cache: Path,video: Path,width: int,height: int,fps: int,frames: int) -> dict:
    subprocess.run(["ffmpeg","-y","-v","error","-framerate",str(fps),"-i",str(cache / "frame_%04d.png"),
                    "-frames:v",str(frames),"-c:v","libx264","-preset","medium","-crf","18",
                    "-pix_fmt","yuv420p","-movflags","+faststart",str(video)],check=True)
    probe=json.loads(subprocess.run(["ffprobe","-v","error","-select_streams","v:0",
                                    "-show_entries","stream=width,height,r_frame_rate,nb_frames,duration",
                                    "-of","json",str(video)],check=True,capture_output=True,text=True).stdout)
    stream=probe["streams"][0]
    assert stream["width"]==width and stream["height"]==height and int(stream["nb_frames"])==frames
    assert abs(float(stream["duration"])-frames/fps)<1e-6
    return stream


def clip(out: Path,cache: Path,trial: str) -> None:
    width,height,fps,frames=480,320,24,192
    a,b=AMPLITUDES[trial]
    cache.mkdir(exist_ok=True,parents=True)
    records=[]
    tracks=[]
    keyframes=[]
    previous: MotionRender | None=None
    first: MotionRender | None=None
    landmarks=np.empty((0,3))
    landmark_pixels=[]
    with Renderer(width,height,window_scene()) as renderer:
        renderer_info=renderer.info
        for index in range(frames):
            phase=index/frames
            value=render_phase(renderer,phase,a,b)
            value.image.save(cache / f"frame_{index:04d}.png")
            if first is None:
                first=value
                landmarks,landmark_pixels=reference_landmarks(value)
                value.image.save(out / "morphology_motion_poster.png")
            difference=temporal_change(previous,value) if previous is not None else None
            records.append({"frame":index,"time_seconds":index/fps,"render":value.record,
                            "change_from_previous":difference})
            tracks.append(track_fields(phase,a,b,landmarks))
            if index%24==0:
                keyframes.append((index,value))
            if index%16==0 or index==frames-1:
                (out / "morphology_motion_frames_progress.json").write_text(
                    json.dumps({"trial":trial,"frames":records},indent=2,allow_nan=False)+"\n")
                print(json.dumps({"frame":index,"total_frames":frames,"phase":phase,
                                  "coverage":value.record["coverage"],
                                  "camera_min_abs_field":value.record["camera_min_abs_field"]}),flush=True)
            previous=value
        endpoint=render_phase(renderer,1.,a,b)
    assert first is not None and previous is not None
    assert np.array_equal(np.asarray(first.image),np.asarray(endpoint.image))
    video=out / "morphology_motion_fixed_camera.mp4"
    stream=encode_video(cache,video,width,height,fps,frames)
    selection_reason=("Modest loop chosen after both predeclared amplitude pilots; it retains high foreground coverage and readable restructuring. Dense eye-sign scan by passage study found no crossings. Larger trial preserved; no per-frame retuning."
                      if trial=="modest" else
                      f"Explicit {trial} trial requested; a={a:g}, b={b:g}. No per-frame retuning; this is not the selected modest-loop evidence.")
    report={"trial":trial,"a":a,"b":b,"selection_reason":selection_reason,
            "width":width,"height":height,"fps":fps,"frames":records,"duration_seconds":8,
            "renderer":renderer_info,"scene_sha256":hashlib.sha256(window_scene().encode()).hexdigest(),
            "endpoint_image_equal_to_initial":True,"wrap_step_change":temporal_change(previous,first),
            "encoded_video_stream":stream,
            "scope":"Fixed world camera; direct independent frame renders; no temporal accumulation, image interpolation or crossfade. Unsigned field values are not physical clearance."}
    (out / "morphology_motion_frames.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    (out / "morphology_motion_tracks.json").write_text(json.dumps({"landmark_world_points":landmarks.tolist(),
        "landmark_pixels":landmark_pixels,"landmark_definition":"Fixed world points taken from initial approximate ray hits; these are not advected material points or certified exact roots.",
        "chart_relative_point_definition":"mark(s)+.01*(.8*ex+.6*e), tested with actual inverse branch and depth-window shift",
        "frames":tracks},indent=2,allow_nan=False)+"\n")
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",18)
    small=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
    sheet=Image.new("RGB",(4*width,70+2*(height+46)),(18,24,31))
    draw=ImageDraw.Draw(sheet)
    amplitude_label="a=b=.015" if trial=="modest" else f"a={a:g}; b={b:g}"
    draw.text((12,8),f"Eight-second continuous morphology: fixed world camera; {amplitude_label}; adjacent depths 11 and 12",font=font,fill=(235,240,244))
    draw.text((12,36),"One-second samples from the direct 24fps render. Phase changes geometry only; camera, material and lighting remain fixed.",font=small,fill=(175,191,202))
    for index,(frame,value) in enumerate(keyframes):
        x,y=index%4*width,70+index//4*(height+46)
        sheet.paste(value.image,(x,y))
        draw.text((x+9,y+height+3),f"t={frame/fps:.0f}s; phase={value.record['phase']:.3f}; foreground={value.record['coverage']['positive_hit']:.2%}",font=small,fill=(225,232,238))
        draw.text((x+9,y+height+24),f"k={value.record['k']:.6f}; r={value.record['r']:.6f}",font=small,fill=(225,232,238))
    sheet.save(out / "morphology_motion_contact_sheet.png")
    (out / "morphology_motion_frames_progress.json").unlink(missing_ok=True)


def persistent_depth_changes(a: MotionRender,b: MotionRender,
                             refined_a: MotionRender,refined_b: MotionRender) -> dict:
    """Same-pixel change agreement, not tracking material surface identities."""
    common=positive_hit(a.diagnostic) & positive_hit(b.diagnostic)
    common &= positive_hit(refined_a.diagnostic) & positive_hit(refined_b.diagnostic)
    ta,tb=a.diagnostic[:,:,0][common].astype(float),b.diagnostic[:,:,0][common].astype(float)
    ra,rb=refined_a.diagnostic[:,:,0][common].astype(float),refined_b.diagnostic[:,:,0][common].astype(float)
    standard=2*(tb-ta)/(ta+tb)
    tighter=2*(rb-ra)/(ra+rb)
    changed=np.abs(standard)>.02
    persists=(np.abs(tighter)>.02) & (np.sign(standard)==np.sign(tighter))
    std_event=positive_hit(a.diagnostic)!=positive_hit(b.diagnostic)
    tight_event=positive_hit(refined_a.diagnostic)!=positive_hit(refined_b.diagnostic)
    return {"common_all_four_fraction":float(common.mean()),
            "standard_depth_changes_over_2pct":int(changed.sum()),
            "changes_persisting_over_2pct_same_direction":int((changed & persists).sum()),
            "persistence_fraction":float(persists[changed].mean()) if changed.any() else None,
            "signed_depth_change_disagreement_abs":quantiles(np.abs(tighter-standard)),
            "standard_hit_events":int(std_event.sum()),
            "hit_events_persisting_under_refinement":int((std_event & tight_event).sum()),
            "hit_event_persistence_fraction":float(tight_event[std_event].mean()) if std_event.any() else None}


def temporal_controls(out: Path,cache: Path) -> None:
    clip_data=json.loads((out / "morphology_motion_frames.json").read_text())
    trial=clip_data["trial"]
    a,b=AMPLITUDES[trial]
    width,height,fps=clip_data["width"],clip_data["height"],clip_data["fps"]
    frames=clip_data["frames"]
    count=len(frames)
    # Four predeclared quarter-cycle intervals plus three largest image-change
    # intervals, separated by at least four frames from an existing selection.
    intervals=[0,48,96,144]
    ranked=sorted(range(1,count),key=lambda i:frames[i]["change_from_previous"]["encoded_rgb_mean_abs_change"],reverse=True)
    for end in ranked:
        start=end-1
        if all(abs(start-existing)>=4 for existing in intervals):
            intervals.append(start)
        if len(intervals)==7:
            break
    intervals.sort()
    standard: dict[int,list[MotionRender]]={}
    with Renderer(width,height,window_scene()) as renderer:
        for start in intervals:
            values=[render_phase(renderer,(start+offset)/count,a,b) for offset in [0.,.5,1.]]
            for offset,value in [(0,values[0]),(1,values[2])]:
                cached=np.asarray(Image.open(cache / f"frame_{start+offset:04d}.png"))
                assert np.array_equal(cached,np.asarray(value.image))
            standard[start]=values
    records=[]
    comparison_images=[]
    with Renderer(width,height,window_scene(refined=True)) as renderer:
        for start in intervals:
            refined=[render_phase(renderer,(start+offset)/count,a,b,refined=True) for offset in [0.,.5,1.]]
            original=standard[start]
            original_step=temporal_change(original[0],original[2])
            original_half=[temporal_change(original[0],original[1]),temporal_change(original[1],original[2])]
            refined_step=temporal_change(refined[0],refined[2])
            refined_half=[temporal_change(refined[0],refined[1]),temporal_change(refined[1],refined[2])]
            same_parameter=[temporal_change(s,t) for s,t in zip(original,refined)]
            normal_flags=[]
            for offset in [0.,.5,1.]:
                values=motion_values(width,height,(start+offset)/count,a,b,refined=True)
                values["uMode"]=5
                normals=renderer.render_float(values)
                normal_flags.append(float((normals[:,:,3]==2).mean()))
            record={"start_frame":start,"start_time_seconds":start/fps,
                    "phases":[(start+offset)/count for offset in [0.,.5,1.]],
                    "standard_24fps_step":original_step,"standard_48fps_halfsteps":original_half,
                    "refined_24fps_step":refined_step,"refined_48fps_halfsteps":refined_half,
                    "standard_rgb_total_variation_48_over_24":sum(v["encoded_rgb_mean_abs_change"] for v in original_half)/original_step["encoded_rgb_mean_abs_change"],
                    "refined_rgb_total_variation_48_over_24":sum(v["encoded_rgb_mean_abs_change"] for v in refined_half)/refined_step["encoded_rgb_mean_abs_change"],
                    "same_parameters_standard_vs_refined":same_parameter,
                    "persistent_depth_changes":persistent_depth_changes(original[0],original[2],refined[0],refined[2]),
                    "refined_render_records":[v.record for v in refined],
                    "refined_invalid_normal_fractions":normal_flags}
            records.append(record)
            if start in [0,96,intervals[-1]]:
                comparison_images.append((start,original[0],refined[0]))
            (out / "morphology_motion_temporal_progress.json").write_text(json.dumps(records,indent=2,allow_nan=False)+"\n")
            print(json.dumps({"temporal_interval":start,"rgb_step":original_step["encoded_rgb_mean_abs_change"],
                              "same_parameter_rgb_change":same_parameter[0]["encoded_rgb_mean_abs_change"],
                              "depth_change_persistence":record["persistent_depth_changes"]["persistence_fraction"]}),flush=True)
    change_count=sum(r["persistent_depth_changes"]["standard_depth_changes_over_2pct"] for r in records)
    persisted=sum(r["persistent_depth_changes"]["changes_persisting_over_2pct_same_direction"] for r in records)
    report={"trial":trial,"selection_rule":"Intervals starting at0,48,96,144 plus the three largest encoded-RGB-change intervals separated by >=4 frames; endpoints and true geometric midpoint rerendered at standard and tighter march settings.",
            "selected_start_frames":intervals,"coarse_fps":fps,"fine_fps":fps*2,
            "refinement":{"step_scale":.35,"pixel_tolerance_factor":.25,"minimum_tolerance":2.5e-8,"max_steps":1024},
            "endpoint_rerenders_equal_to_movie_sources":True,"intervals":records,
            "pooled_standard_depth_changes_over_2pct":change_count,
            "pooled_changes_persisting_same_direction":persisted,
            "pooled_depth_change_persistence":persisted/change_count,
            "scene_sha256":hashlib.sha256(window_scene().encode()).hexdigest(),
            "refined_scene_sha256":hashlib.sha256(window_scene(True).encode()).hexdigest(),
            "interpretation":"Repeated same-parameter renders isolate tolerance sensitivity; changes persisting under refinement are evidence of parameter-induced scene changes, not proof of exact physical occlusion. Midpoints sample the same path at double temporal rate; extra total variation can reflect real occlusion, shading, or unresolved sampling. No images are interpolated."}
    (out / "morphology_motion_temporal.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",18)
    small=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
    sheet=Image.new("RGB",(2*width,70+len(comparison_images)*(height+34)),(18,24,31))
    draw=ImageDraw.Draw(sheet)
    draw.text((12,8),"Same geometry and camera: standard march versus tighter march",font=font,fill=(235,240,244))
    draw.text((12,36),"Three selected moments; exact parameter values repeated. Left standard, right tighter.",font=small,fill=(175,191,202))
    for row,(start,original,refined) in enumerate(comparison_images):
        for col,value in enumerate([original,refined]):
            x,y=col*width,70+row*(height+34)
            sheet.paste(value.image,(x,y))
            draw.text((x+8,y+height+6),f"t={start/fps:.3f}s; foreground {value.record['coverage']['positive_hit']:.2%}",font=small,fill=(225,232,238))
    sheet.save(out / "morphology_motion_refinement_contact_sheet.png")
    times=np.array([v["time_seconds"] for v in frames])
    cover=np.array([v["render"]["coverage"]["positive_hit"] for v in frames])
    rgb=np.array([v["change_from_previous"]["encoded_rgb_mean_abs_change"] for v in frames[1:]])
    depth=np.array([v["change_from_previous"]["relative_depth_change"]["p95"] for v in frames[1:]])
    control_times=[]
    control_rgb=[]
    control_depth=[]
    for record in records:
        for phase,change in zip(record["phases"],record["same_parameters_standard_vs_refined"]):
            control_times.append(phase*8)
            control_rgb.append(change["encoded_rgb_mean_abs_change"]*100)
            control_depth.append(change["relative_depth_change"]["p95"]*100)
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
    axes[0].plot(times,100*cover,color="#345b77")
    axes[0].set(ylabel="Foreground (%)",ylim=(90,100))
    axes[1].plot(times[1:],100*rgb,color="#c66a37",label="Adjacent 24 fps frames: parameters change")
    axes[1].scatter(control_times,control_rgb,color="#345b77",s=25,label="Same parameters: tighter march")
    axes[1].set(ylabel="Encoded RGB MAE (%)")
    axes[1].legend(fontsize=9)
    axes[2].plot(times[1:],100*depth,color="#c66a37")
    axes[2].scatter(control_times,control_depth,color="#345b77",s=25)
    axes[2].set(xlabel="Physical loop time (seconds)",ylabel="p95 relative depth change (%)")
    for axis in axes:
        axis.grid(alpha=.2)
    fig.suptitle("Direct-render temporal diagnostics: morphology versus numerical sensitivity")
    fig.savefig(out / "morphology_motion_temporal.png",dpi=160)
    plt.close(fig)
    (out / "morphology_motion_temporal_progress.json").unlink(missing_ok=True)


def traversal_route(out: Path) -> tuple[Array,str]:
    source=out / "morphology_passages_static_s0000_n64_path.json"
    route=np.asarray(json.loads(source.read_text())["path_world"],dtype=float)
    assert route.shape==(99,3)
    assert np.max(np.abs(route[0]-REFERENCE.eye))<1e-14
    return route,hashlib.sha256(source.read_bytes()).hexdigest()


def route_eye(route: Array,phase: float) -> Array:
    from morphology_passages import polyline_at
    progress=phase*phase*(3-2*phase)
    return polyline_at(route,np.array([progress]))[0]


def traversal_pilot(out: Path) -> None:
    route,route_hash=traversal_route(out)
    a,b=AMPLITUDES["modest"]
    records=[]
    with Renderer(320,216,window_scene()) as renderer:
        for phase in [0.,.5,.75,1.]:
            eye=route_eye(route,phase)
            value=render_phase(renderer,phase,a,b,camera_eye=eye)
            records.append({"phase":phase,"eye":eye.tolist(),"render":value.record})
            print(json.dumps(records[-1]),flush=True)
    (out / "morphology_motion_traversal_pilot.json").write_text(json.dumps(
        {"route_sha256":route_hash,"records":records,
         "camera_path":"Exact baseline64 polyline, arc length, progress=s^2*(3-2s); fixed orientation -normal0/up=e0",
         "scope":"Endpoint/late-route diagnostic before full traversal; field proximity is not clearance."},indent=2,allow_nan=False)+"\n")


def traversal(out: Path,cache: Path) -> None:
    width,height,fps,frames=480,320,24,192
    cache=cache.parent / (cache.name+"_traversal")
    cache.mkdir(exist_ok=True,parents=True)
    route,route_hash=traversal_route(out)
    a,b=AMPLITUDES["modest"]
    records=[]
    keyframes=[]
    previous: MotionRender | None=None
    with Renderer(width,height,window_scene()) as renderer:
        renderer_info=renderer.info
        for index in range(frames):
            phase=index/frames
            eye=route_eye(route,phase)
            value=render_phase(renderer,phase,a,b,camera_eye=eye)
            value.image.save(cache / f"frame_{index:04d}.png")
            records.append({"frame":index,"time_seconds":index/fps,"path_progress":phase*phase*(3-2*phase),
                            "eye":eye.tolist(),"target":(eye-.1*REFERENCE.normal).tolist(),
                            "render":value.record,
                            "change_from_previous":temporal_change(previous,value) if previous is not None else None})
            if index%24==0:
                keyframes.append((index,value))
            if index%16==0 or index==frames-1:
                (out / "morphology_motion_traversal_progress.json").write_text(
                    json.dumps({"frames":records},indent=2,allow_nan=False)+"\n")
                print(json.dumps({"traversal_frame":index,"total_frames":frames,
                                  "coverage":value.record["coverage"],
                                  "camera_signed_layers":value.record["camera_signed_layers"]}),flush=True)
            previous=value
        endpoint_eye=route_eye(route,1.)
        endpoint=render_phase(renderer,1.,a,b,camera_eye=endpoint_eye)
    stream=encode_video(cache,out / "morphology_motion_traversal.mp4",width,height,fps,frames)
    report={"width":width,"height":height,"fps":fps,"duration_seconds":8,"trial":"modest","a":a,"b":b,
            "route_source":"morphology_passages_static_s0000_n64_path.json","route_source_sha256":route_hash,
            "route_vertices_sha256":hashlib.sha256(route.tobytes()).hexdigest(),
            "route_vertices":len(route),"route_length":float(np.linalg.norm(np.diff(route,axis=0),axis=1).sum()),
            "camera_path":"Exact piecewise-linear baseline64 polyline, arclength parameter s^2*(3-2s); no spatial smoothing",
            "camera_orientation":"Fixed direction -normal0 and up=e0; Target=Eye-.1*normal0",
            "morphology_phase":"s=j/192, j=0..191, same native loop as fixed-camera clip",
            "endpoint_render":{"eye":endpoint_eye.tolist(),"render":endpoint.record},
            "renderer":renderer_info,"scene_sha256":hashlib.sha256(window_scene().encode()).hexdigest(),
            "encoded_video_stream":stream,"frames":records,
            "scope":"Traversal follows the exact sampled/certificate-input centerline; certificate status is reported separately. Route is not a demonstrated crossing of a visually identified arch. Fixed-camera clip remains the principal morphology result."}
    (out / "morphology_motion_traversal.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",18)
    small=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
    sheet=Image.new("RGB",(4*width,70+2*(height+46)),(18,24,31))
    draw=ImageDraw.Draw(sheet)
    draw.text((12,8),"Eight-second traversal of the frozen polyline while the modest morphology loop runs",font=font,fill=(235,240,244))
    draw.text((12,36),"Fixed world viewing direction; globally eased arclength; no spatial smoothing. This route reaches a more open distant view.",font=small,fill=(175,191,202))
    for index,(frame,value) in enumerate(keyframes):
        x,y=index%4*width,70+index//4*(height+46)
        sheet.paste(value.image,(x,y))
        draw.text((x+8,y+height+4),f"t={frame/fps:.0f}s; foreground {value.record['coverage']['positive_hit']:.2%}",font=small,fill=(225,232,238))
        draw.text((x+8,y+height+25),f"Camera min abs field {value.record['camera_min_abs_field']:.6f} (not clearance)",font=small,fill=(225,232,238))
    sheet.save(out / "morphology_motion_traversal_contact_sheet.png")
    (out / "morphology_motion_traversal_progress.json").unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE / "evidence")
    parser.add_argument("--cache",type=Path,default=HERE.parents[3] / "morphology_motion_frames")
    parser.add_argument("--trial",choices=list(AMPLITUDES),default="modest")
    parser.add_argument("--stage",choices=["spec","pilot","clip","temporal","traversal-pilot","traversal"],default="spec")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    write_spec(args.out)
    if args.stage=="pilot":
        pilot(args.out)
    if args.stage=="clip":
        clip(args.out,args.cache,args.trial)
    if args.stage=="temporal":
        temporal_controls(args.out,args.cache)
    if args.stage=="traversal-pilot":
        traversal_pilot(args.out)
    if args.stage=="traversal":
        traversal(args.out,args.cache)


if __name__ == "__main__":
    main()
