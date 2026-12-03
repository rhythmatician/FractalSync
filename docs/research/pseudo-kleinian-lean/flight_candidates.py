"""Bounded, sampled selection of visible-opening flythroughs for issue #283.

SPDX-License-Identifier: GPL-3.0-only
This is an offline candidate search, never a clearance certificate. It evaluates
the existing signed_layers implementation at explicit camera-ball samples.
Exact time-domain enclosure is implemented separately in flight_enclosure.py.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from math import comb
from pathlib import Path
from typing import TypedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.optimize import brentq

from depth_window import window_scene
from morphology_motion import reference_frame, motion_values
from morphology_passages import signed_layers
from shell_policy import Renderer
from visible_recursion import Array, BASE, Parameters

HERE = Path(__file__).resolve().parent


class Segment(TypedDict):
    name: str
    duration: str
    position_controls: list[list[str]]
    native_controls: list[list[str]]


class Flight(TypedDict):
    schema: str
    name: str
    camera_radius: str
    segments: list[Segment]
    reference_pixel_top_left_480x320: list[int]
    reference_direction: list[float]
    travel_length: float


def bernstein(controls: Array, t: float) -> Array:
    degree = len(controls)-1
    weights = np.array([comb(degree,j)*t**j*(1-t)**(degree-j)
                        for j in range(degree+1)])
    return weights @ controls


def parameters_native(k: float, r: float) -> Parameters:
    """Existing native-chart formula, with all other literal parameters fixed."""
    frame = reference_frame()
    v = frame.rho/(k-1)
    constant = BASE.constant.copy()
    constant[0] = frame.m-(k+1)*v*r
    return replace(BASE, size=k*v*v*(1+r*r), constant=constant)


def ray_direction(pixel: tuple[int,int]) -> Array:
    frame = reference_frame()
    forward = -frame.normal
    right = np.cross(forward,frame.up)
    right /= np.linalg.norm(right)
    px,py = pixel
    uv = np.array([(2*(px+.5)-480)/320,(320-2*(py+.5))/320])
    direction = forward+.6*(uv[0]*right+uv[1]*frame.up)
    return direction/np.linalg.norm(direction)


def decimal_rows(values: Array) -> list[list[str]]:
    return [[repr(float(x)) for x in row] for row in values]


def make_flight(name: str, pixel: tuple[int,int], length: float,
                a: float, b: float, radius: str) -> Flight:
    frame = reference_frame()
    direction = ray_direction(pixel)
    endpoint = frame.eye+length*direction
    position = np.array([frame.eye]*3+[endpoint]*3)
    native0 = np.array([frame.k0,frame.r0])
    native1 = native0+np.array([(frame.k0-1)*a,b])
    native = np.array([native0,native0,native1,native1,native0,native0])
    return {"schema":"pseudo-kleinian-flight/1", "name":name,
            "camera_radius":radius,
            "segments":[{"name":"opening", "duration":"8",
                         "position_controls":decimal_rows(position),
                         "native_controls":decimal_rows(native)}],
            "reference_pixel_top_left_480x320":list(pixel),
            "reference_direction":direction.tolist(),"travel_length":length}


def sphere_directions() -> Array:
    axes = np.array([[x,y,z] for x in [-1,0,1] for y in [-1,0,1]
                     for z in [-1,0,1] if (x,y,z)!=(0,0,0)],dtype=float)
    axes /= np.linalg.norm(axes,axis=1)[:,None]
    i = np.arange(64)
    z = 1-2*(i+.5)/64
    angle = i*np.pi*(3-np.sqrt(5))
    fibonacci = np.stack([np.sqrt(1-z*z)*np.cos(angle),
                          np.sqrt(1-z*z)*np.sin(angle),z],axis=1)
    return np.vstack([axes,fibonacci])


def probe(flight: Flight, samples: int = 2049,
          control: str = "synchronized") -> dict:
    segment = flight["segments"][0]
    position = np.array(segment["position_controls"],dtype=float)
    native = np.array(segment["native_controls"],dtype=float)
    radius = float(flight["camera_radius"])
    directions = sphere_directions()
    offsets = np.vstack([np.zeros((1,3)),directions*radius,directions*(radius/2)])
    minima = np.full(2,np.inf)
    violations = invalid = 0
    first_failure = None
    minimum_record = None
    for t in np.linspace(0.,1.,samples):
        eye = bernstein(position,float(t))
        phase = 0. if control=="static" else float(t)
        if control=="earlier":
            phase = min(1.,float(t)+.15)
        k,r = bernstein(native,phase)
        fields = signed_layers(eye+offsets,parameters_native(float(k),float(r)))
        local = fields.values.min(axis=0)
        if local.min()<minima.min():
            minimum_record = {"time_fraction":float(t),"native_fraction":phase,
                              "eye":eye.tolist(),"values":local.tolist()}
        minima = np.minimum(minima,local)
        bad = ~fields.valid | (fields.values<=0).any(axis=1)
        violations += int(bad.sum())
        invalid += int((~fields.valid).sum())
        if bad.any() and first_failure is None:
            j = int(np.flatnonzero(bad)[0])
            first_failure = {"time_fraction":float(t),"native_fraction":phase,
                             "sample_index":j,"sample_point":(eye+offsets[j]).tolist(),
                             "values":fields.values[j].tolist()}
    numerical_radial_zero = None
    if first_failure is not None:
        t0 = float(first_failure["time_fraction"])
        native_fraction = float(first_failure["native_fraction"])
        center = bernstein(position,t0)
        endpoint = np.array(first_failure["sample_point"],dtype=float)
        k,r = bernstein(native,native_fraction)
        parameters = parameters_native(float(k),float(r))
        center_values = signed_layers(center[None,:],parameters).values[0]
        end_values = np.array(first_failure["values"],dtype=float)
        eligible = (center_values>0) & (end_values<0)
        if eligible.any():
            layer = int(np.flatnonzero(eligible)[0])
            def radial_value(fraction: float) -> float:
                point = center+fraction*(endpoint-center)
                return float(signed_layers(point[None,:],parameters).values[0,layer])
            fraction = float(brentq(radial_value,0.,1.,xtol=1e-14))
            point = center+fraction*(endpoint-center)
            numerical_radial_zero = {"depth":11+layer,"time_fraction":t0,
                "native_fraction":native_fraction,"camera_center":center.tolist(),
                "radial_fraction":fraction,"world_point":point.tolist(),
                "distance_from_camera":float(np.linalg.norm(point-center)),
                "signed_residual":radial_value(fraction),
                "bracket_values":[float(center_values[layer]),float(end_values[layer])],
                "scope":"Conventional floating-point root refinement, not an exact root enclosure or a proof that the field is continuous across every intervening stopping branch."}
    return {"name":flight["name"],"control":control,"radius":radius,
            "time_samples":samples,"samples_per_time":len(offsets),
            "sampled_points":samples*len(offsets),
            "sphere_sample_directions":len(directions),
            "radial_shells":[0.,radius/2,radius],
            "signed_layer_minima":minima.tolist(),"violating_samples":violations,
            "invalid_samples":invalid,"sampled_clean":violations==0,
            "first_failure":first_failure,"numerical_radial_zero":numerical_radial_zero,
            "minimum_record":minimum_record,
            "scope":"Finite samples of center, half-radius and full-radius shells; no claim between points, between times, or throughout the ball interior."}


def write_json(path: Path,value: dict) -> None:
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def candidates(out: Path) -> list[Flight]:
    flights = [make_flight("wider_opening",(314,97),.6,.003,.003,"0.002"),
               make_flight("near_original_opening",(315,111),.6,.006,.006,"0.0015")]
    for f in flights:
        write_json(out/f"flight_candidates_{f['name']}.json",f)
    return flights


def search(out: Path,samples: int) -> None:
    flights = candidates(out)
    records=[]
    for flight in flights:
        for control in ["synchronized","static","earlier"]:
            record=probe(flight,samples,control)
            records.append(record)
            print(json.dumps(record),flush=True)
            write_json(out/"flight_candidates_probes.json",{
                "scope":"Bounded candidate selection only; independent time-domain enclosure required.",
                "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "selection_context":{"original_reference_pixels":[[315,115],[200,181]],
                    "bounded_static_neighborhood":{"x_start":299,"x_stop_inclusive":332,"x_step":3,
                        "y_start":91,"y_stop_inclusive":112,"y_step":3,
                        "pixel_count":96,"radius":.002,"ray_length":.6,
                        "arclength_samples":601,"sphere_directions":26,
                        "sample_clean_rays":19},
                    "interpretation":"Exploratory search notes explain candidate choice. This report's fully reproducible records are the selected candidates and their matched controls, not a global optimization or clearance result."},
                "earlier_control":"Same native curve evaluated at min(1,t+.15); this is a timing stress comparison, not a proposed smooth endpoint schedule.",
                "candidates":flights,"records":records})


def visual_identification(out: Path,flight: Flight) -> None:
    """Show the reference pixel, ray-aligned view, and sampled foreground rim."""
    frame = reference_frame()
    direction = np.array(flight["reference_direction"])
    right = np.cross(direction,frame.up)
    right /= np.linalg.norm(right)
    up = np.cross(right,direction)
    position = np.array(flight["segments"][0]["position_controls"],dtype=float)
    native = np.array(flight["segments"][0]["native_controls"],dtype=float)
    # Probe results locate the initial foreground constriction near .04-.05.
    # This single plane illustrates that neighborhood, not a wall or a global
    # minimum-clearance claim. Static and moving panels use identical points.
    plane_distance = .045
    crossing = float(brentq(lambda t: float(np.linalg.norm(bernstein(position,t)-frame.eye))-plane_distance,0.,1.))
    grid = np.linspace(-.018,.018,241)
    uu,vv = np.meshgrid(grid,grid)
    center = frame.eye+plane_distance*direction
    points=center+uu[:,:,None]*right+vv[:,:,None]*up
    k,r=bernstein(native,crossing)
    values=signed_layers(points.reshape(-1,3),parameters_native(float(k),float(r))).values.reshape(241,241,2)
    static_values=signed_layers(points.reshape(-1,3),parameters_native(frame.k0,frame.r0)).values.reshape(241,241,2)
    fig,axes=plt.subplots(1,4,figsize=(20,5),constrained_layout=True)
    original=np.asarray(Image.open(out/"morphology_motion_poster.png"))
    axes[0].imshow(original)
    px,py=flight["reference_pixel_top_left_480x320"]
    axes[0].scatter([px],[py],s=100,facecolors="none",edgecolors="#ff4080",linewidths=1.5)
    axes[0].annotate(f"Selected ray ({px},{py})",(px,py),xytext=(20,28),
                     color="white",arrowprops={"arrowstyle":"->","color":"#ff4080"})
    axes[0].set(title="Original reference camera",xticks=[],yticks=[])
    with Renderer(320,216,window_scene()) as renderer:
        uniforms=motion_values(320,216,0.,0.,0.)
        uniforms.update(Eye=frame.eye,Target=frame.eye+.1*direction,Up=up,uMode=0)
        image=renderer.render(uniforms)
        axes[1].imshow(image)
        axes[1].plot(160,108,"+",color="#ff4080",markersize=12)
        axes[1].set(title="Same eye, looking along selected ray",xticks=[],yticks=[])
        renderer_info=renderer.info
    for ax,fields,title in [(axes[2],static_values,"Static morphology"),
                            (axes[3],values,f"Synchronized morphology, t={crossing:.4f}")]:
        ax.contourf(uu,vv,(fields>0).all(axis=2),levels=[-.5,.5,1.5],colors=["#eadce2","#edf4f8"])
        for layer,color in [(0,"#d64f87"),(1,"#25a8bc")]:
            if fields[:,:,layer].min()<=0<=fields[:,:,layer].max():
                ax.contour(uu,vv,fields[:,:,layer],levels=[0],colors=[color],linewidths=1.)
        circle=plt.Circle((0,0),float(flight["camera_radius"]),fill=False,color="black")
        ax.add_patch(circle)
        ax.plot(0,0,"+",color="black")
        ax.set(title=title+f"\nPlane at ray distance {plane_distance:g}",
               xlabel="Local transverse coordinate",ylabel="Local vertical coordinate",aspect="equal")
    fig.suptitle(f"{flight['name']}: visible ray identification and sampled aperture section\nMagenta: depth 11; cyan: depth 12; circle: requested camera radius. Contours are numerical.")
    fig.savefig(out/f"flight_candidates_{flight['name']}_identity.png",dpi=130)
    plt.close(fig)
    write_json(out/f"flight_candidates_{flight['name']}_identity.json",{
        "flight":flight,"plane_distance":plane_distance,"plane_center":center.tolist(),
        "plane_right":right.tolist(),"plane_up":up.tolist(),
        "plane_half_extent":.018,"plane_resolution":241,
        "camera_plane_crossing_time_fraction":crossing,
        "native_at_crossing":[float(k),float(r)],
        "near_pose":(frame.eye+.02*direction).tolist(),
        "far_pose":(frame.eye+.065*direction).tolist(),
        "renderer":renderer_info,
        "scope":"Visible opening identification and a 2D field section; no certified root positions, topology, or clearance. No claim the section is a globally closed arch."})


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"evidence")
    parser.add_argument("--stage",choices=["specs","search","identity"],default="specs")
    parser.add_argument("--samples",type=int,default=2049)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.stage=="search":
        search(args.out,args.samples)
    else:
        flights=candidates(args.out)
        if args.stage=="identity":
            for flight in flights:
                visual_identification(args.out,flight)


if __name__=="__main__":
    main()
