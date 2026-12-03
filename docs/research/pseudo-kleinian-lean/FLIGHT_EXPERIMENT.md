# A deliberate flight through a morphing lattice opening

Issue #283, continuing the [morphology and passage experiment](MORPHOLOGY_FOLLOWUP.md).
The [eight-second movie](evidence/flight_opening.mp4) follows a smooth camera path
through a selected visible gap in the recursive lattice. The camera looks along
travel. Its radius-0.0015 swept ball is excluded from both finite zero surfaces
throughout the synchronized morph. Holding the morphology static instead puts
an actual depth-11 surface inside that same camera ball at 1.68359375 seconds.

These are conventional exact-real interval arguments for the declared finite
geometry. They are separate from the existing conditional Lean theorems and
from shader floating-point correctness. The rendering controls still show
significant numerical sensitivity.

![Samples from the completed direct-rendered flight](evidence/flight_contact_sheet.png)

## Selected opening and camera path

The target is pixel `(315,111)` in the original 480×320 reference camera, four
pixels above the earlier selected sightline `(315,115)`. It identifies a visible
gap above the foreground lattice. The opening is not a fully enclosed arch.
The ray-aligned initial camera centers this gap, passes the near lattice during
roughly seconds 2–3.5, then reaches a more open view of distant recursive columns.

The selected transverse reference plane is 0.045 world units along the ray.
The camera crosses it at approximately 1.765 seconds. The identity figure shows
the original selected pixel, the initial ray-aligned view, and static/morphing
signed-layer contours on that same plane. Contours are sampled visual evidence;
the continuous camera certificate is independent of their resolution.

![Opening identity and matched transverse sections](evidence/flight_candidates_near_original_opening_identity.png)

The authoritative experiment specification is
[`flight_opening_spec.json`](evidence/flight_opening_spec.json). Its decimal
control coordinates are interpreted as exact rationals by the encloser and by
the renderer's state evaluator. Let `u=t/8`, and let `p0`, `p1` be the declared
endpoints. The six position control points are `[p0,p0,p0,p1,p1,p1]`, giving

\[
p(u)=p_0+(p_1-p_0)(10u^3-15u^4+6u^5).
\]

The segment length is approximately 0.6 world units. Velocity and acceleration
vanish at both endpoints. Its interior speed is positive because the normalized
progress derivative is `30u²(1-u)²`. The camera therefore has a fixed forward
direction along this straight spatial path, with smooth acceleration and
deceleration. No spline shortcuts, corners, or lateral detours are introduced.
At the zero-velocity endpoints, the first nonzero control chord supplies the
one-sided viewing direction. The reference up vector is projected orthogonally
to forward; the minimum sampled projected-up norm is 0.9850311.

The native coordinate controls are `[q0,q0,q1,q1,q0,q0]`, so

\[
q(u)=(k(u),r(u))=q_0+10u^2(1-u)^2(q_1-q_0).
\]

The coordinates return to their initial value with zero endpoint velocity.
Their peak displacement is `5/8` of the raised-control displacement. Thus the
actual maximum `r` excursion is approximately **0.00375**, not 0.006 or the
earlier sinusoidal loop's 0.03. The maximum sampled/analytic native ranges are
approximately `k ∈ [1.1268922430,1.1273680889]` and
`r ∈ [0.02257876894,0.02632876894]`. Only the existing chart-derived `Cx` and
`Size` change; the zero-offset depth-11/12 geometry and its stopping rules stay
the same.

## Continuous synchronized camera certificate

[`flight_enclosure.py`](flight_enclosure.py) proves a bound by computation for
the camera and morphology at the **same time**:

\[
\forall t\in[0,8],\quad
\overline B(p(t),0.0015)\cap
\bigl(Z_{11}(k(t),r(t))\cup Z_{12}(k(t),r(t))\bigr)=\varnothing.
\]

This differs from the earlier polyline certificate, which covered every route
point at every parameter on an independent morph loop. Changing the relative
camera/morph timing changes the present claim and requires a new check.

The new verifier applies exact rational de Casteljau subdivision to both curves
over the same dyadic time intervals. A ball containing all spatial control
points contains their entire Bezier curve by convexity; adding the requested
camera radius contains the swept camera. Native control-coordinate hulls give
outward `(k,r)` intervals. The original orbit encloser then checks the product
of these bounds, including every feasible inner stopping branch. Subdivision
tightens both bounds together. An unprocessed or unsuccessful cell is unknown,
never an accepted camera pose or a certified collision.

The [final report](evidence/flight_opening_enclosure.json) records:

| Quantity | Result |
| --- | ---: |
| Camera radius | 0.0015, or 7.5 times the earlier route radius |
| Time cells evaluated | 255 |
| Accepted leaves | 128 |
| Maximum subdivision depth | 12 |
| Exact accepted time measure | 1 |
| Unknown or unprocessed leaves | 0 |

Every accepted leaf retains its time interval, enclosing ball, native parameter
intervals, terminal ranges and guard bounds. Source/specification hashes bind
the report to its inputs. The requested radius is a successful lower bound for
this shot, not a maximum-clearance calculation or a broad navigation guarantee.

The independent [Bezier checks](flight_enclosure_checks.py) compare exact
subdivision against independently evaluated Bernstein polynomials, check convex
hulls and swept balls, verify shared endpoints and synchronized restrictions,
and exercise invalid inputs, exhausted budgets, a known free eye, and an exact
wall witness. These are implementation checks, not a Lean verification of the
Python program.

## Static geometry intersects the chosen camera ball

The sampled candidate search evaluates 2,049 times and 181 spatial points per
time. For this selected shot at radius 0.0015, the synchronized case has no
sampled sign violations; freezing the native coordinates at their initial value
has 82. Advancing the same native motion by 0.15 normalized time also passes
the sampled checks. The chosen schedule is therefore not claimed to be unique
or optimal. These sample counts alone do not prove clearance or intersection,
especially because the stopped terminal field can jump.

[`flight_static_control.py`](flight_static_control.py) turns one numerical
static-contact proposal into a conventional exact-real existence argument. At
exact normalized time `431/2048`, or **1.68359375 seconds**, it establishes:

1. A short rational bracket has endpoint distances between approximately
   **0.0014610771 and 0.0014610801** from the exact camera center. Exact squared
   distance comparisons place both endpoints strictly inside radius 0.0015;
   convexity places the entire bracket there.
2. Outward depth-11 terminal intervals have opposite signs, approximately
   `+4.2027705e-9` and `-4.2027685e-9`.
3. The whole bracket excludes the outer floor and bailout guards and has the
   same inner stopping count, 5. All preceding inner norm bounds are below
   2.144, safely below the stopping threshold 10.
4. The fixed-count field is continuous on the bracket, including clamp,
   absolute-value, sorting, reflection, and radial-branch interfaces. Positive
   outer normalization preserves signs. The intermediate value theorem yields
   an actual depth-11 zero inside the camera ball.

The [static-control report](evidence/flight_static_control.json) preserves exact
endpoints, squared distances, interval signs and guard bounds. Numerical root
data only proposes the bracket; interval acceptance does not rely on the
floating-point root residual.

Together, the two continuous arguments show that the chosen finite-radius
flight clears the morphing geometry but intersects the frozen geometry. They do
not establish collision of the point-camera center, a visible shader collision,
opening a sealed wall, or a change in global free-space topology.

## Movie and matched-pose morphology controls

[`flight_render.py`](flight_render.py) evaluates the same exact Bezier controls
before converting state to binary floating-point uniforms. Camera orientation,
shader arithmetic, and finite-tolerance rendered hits remain outside the
exact-real clearance argument.

The movie contains **240 direct 480×320 frames at 30 fps**, plus a separately
checked final endpoint. There is no crossfade, temporal accumulation, optical
flow, or interpolated image. Mesa llvmpipe rendered the experiment offline;
encoded 30 fps is not a target-GPU performance measurement.

| Full-clip measurement | Result |
| --- | ---: |
| Foreground coverage | 84.1217–98.7923% |
| Primary-ray frame-pixels | 36,864,000 |
| Unresolved frame-pixels, total | 149 |
| Largest unresolved count in one frame | 48 at frame 83, or 0.03125% |
| Nonfinite or zero-distance hit frames | 0 |

At five matched camera poses, a second rendering holds morphology at its
initial coordinates. The endpoint images match exactly. At 2, 4 and 6 seconds,
mean absolute normalized RGB differences are 10.1616%, 5.4599% and 4.6356%.
The foreground rim visibly repositions near the crossing; later differences
are subtler changes in the distant structures. These are image comparisons,
not physical-motion percentages or independent clearance certificates.

![Matched poses with synchronized and frozen morphology](evidence/flight_motion_controls.png)

## Temporal controls expose remaining renderer sensitivity

The control intervals begin at frames `[0,60,83,89,98,120,180]`: four
quarter-cycle anchors plus three separated high-change intervals. They include
the worst unresolved frame. Each has true half-step states at 60 fps and
standard/tighter renders of identical endpoints. Every repeated standard
endpoint exactly matches its movie source PNG.

Tighter settings use step scale 0.35, pixel tolerance factor 0.25, minimum
tolerance `2.5e-8`, and 1,024 steps. Across the 21 matched states, standard/tighter
RGB mean absolute differences range from **3.6716% to 6.9231%**, median 4.9838%.

The pooled fraction of selected same-pixel depth changes above 2% that retain
direction and threshold under refinement is **92.5766%**. Its distribution
matters:

| Interval start | Standard depth changes above 2% | Fraction persisting under refinement |
| --- | ---: | ---: |
| 0 | 84 | 0% |
| 60 | 90,905 | 94.46% |
| 83 | 91,494 | 95.17% |
| 89 | 94,255 | 94.91% |
| 98 | 87,011 | 94.97% |
| 120 | 5,342 | 9.73% |
| 180 | 4,335 | 3.34% |

The aggregate is dominated by the large changes during passage. Many smaller
populations of large depth changes at the eased start and later views are
numerically unstable. The aggregate alone must not be presented as general
temporal convergence.

True half-step samples increase measured RGB total variation by factors
1.213–1.517 at standard settings and 1.319–1.542 at tighter settings. The tighter
march also leaves **171 unresolved pixels at frame 83**, versus 48 at standard
settings, and 291 unresolved frame-pixels across its 21 controls. Smaller steps
consume more of the fixed step budget. No invalid normals were detected.

The [temporal report](evidence/flight_temporal.json) and comparison below support
the deliberate geometric passage while identifying a separate rendering task.
They do not establish a flicker-free or numerically converged renderer.

![Identical-state standard and tighter renderer comparisons](evidence/flight_refinement_contact_sheet.png)

## Reproduce and validate

Use the [existing Linux EGL/OpenGL, FFmpeg and Python setup](MOTION_EXPERIMENT.md#reproduction-and-scope).
The exact encloser, static control, and their rational arithmetic checks use the
Python standard library. From the repository root:

```sh
.venv/bin/python docs/research/pseudo-kleinian-lean/flight_enclosure_checks.py
.venv/bin/python docs/research/pseudo-kleinian-lean/flight_enclosure.py docs/research/pseudo-kleinian-lean/evidence/flight_opening_spec.json --leaves --output docs/research/pseudo-kleinian-lean/evidence/flight_opening_enclosure.json
.venv/bin/python docs/research/pseudo-kleinian-lean/flight_static_control.py docs/research/pseudo-kleinian-lean/evidence/flight_opening_spec.json
.venv/bin/python docs/research/pseudo-kleinian-lean/flight_render.py --spec docs/research/pseudo-kleinian-lean/evidence/flight_opening_spec.json --stage pilot
.venv/bin/python docs/research/pseudo-kleinian-lean/flight_render.py --spec docs/research/pseudo-kleinian-lean/evidence/flight_opening_spec.json --stage clip
.venv/bin/python docs/research/pseudo-kleinian-lean/flight_render.py --spec docs/research/pseudo-kleinian-lean/evidence/flight_opening_spec.json --stage motion-controls
.venv/bin/python docs/research/pseudo-kleinian-lean/flight_render.py --spec docs/research/pseudo-kleinian-lean/evidence/flight_opening_spec.json --stage temporal
```

Retain the clip PNG cache for the repeated-endpoint temporal checks. `--cache`
and `--out` can isolate a reproduction. Candidate selection and the alternative
wider opening remain in `flight_candidates.py` and `flight_candidates*` evidence.
The alternative's radius-0.002 interval attempt is preserved as inconclusive;
radius 0.0015 succeeds. All final source/specification/helper hashes are recorded,
and the final H.264 file passes full decoding and frame-count/rate/duration checks.

The next engineering question is stable rendering at a defined performance
budget: marching/hit refinement, shading and sampling need separate controls.
This shot supplies a concrete motion sequence and a declared exact-real geometry
against which those changes can be compared without changing the choreography.
