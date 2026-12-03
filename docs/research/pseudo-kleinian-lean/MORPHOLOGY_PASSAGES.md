# Sampled routes persist while particular visible openings close

The two-depth window retains a sampled route from the reference camera to the
forward boundary layer of the local box throughout all tested native-coordinate
morph phases. That does not make every visible opening a persistent passage.
Two rays selected from actual openings in the reference rendering are clear in
the static signed-field samples, but cross the component surfaces during the
modest morph. A longer route around those barriers remains sample-clean.

The distinction is material: the fixed eye can remain on the same signed side,
a chosen straight corridor can close, and another route can remain connected,
all in the same continuously parameterized family. This study measures those
three questions separately. Its voxel distances and dense point checks are
**not certified Euclidean clearance**. Any continuous tube certificate is a
separate result; the script below does not prove one. That separate calculation
has now completed for the modest loop and the exact frozen baseline route:
all 98 segment tubes exclude both finite zero sets at radius 0.0002 throughout
the exact native ellipse. See [the enclosure experiment](ENCLOSURE_EXPERIMENT.md)
for the continuous result and its exact-real/IEEE boundary.

![Connectivity, resolution dependence, and persistent routes](evidence/morphology_passages_summary.png)

## Shared geometry and parameter path

The study imports the frozen helpers in
[`morphology_motion.py`](morphology_motion.py) and uses the same
[`morphology_motion_spec.json`](evidence/morphology_motion_spec.json) as the
rendering experiment. The camera and coordinate frame stay fixed in world
space. The fields are the original signed zero-offset fields at outer depths
11 and 12, including their original finite inner geometry. Their unsigned
minimum is the rendered window.

For phase `s` in `[0,1]`, the shared loop is

\[
k(s)=1+(k_0-1)\bigl(1+a\sin(2\pi s)\bigr),\qquad
r(s)=r_0+b\bigl(1-\cos(2\pi s)\bigr).
\]

The chart changes only `Cx` and `Size`. The remaining geometry parameters,
including the transverse Julia components, are fixed. The tested paired
amplitudes are `a=b=0`, `0.0075`, `0.015`, `0.03`, and `0.04`. The initial
phase grid is `j/8`, including closure at 1. Later eye and persistent-route
checks use 257 phases.

The fixed local frame is

\[
x=x_0+u\,e_x+v\,e+q\,n,
\]

where `e_x` is the reflected axis, `e` is the marked transverse direction, and
`n=cross(e_x,e)`. The sampled box is `[-0.2,0.2]³` in these coordinates. The
eye is at `(0,0,0.1)`. The forward target is an accepted cell adjoining the
`q=-0.2` face, with its center satisfying `|u|,|v|≤0.15`.

The stored route ends at that cell's **center**, not the mathematical box face.
For the frozen 64³ route, its final normal coordinate is `q=-0.196875`, or
`0.003125` inside the face. The endpoint is
`[1.8479962915038335, 0.4181049865575635, 0.8407298106466619]` in world coordinates.

## What the graph actually measures

[`morphology_passages.py`](morphology_passages.py) evaluates both signed fields
with one shared outer orbit. A deterministic check compares that implementation
with two independent calls to the existing original-field transcription at
128 points in a nonzero morph phase; the asserted maximum discrepancy is below
`2e-14`.

Each candidate voxel is sampled at its eight corners and center. It is accepted
for one signed region only if every sample has the same two-component sign
vector, both requested outer depths execute, both fields are finite, and the
inversion floor is untouched. The camera belongs to the `(+,+)` region in all
reported samples. Other sign vectors are separate regions of the complement;
they are not declared to be physically solid merely because a sign is negative.

Face-sharing accepted cells form a six-neighbor graph. The script records
connected components, the component containing the camera, which box faces that
component touches, and whether it reaches the forward target. It then computes
a widest path whose weight is the Euclidean distance from each accepted cell
center to the nearest rejected cell center.

This weight is an **EDT grid proxy**. Rejected cells include mixed-sign samples,
other signed regions, and unresolved cells. The calculation also has no
knowledge of obstacles outside the sampled box. It is neither the distance to
the exact zero set nor a lower bound on camera clearance. No heuristic DE value
is used as an occupancy threshold or converted into a radius.

The centerline of each extracted graph path is checked again at quarter-cell
spacing, including the short connection from the exact eye to the selected cell
center. Later persistent-route checks use a maximum spacing of `0.00025`.
Same-sign endpoints, corners, midpoints, or quarter points still cannot exclude
an unresolved zero crossing between them. This remains sampled connectivity.

## Per-phase connectivity and resolution dependence

All 37 amplitude/phase cases at 48³ connect the camera's sampled component to
the forward target. The baseline is counted once; each of the four nonzero
amplitudes is sampled at nine phases. All extracted paths pass their additional
quarter-cell sign checks. The recorded vertex and center queries execute both
outer depths without a floor activation or nonfinite field. These results are
in [`morphology_passages_sweep.json`](evidence/morphology_passages_sweep.json).

Baseline and selected narrow cases were refined through 96³. Connectivity does
not flip in these tests, but the widest-path proxy changes substantially:

| Case | 32³ | 48³ | 64³ | 96³ |
|---|---:|---:|---:|---:|
| Baseline | 0.053033 | 0.041667 | 0.042390 | 0.040397 |
| `a=b=0.015`, phase `0.625` | 0.037500 | 0.038188 | 0.037500 | 0.037500 |
| `a=b=0.04`, phase `0.625` | 0.012500 | 0.016667 | 0.019764 | 0.021246 |
| `a=b=0.04`, phase `0.75` | 0.027951 | 0.025000 | 0.018750 | 0.018162 |

Every entry is the rejected-cell-center distance proxy, in world-coordinate
units. The values are not physical passage radii. Their upward and downward
changes are one reason to avoid treating a single voxel resolution as a
clearance result. Sources:
[`morphology_passages_baseline.json`](evidence/morphology_passages_baseline.json)
and [`morphology_passages_refine.json`](evidence/morphology_passages_refine.json).

Even at the static reference, the number of accepted `(+,+)` components changes
from 1 to 5 to 17 to 80 as resolution increases from 32³ through 96³. The large
camera component remains connected, while smaller regions become resolved or
the sampling classification changes. No voxel is accepted in another sign
region at these baseline resolutions. That does not establish absence of
narrow negative regions. These component counts cannot yet classify the exact
topology or establish a parameter-space partition into true topological regimes.

## A frozen route versus a route selected for the whole morph

The frozen baseline route has 99 vertices including the exact eye and length
`0.6116626587736529`. It travels toward one side of the local box before
advancing, so it is a **detour through the sampled complement**, not a claim
that one particular foreground aperture stays open. The exact point order is
preserved in
[`morphology_passages_static_s0000_n64_path.json`](evidence/morphology_passages_static_s0000_n64_path.json).

Two different checks are applied to this same polyline:

1. The complete route is sampled at maximum spatial spacing `0.00025`, at each
   of 257 fixed morph phases. This asks whether a single route persists.
2. The camera traverses the polyline at constant arc-length speed while morph
   phase advances from 0 to 1. This particular space-time trajectory is sampled
   at 1,025 positions. It is a different question from persistence of every
   route point at every phase.

| Paired amplitude | Fixed-route phases containing a violation, out of 257 | Violating samples on the synchronized traversal, out of 1,025 |
|---|---:|---:|
| 0 | 0 | 0 |
| 0.0075 | 0 | 0 |
| 0.015 | 0 | 0 |
| 0.03 | 80 | 19 |
| 0.04 | 117 | 2 |

The larger loops therefore invalidate this particular baseline route, even
though the independently rerouted graph remains connected at every pilot
phase. The different counts in the two columns are expected: a moving camera
visits only one route point at each phase. Source:
[`morphology_passages_fixed_route.json`](evidence/morphology_passages_fixed_route.json).

The failures are not only a component-label change. At representative failing
phases, 20 signed-field crossings were numerically located along the route for
each larger amplitude. Their maximum absolute field residuals are below
`6e-16`. These are numerical root refinements, not certified root enclosures
or distance-error estimates. Source:
[`morphology_passages_route_crossings.json`](evidence/morphology_passages_route_crossings.json).

Intersecting accepted cell sets across 17 phases produces alternative fixed
routes. The modest route has length `0.7238835450`; the larger route has length
`0.7405502117`. Both pass the subsequent 257-phase dense spatial check and the
1,025-sample synchronized traversal with zero sampled violations. Thus the
larger amplitude does not require dynamic replanning in this sampled study;
choosing a different fixed route suffices. Source:
[`morphology_passages_corridor_n48.json`](evidence/morphology_passages_corridor_n48.json).

The canonical `polyline_at` helper preserves the piecewise-linear path and
parameterizes it by arc length. A smoother interpolation would describe a
different spatial path and needs its own checks. The `0.0002` radius in route
metadata is a requested target for a separate interval study, not clearance
inferred from the grid proxy.

![Transverse sections around the frozen route](evidence/morphology_passages_route_sections.png)

The contours above are computed on a two-dimensional sampling surface around
the frozen route. They show where the two component zero contours meet that
surface. A blank region of the figure does not exclude walls away from this
particular transverse section.

## Actual visible-opening rays: the negative result

The rendering study supplied two reference-image rays, using the same fixed
480×320 camera. Pixel coordinates below use a top-left origin. The first is
selected from the background mask after erosion by two pixels; the second has
a distant reported first hit. Those renderer classifications are heuristic,
so both rays are checked independently against the signed fields.

Each ray is sampled from distance 0 through `0.6` at spacing `0.0001`, giving
6,001 spatial points. At the static reference, both layers remain positive
along both rays. The result changes as the geometry morphs:

| Reference ray | Static sampled crossing | Modest `0.015`: failing pilot phases out of 9 | Larger `0.04`: failing pilot phases out of 9 |
|---|---|---:|---:|
| Background opening, pixel `(315,115)` | None detected | 6 | 4 |
| Long-hit opening, pixel `(200,181)` | None detected | 7 | 7 |

For the modest loop, the first ray contains a violating sample as close as
`0.0375` from the eye at phase `0.75`. The second contains one at `0.0367` at
phase `0.625`. The eye itself remains on the positive side of both layers.
First-entry roots are also numerically refined where the sign changes. Complete
directions, phase records, execution traces and root residuals are retained in
[`morphology_passages_apertures.json`](evidence/morphology_passages_apertures.json).

These are failed **persistent straight corridors**, not evidence that the
whole space disconnects. The detour results above answer the latter local
sampled question. No alternative timing or family of new rays was searched
after these two candidates failed; this is a bounded follow-up to visible
openings, including the negative results.

## The stationary eye is a separate, weaker test

At the fixed eye, neither signed layer changes sign in 257 phase samples for
any tested amplitude. The smallest sampled signed values are:

| Paired amplitude | Depth 11 minimum | Depth 12 minimum |
|---|---:|---:|
| 0 | 0.014276 | 0.015558 |
| 0.0075 | 0.011826 | 0.009701 |
| 0.015 | 0.009700 | 0.004388 |
| 0.03 | 0.006029 | 0.003583 |
| 0.04 | 0.003926 | 0.003380 |

These are field values, not distances. They show that a stationary-eye sign
test can pass while a nearby direct corridor fails. Source:
[`morphology_passages_camera.json`](evidence/morphology_passages_camera.json).

## Reproduction and scope

Use the [motion experiment's setup](MOTION_EXPERIMENT.md#reproduction-and-scope),
including the local requirements file with SciPy and matplotlib. The sampled
geometry computations use NumPy/SciPy; rendering the companion clips additionally
requires the documented Linux EGL/OpenGL and FFmpeg setup.

From the repository root:

```sh
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_passages.py --stage all
```

Individual stages are `camera`, `baseline`, `sweep`, `refine`, `routes`,
`corridor`, `apertures`, and `figures`. Specific grid stages accept `--sizes`;
`all` uses the frozen reference resolutions. Route stages consume the baseline
64³ polyline. Compressed grids preserve the baseline and refinement masks and
distance proxies; JSON files preserve parameters, traces, paths, failures and
source hashes. The experiment imports the shared floating-point path helper;
it does not change any renderer or runtime implementation.

The finite-window Lean theorem identifies the exact zero set with a finite
union for its exact-real fields. It does not certify these floating-point
sample classifications. All accepted sampled paths execute both requested
outer depths; the inner field retains its original adaptive stopping behavior.
This sampled study alone does not verify continuous zero exclusion between
samples, a swept camera body, a conservative ray-marching step, parameter
intervals, or the IEEE implementation. The separately linked enclosure supplies
the continuous tube result only for the stated exact-real modest-loop case.
Connected sampled graphs and stable foreground coverage cannot substitute for
that enclosure argument.
