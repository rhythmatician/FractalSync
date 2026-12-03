# Continuous morphology and an exact-route traversal

The two-depth construction now has an actual eight-second morphology clip:
[**192 directly rendered frames at 24 fps, 480×320**](evidence/morphology_motion_fixed_camera.mp4).
Only the native chart parameters vary. The camera, lighting, material, terminal
offset, and depth window remain fixed. There is no temporal accumulation,
crossfade, or interpolated image between geometry samples.

Across the clip, foreground coverage remains **95.466% to 99.484%**. The scene
changes from aligned lattice walls to bent and interleaved structures while
retaining openings and deeper visible layers. The controls support substantial
parameter-induced scene changes, but numerical shading sensitivity remains
visible in the measurements. This is a research clip, not a claim of flicker-free
rendering or a finished music-driven controller.

![One-second samples from the direct morphology clip](evidence/morphology_motion_contact_sheet.png)

## Shared path and amplitude choice

[`morphology_motion.py`](morphology_motion.py) exports the exact numerical path
helpers used by the passage study. The explicit parameters, reference world
frame, and trial amplitudes are recorded in
[`morphology_motion_spec.json`](evidence/morphology_motion_spec.json).

With phase `s ∈ [0,1]`, the closed excursion is

\[
k(s)=1+(k_0-1)\left[1+a\sin(2\pi s)\right],\qquad
r(s)=r_0+b\left[1-\cos(2\pi s)\right].
\]

The reference chart values are approximately
`k₀=1.1268922430225832`, `r₀=0.022578768943496443`. The changing literal shader
parameters are

\[
C_x=m-\frac{(k+1)\rho r}{k-1},\qquad
K=\frac{k\rho^2(1+r^2)}{(k-1)^2},
\]

where `m=2*CSize.x`, `ρ=||(Cy,Cz)||`, and all other geometry parameters remain
fixed. The window uses zero terminal offset and depths 11 and 12. The first
render exactly reproduces the established reference view after float32 uniform
conversion.

Two amplitudes were rendered at phases `0,1/8,…,1`, with the same 320×216 camera:

| Trial | a=b | Sampled foreground range | Minimum sampled marked z-fold margin |
|---|---:|---:|---:|
| Modest | 0.015 | 96.094–99.637% | 0.053115 |
| Larger | 0.040 | 93.348–99.996% | 0.028238 |

Both trials resolve all pilot rays, have complete recorded windows, and return
pixel-for-pixel to the initial image at phase 1. Both eye-layer fields remain
positive at these samples. The larger loop reorganizes the scene more strongly.
The modest loop was selected for the first clip because the structures remain
easier to follow while changing visibly. No per-frame adjustment was applied.

The passage study's independent 257-phase eye scan also finds no eye-layer sign
crossings. Its original fixed route remains sampled-valid for the modest loop;
the larger loop needs a different route. An alternate longer sampled route
exists for the larger loop, so failure of the original route must not be
interpreted as loss of connectivity. See the passage evidence, especially
[`morphology_passages_camera.json`](evidence/morphology_passages_camera.json) and
[`morphology_passages_fixed_route.json`](evidence/morphology_passages_fixed_route.json).

![Both predeclared amplitude trials](evidence/morphology_motion_pilot_contact_sheet.png)

## Strict marked-branch margins and actual field tracking

The selected clip spans `k ∈ [1.1249888594,1.1287956267]` and
`r ∈ [0.0225787689,0.0525787689]`. Its sampled literal parameters span
`K ∈ [1.03493309,1.09527614]` and `Cx ∈ [1.90815639,1.97016493]`.

The analytic marked point is evaluated at every frame. The smallest measured
margins over the 192 frames are:

| Condition at the marked point | Minimum margin |
|---|---:|
| Positive x-fold branch | 0.957316 |
| y remains inside its fold | 0.755818 |
| z remains inside its fold | 0.053115 |
| Active inversion, `K−||fold(x*)||²` | 0.118084 |
| Folded radius squared above the `1e−30` floor | 0.916848 |
| Outer infinity-norm bailout margin | 58.0051 |

The maximum fixed-point residual is `6.14e−16`. These frame samples are numerical
evidence; any full parameter-box certificate is a separate result.

[`morphology_motion_tracks.json`](evidence/morphology_motion_tracks.json) records
two distinct tracking experiments. Nine world-space landmarks are taken from a
predeclared 3×3 grid of initial approximate ray hits. Their positions remain
fixed while both signed layer values change over the loop. These are neither
advected material points nor certified exact wall roots.

A second point follows the moving marked branch at
`x*(s)+.01*(.8*ex+.6*e)`. Its actual inverse is tested with the current literal
parameters. All 192 inverse steps satisfy the branch tests. The source and
target execute the required 12 and 13 stages, and the maximum signed-layer and
window recurrence error is `2.633e−16` for the depth shift 11–12 to 12–13.
This connects the moving chart to the actual finite fields; it does not claim
same-depth invariance of the rendered scene.

## Full-clip diagnostics

The camera's smallest absolute signed-layer value remains at least 0.00438795.
That number is a normalized field value, not physical clearance.

The clip contains 29,491,200 primary-ray frame-pixels. There are 32 unresolved
frame-pixels in total, with a maximum of 12 in one frame. No frame has a
nonfinite or zero-distance hit. Every recorded last primary-ray field
evaluation has both requested window candidates. These diagnostics do not trace
every secondary shadow/AO sample.

The eight-second period is sampled at `s=j/192`, `j=0,…,191`. A separately
rendered endpoint at `s=1` equals the initial image exactly. The final-to-first
frame change is retained in the JSON, so closure is checked as a normal temporal
step rather than implemented with a crossfade. The encoded MP4 has exactly 192
frames and an eight-second duration.

## Separating morphology from numerical sensitivity

Seven physical frame intervals receive additional controls. Four start at
frames 0, 48, 96, and 144. Three more are selected by largest encoded-RGB change,
with at least four frames between selected starts. The resulting starts are
`[0,48,96,144,155,159,163]`; this rule and all measurements are preserved in
[`morphology_motion_temporal.json`](evidence/morphology_motion_temporal.json).

For each interval, both endpoints and the true geometric midpoint are rendered
at the original settings and at tighter settings: step scale 0.35, pixel
tolerance factor 0.25, minimum tolerance `2.5e−8`, and 1024 steps. The midpoint
samples the same physical path at 48 fps. The standard endpoint rerenders equal
the corresponding movie source frames exactly.

At identical parameters and camera poses, standard-versus-tighter encoded-RGB
mean absolute differences range from **2.32% to 3.79%**, with median 2.42%.
Adjacent 24 fps morphology frames differ by roughly 6.3–9.5% over the clip.
These are measurements on tone-mapped RGB values, not independent noise
variances; subtracting one from the other would not identify a physical-motion
percentage. The measurements use the uncompressed source PNGs rather than the
lossily encoded H.264 frames. Relative depth change here means
`2|t₂−t₁|/(t₁+t₂)` on rays that hit in both compared frames.

Among standard same-pixel depth changes above 2% on pixels hit in all four
endpoint renders, **88.36% remain above 2% with the same direction** under
refinement. This is an agreement statistic. It supports parameter-driven depth
reorganization, while leaving a meaningful fraction of edge-ray behavior
sensitive to numerical settings. It is not a verified fraction of physical
occlusion events.

Adding true half-step samples increases measured RGB total variation by
12.5–20.9%. The tighter marcher gives similar increases, approximately
13.0–20.7%. Thus the extra sub-frame variation does not disappear under this
refinement. It can include real occlusion and shading changes as well as finite
sampling effects; it does not establish continuous rendered images merely from
the smooth native-coordinate path.

Across the 21 tighter control frames there are 46 unresolved frame-pixels in
total, at most nine in one frame. No invalid normal was detected, and all
recorded windows are complete. The broad structures survive refinement, while
the 2–4% same-parameter RGB differences show why the clip should not be described
as numerically settled or flicker-free.

![Temporal measurements and same-parameter numerical controls](evidence/morphology_motion_temporal.png)

![Selected identical-parameter standard/tighter comparisons](evidence/morphology_motion_refinement_contact_sheet.png)

## Traversal along the frozen passage route

A second [eight-second MP4](evidence/morphology_motion_traversal.mp4) follows the
exact 99-vertex baseline route from
[`morphology_passages_static_s0000_n64_path.json`](evidence/morphology_passages_static_s0000_n64_path.json).
The route's world-space length is 0.61166266. It starts at the reference eye and
ends in the grid's forward boundary layer, at local normal coordinate
`−0.196875`, slightly inside the domain face at `−0.2`.

Camera progress along arclength is `s²(3−2s)`, while morphology continues on the
same modest loop with phase `s`. Viewing direction stays `−normal₀` and up stays
`e₀`; `Target=Eye−.1*normal₀`. No spatial smoothing moves the camera off the
checked polyline. The route still has corners; smoothing them would change the
path that the passage study and any interval certificate checked.

The traversal has 192 directly rendered 480×320 frames at 24 fps. Its foreground
coverage ranges from **82.430% to 99.654%**. All primary rays resolve, no
nonfinite or zero-distance hit occurs, and all recorded windows are complete.
Both signed fields stay positive at the sampled camera positions, with minima
0.00526372 and 0.00129173. These are field values, not Euclidean clearance.

The route reaches a more open, distant view. Median hit depth grows from about
0.0533 at the start to 1.992 at the final encoded frame, and the endpoint view
has 83.244% foreground. This is useful traversal evidence, while the fixed-camera
clip remains the principal experiment isolating morphology.

The exact route source hash and vertex-array hash are recorded with each frame's
eye, target, phase, coverage, field values, and temporal changes in
[`morphology_motion_traversal.json`](evidence/morphology_motion_traversal.json).
The rendered camera remains on the centerline supplied to the separate tube
certificate. The [completed interval calculation](ENCLOSURE_EXPERIMENT.md)
excludes both exact-real zero sets from every radius-0.0002 segment tube at
every point of the modest native loop. It uses the same route source hash.
That result is independent of the movie's timing, and does not certify the
float32 uniforms, shader evaluation, or finite-tolerance rendered hits. Render
statistics alone establish neither a continuous tube result nor a broadly
navigable volume.

The traversal should also be distinguished from crossing a visually selected
arch. Two opening rays identified in the reference image are sign-consistent
through distance 0.6 in the static sampled checks, but their straight corridors
intersect a layer at six of nine and seven of nine pilot phases respectively
during the modest morphology loop. First-entry roots are refined to signed-field
residuals below `9e−16` in
[`morphology_passages_apertures.json`](evidence/morphology_passages_apertures.json).
The frozen detour route avoids that sampled failure. Those opening-ray failures
do not contradict the detour result; the full distinctions are documented in
[`MORPHOLOGY_PASSAGES.md`](MORPHOLOGY_PASSAGES.md).

![Traversal samples on the exact frozen polyline](evidence/morphology_motion_traversal_contact_sheet.png)

## Reproduction and scope

The rendering harness uses the [Linux Mesa EGL/OpenGL setup](../fractal-family-screening/README.md#run-the-experiment)
from the earlier family screening, with FFmpeg and ffprobe on `PATH`.
Contact-sheet generation also expects DejaVu Sans at
`/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf`. Install the experiment's Python
dependencies into the project venv; these include matplotlib and SciPy as well
as the earlier NumPy/Pillow dependencies. The interval-only calculation and its
independent checks use the Python standard library and do not need the renderer.

From the repository root:

```sh
.venv/bin/python -m pip install -r docs/research/pseudo-kleinian-lean/requirements.txt
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_motion.py --stage pilot
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_motion.py --stage clip --trial modest
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_motion.py --stage temporal
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_motion.py --stage traversal
```

The clip stage uses FFmpeg to encode its independently rendered PNG frames.
The cache is outside the repository by default and can be overridden with
`--cache`; keep it until the temporal stage has checked the source endpoints.
The committed deliverables contain the final MP4s, contact sheets, JSON evidence,
one poster, and source code. Disposable pilot stills and progress snapshots are
excluded.

The renderer is Mesa llvmpipe. No target-GPU frame rate, perceptual music mapping,
infinite-depth result, or conservative distance guarantee is claimed. The next
rendering question is how to reduce the measured numerical sensitivity while
retaining the recursive openings; smooth parameter formulas alone do not answer
that question.
