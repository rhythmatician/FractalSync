# Native FractalSync projects

This is the implemented native authoring workflow. Start with an empty project,
author its controls, and reopen it without a recorded Lateralus score or recovery
evidence. The existing Lateralus editor remains available for reconstructing that
performance. Its overlay JSON is a different document and is not silently imported.

New native v7 projects store one authored sensitivity path in **Scale and Twist** coordinates.
The timeline edits those two projections and displays signed signal contributions
as stacked areas above the editable baseline. Crossover RMS can drive either
coordinate, with automation on the route depth. Selecting a node opens a persistent
Mandelbrot editing view of the actual compiled path. The sensitivity metric determines the intrinsic spline construction. **Shore
permeability** sets its positive sensitivity floor and can be automated or driven
by an audio source. Both coordinate lanes edit the same coupled spline. Older
projects retain their saved geometry, coordinates and modulation semantics.

Seven presentation controls, the permeability planning control, authored control sources, low/mid/high
crossover RMS, persistent routes, and an authored tempo/meter map remain
available. Automation uses nodes and freely movable Bézier control points in
each parameter's natural geometry: linear values, logarithmic zoom, unwrapped
rotation or the intrinsic Map Surface. The compiler derives acceleration and
jerk from neighboring controls and reconciles C³ joins. Ordinary editing does
not require derivative-family selectors or saved jerk settings. Preview and
exports execute the same Rust plan.

This implements a reference-playback authoring workflow. Live score following,
confidence and cue progression, a general processor graph, and the full shader
parameter registry remain separate work. It does not complete #300, #308, #320,
#326 or #327 merely by exposing additional native controls.

## Run the workspace

From the repository root, with Rust and Node installed:

```sh
cargo build -p runtime_core --bin fractalsync_project
node scripts/project/serve.mjs --project-dir ./native-projects --port 3192
```

Open `http://127.0.0.1:3192`. The server binds only the loopback interface. The
project directory is the destination of **Save** and **Save as** and the source
of the saved-project list. It is a normal directory that can be backed up or moved.
Use another directory with `--project-dir` when desired.

Audio decoding requires `ffmpeg` and `ffprobe` on PATH. Authored control sources,
editing, saving and portable export of projects with available assets work without
audio decoding. For video export and browser integration checks:

```sh
npm --prefix frontend ci
frontend/node_modules/.bin/playwright install chromium
```

On Windows, invoke `frontend\node_modules\.bin\playwright.cmd install chromium`.
`PLAYWRIGHT_EXECUTABLE_PATH` can select an already installed compatible Chromium.
The host advertises video export only when a browser executable and FFmpeg are
available. `FRACTALSYNC_PROJECT_BIN` can select a release or relocated Rust binary.

For interactive Map editing, use an optimized build:

```sh
cargo build -p runtime_core --release --bin fractalsync_project
FRACTALSYNC_PROJECT_BIN=target/release/fractalsync_project node scripts/project/serve.mjs --project-dir ./native-projects
```

In PowerShell, set `$env:FRACTALSYNC_PROJECT_BIN = "target/release/fractalsync_project.exe"`
before running the same Node command. The default binary selection remains the
debug build, so choosing a release binary is explicit.

## File menu and editing

| Operation | Behavior |
| --- | --- |
| New | Creates a fresh project ID, seven constant presentation controls, a positive Shore permeability control, one constant sensitivity-based Scale/Twist Map position, a 120-quarter-note/minute 4/4 reference map, empty route/source/asset/marker lists and an explicit duration. |
| Open | Opens a saved project, a selected `.fractalsync` file, or a portable ZIP. Rust validates and compiles a candidate before replacing the current document. |
| Save | Writes the complete authored document to the chosen project directory. The dirty flag clears after the atomic file replacement succeeds. |
| Save as | Writes another named file, preserving object identities. A conflicting filename requires explicit replacement or a different name. |
| Recover unsaved project | Restores the last recovery revision independently of the last explicit save, including a still-bundled portable media source. |
| Export portable project | Collects all declared assets, verifies exact bytes, and downloads a relocatable `.fractalsync.zip`. |
| Export performance | Downloads evaluated timestamped frames produced by the same Rust runtime used by preview. |
| Export video | Renders the Rust performance frames through the same Julia shader adapter as preview, then encodes MP4 with FFmpeg. |

New/Open prompt when they would discard unsaved work. Invalid input, failed media
relinking, canceled dialogs and failed saves preserve the active document. An
external change to an open saved file is detected before replacement; Save As
keeps both versions. Browser navigation warns while the document is dirty.

Select a destination, an authored source, a route depth or an eligible DSP
control to use the shared inspector. **Constant** has no nodes. **Automate**
creates Bézier automation in the parameter's natural coordinate. Selecting a
node reveals thin handle lines with square control points. Drag a square in
both time and value, or edit its time and physical value numerically. The
incoming and outgoing handles share a tangent slope; moving one changes the
other's slope without changing its time reach. The two reaches remain
independent. Curvature depends on the neighboring controls, so extending a
handle at the same slope can change acceleration without changing the node's
instantaneous velocity. Source and route selection refer to the saved control;
they do not create another copy of its curve.

Existing envelopes and explicit Hermite curves retain their original evaluator.
**Convert to Bézier handles** is an explicit, undoable edit that preserves nodes
and tangent velocities but reconstructs higher derivatives and the intervening
curve. Existing Hermite numeric fields remain under **Legacy Hermite values**
for compatibility. They are not the normal Bézier authoring interface.

For the Map, **Constant** stores one shared anchor and **Automate** creates
two endpoint anchors. The Scale and Twist inspectors edit the coordinates of
the same node IDs and times. Retained `c_path` projects instead show their original
Real and Imaginary projections. Moving either timeline projection recalculates the
geometric path and its signal contributions. A Map control point is a point on
the same surface, with a saved time. The paired controls share an intrinsic
tangent velocity, determined by their geodesic displacements and time reaches;
they need not form a straight line in the flat Mandelbrot projection.

Select a c node to show its neighboring path segments on a Mandelbrot raster.
The view stays open while a node remains selected. Thin lines and square grips
show the node's incoming and outgoing control points. The view displays the
actual compiled path, so the projection of an intrinsic curve is visible while
editing either timeline component. Fit and Zoom change the viewport without
changing the project.

The Map view supports dragging a node's Real/Imaginary position together at
fixed time. Timeline
node dragging changes time and one position component; timeline handle dragging
changes its saved time and one component of its surface position. Dragging a Map
square moves both spatial components while keeping that control's time fixed.
The other handle is coupled through the intrinsic tangent and retains its own
time reach. Alt-dragging a selected Map node pulls out a spatially collapsed
control whose square initially coincides with the node. Control points shape
the curve; the curve is not required to pass through them.

The preview viewport stays fixed for a gesture. Pointer movement asks Rust
to compile a draft and return both path projections and stack boundaries. The
solid path is authored; the dashed overlay is the resolved driven position.
Release commits a valid edit as one undo operation and keeps the selected-node
view open. Escape or pointer cancellation discards the draft. Failed geometry edits leave
the installed project unchanged. Missing audio leaves the authored path visible
and does not invent a driven overlay.

Nodes have stable identities. Numeric edits, individual/group dragging,
undo/redo, deletion and double-click insertion modify the document. For Bézier
automation, **Add at playhead** samples the current position and tangent, then
rebuilds the adjoining controls and their C³ reconciliation. A clicked value
replaces the sampled position. This insertion is an authored reshape, not an
exact de Casteljau split of the compiled curve. Retained Hermite curves have
their separate analytic split operation, described below. The timeline ruler
seeks independently of node selection. Markers label structure and do not
truncate or own automation.

The **Musical time map** section edits tempo and meter event lists. Transport
shows seconds, bar/beat, meter and tempo, and accepts a quarter-note seek position.
The timeline remains a seconds/physical-value projection, with logarithmic
vertical display for zoom. The Bézier inspector shows projected seconds and
physical values even when the saved clock is quarter notes or values are stored
as logarithms. Rust supplies mappings, node/control projections and evaluated traces;
the browser does not implement another clock or spline evaluator.

New connections start at zero depth so adding a route preserves the current
output, including parameters already at a bound. Set its depth to introduce
modulation. Routes remain configured at zero depth and while bypassed. Their
depth parameter can itself have Bézier automation or a retained older curve. Route changes
and all other document edits pause playback. This version does not claim
continuous live retargeting while editing.

For audio: import a recording and add an RMS or experimental rhythmic source.
For RMS choose a band and calibration gain; for rhythm choose a temporal
frequency range and confidence threshold. Connect the source to a parameter,
then **Prepare audio analysis**.
Use the same recording for the sources and audible preview when assessing sync.
The selected playback asset is a workspace preference; source bindings explicitly
name the audio they analyze. Video export currently supports one source recording
and refuses multiple-recording projects rather than inventing a mix.

## Persistent representation

An ordinary `.fractalsync` file is UTF-8 JSON. Keeping a single authored document
makes one atomic save sufficient and keeps diffs inspectable. Large media stays
outside that JSON. No database or custom binary container is required to edit a
small document efficiently.

| Field | Meaning |
| --- | --- |
| `format`, `version` | `"fractalsync"`, `7`: document syntax and schema. |
| `engine_version` | `"fractalsync-project/7"`: interpretation and supported runtime behavior. |
| `id`, `title` | Persistent project identity and display name. |
| `duration_seconds` | Positive finite playback extent in song seconds. It also bounds curve continuation and validation. |
| `instrument` | `{"kind":"julia","scale_twist_path":{...}}` in new projects. This and retained `c_path` are mutually exclusive. With neither path, the instrument uses the original Cartesian scalar lanes. |
| `routing` | `choreography_routing::Document` with `version: 2`, including parameters, source descriptors, persistent routes and route-depth parameters. |
| `transport` | Versioned reference tempo/meter events. It maps song seconds to fractional quarter notes without changing the audio sample clock. |
| `source_bindings` | Executable provider definition for each source ID. Every source has exactly one provider. |
| `assets` | Stable IDs, display names, media types, exact-byte SHA-256 hashes, byte lengths and optional relative locations. |
| `markers` | Stable marker IDs, labels and times. |
| `workspace` | Optional JSON object for selection, timeline viewport and audible-preview selection. It has no effect on Rust parameter evaluation. |

The file is validated by `runtime-core/src/project.rs`. Rust owns the schema,
defaults, source contracts, route composition, curve evaluation and export values.
Node owns local files, uploads, decoding and process lifecycle. Browser JavaScript
owns interaction, timeline geometry and shader bindings. There is no JavaScript
spline or modulation evaluator.

The three version fields have different jobs: native document schema `7`,
native engine interpretation `fractalsync-project/7`, and routing contract `2`.
The embedded reference map separately declares `project-transport/1`. Unknown
source types, dangling identities, duplicate persistent IDs, unsupported
units/clocks and invalid bounds are rejected before a candidate replaces the
session. Missing or invalid active sources prevent a resolved frame; they are
not silently interpreted as silence. Zero-depth and bypassed routes can still
evaluate without their source.

### Executable parameter registry

`runtime-core/src/project_registry.rs` defines the native capabilities under
`native-parameters/6`. The session returns descriptors, including stable IDs,
units, physical limits, preferred editor ranges, defaults, supported authoring
forms, evaluation rate and the actual renderer or processor target. The
surface instrument retains these seven presentation parameters; new v7 sensitivity
projects also store the permeability planning input:

| Parameter ID | Stored unit | Route composition | New-project default |
| --- | --- | --- | --- |
| `camera.zoom` | `zoom_factor` | `multiply_one_plus` | `1.35` |
| `color.brightness` | `brightness` | `add` | `0.4` |
| `camera.center_real` | `complex_coordinate` | `add` | `0` |
| `camera.center_imag` | `complex_coordinate` | `add` | `0` |
| `camera.rotation` | `radians` | `add` | `0` |
| `color.palette_phase` | `turns` | `add` | `0` |
| `color.saturation` | `normalized_scalar` | `add` | `1` |
| `map.shore_permeability` | `unitless` | `multiply_one_plus` | `0.5` |

Zoom and permeability compose positive one-plus route contributions using the existing indexed
multiplicative evaluator. Other controls use the indexed additive evaluator.
Route-depth units follow the descriptor: additive position, angle and color
controls use their destination units, while zoom, permeability and the legacy brightness
contract use `unitless` depths. Presentation controls bind to the native Julia shader adapter. Permeability
binds to the intrinsic path compiler and is exposed as a `map_geometry` target.

Supported `bounds` are validation limits. `preferred_bounds` choose an initial
editor viewport; they do not clamp, wrap or restrict the saved curve. A project
may narrow an instrument control's bounds and disable its automation or
modulation eligibility, but cannot relabel its ID, owner, unit, composition or
coordinate to acquire different runtime semantics. Rotation and palette phase
remain unwrapped, preserving multiple turns. This registry covers the native
preset's implemented scalar inputs, not every uniform or feature of the full
Julia shader.

New projects also expose `julia.scale` and `julia.twist` as `map_projection`
targets. Both permit automation and signal modulation, but neither appears in
`routing.parameters`: the shared surface path owns their only authored baseline.
The routing engine uses derived zero-baseline adapters to evaluate signed offsets;
those adapters are never saved. Scale depth is `unitless` natural-log scale, and
Twist depth is `radians`. New projects start at the chart image of
`c = [-0.745, 0.186]`.

Retained `c_path` projects expose their original four entries: Real/Imaginary
`map_projection` targets and signal-only Scale/Turn `map_drive` targets. Their
route depths remain `complex_coordinate`. The document representation determines
which contract is active; a route cannot acquire new semantics merely by keeping
the same `julia.scale` spelling with the wrong unit.

### Sensitivity choreography and Shore permeability

The **Julia choreography** section keeps Scale, Twist and Shore permeability
together. Select a Scale or Twist node to edit its shared position and handles;
use the landmark picker to choose the camera's tracked point of interest. Camera
zoom and rotation keep their existing authored controls. Preview, arbitrary
seeking, performance export and video export use the same compiled native path
and landmark tracking.

Permeability is the positive regularization floor $\epsilon$ itself. It is
edited logarithmically, defaults to `0.5`, and has supported bounds
`[0.001, 100]` with an initial editor range `[0.05, 5]`. For the implemented
marked-response model,

$$
K_\epsilon(c)=(\rho_B(c)^4+\epsilon^4)^{-1/4},
\qquad G_\epsilon=K_\epsilon^2 I,
\qquad K_\epsilon\leq 1/\epsilon.
$$

Increasing permeability lowers the modeled sensitivity ceiling. This field is
separate from signed Shore distance and inside/outside classification. Its
operational continuation is not a claim of globally certified maximum-Julia
sensitivity or constant visible pixel speed.

**Automate** gives the control the same scalar Bézier editor as zoom, including
musical-clock authoring. Authored control sources and prepared crossover RMS can
route into it with multiplicative one-plus contributions and an automated depth.
Active permeability route depth bounds must remain strictly above `-1`, so the
factor stays positive for every source value in `[0,1]`. There is no trajectory
saturation; only log/exp roundoff at a scalar bound is removed. Unsupported bounds or failed solves reject the entire edit.

Rust evaluates the exact composed control and its first derivative inside the
intrinsic solver. Each handle polygon uses the instantaneous metric at its node;
the interior integration uses the time-varying family of spatial connections
$\Gamma(c,t)$. Cartesian jerk includes $\partial_t\Gamma$ as well as the
spatial directional derivative. This is a kinematic planning convention with
version `native-permeability/1`, not an added force model. The solver includes
scalar knots, audio reconstruction knots and tempo boundaries in its integration
mesh. It then checks endpoint jets, step doubling and dense-output error. No
render-frame samples become the automation or timing authority.

Changing permeability can change the route and its progression while retaining
node identities, positions and musical times. Two saved handle points that were
paired under the old metric may cease to share a tangent. A geometry edit keeps
the outgoing handle and both time reaches, and reprojects the incoming handle
under the new metric when necessary. Ordinary incoming-handle edits still keep
the handle being dragged and update its opposite. Node moves, inserts and
retiming use the same instantaneous metric. These adjustments are part of the
validated document transaction and are visible to the editor and Undo history.
Fresh ready documents are validated, not silently repaired. Adoption of a saved
fixed-sensitivity project initializes the new control from its existing floor;
a value outside the supported control range is refused explicitly.

Audio preparation is a geometry dependency when a route drives permeability.
An unprepared project still exposes an authored baseline for editing but refuses
performance frames. Preparation recompiles the path using the exact C³ RMS
reconstruction and invalidates any dependent landmark atlas. If it reprojects a
handle, the host publishes the changed document as a dirty revision before save
or export. Preparation is a batch transaction: a later decoding or solver failure
restores the previous compiled project, prepared media and draft exactly.
Repeated preparation is stable. Compiled evaluation uses the captured
prepared source; a conflicting supplied sample is rejected. Cache identities
include the control, routes, source recipes, prepared audio and transport.

Manual edits use the editor's pause, compile and install transaction. Authored
and routed permeability changes evolve throughout playback. The causal live
retargeting interface and learned Player migration retain their separate
contracts; this editor does not reinterpret historical force-model outputs.

### Scale/Twist chart and finite signal composition

`instrument.scale_twist_path` has version `scale-twist-map-path/1`, chart
`julia-scale-twist/1`, a seconds or quarter-note clock, the same `geometry`
configuration used by the Map solver, and shared nodes. An interior node is:

```json
{
  "id": "anchor",
  "time": 2,
  "scale_twist": [-0.1, -3.1],
  "incoming": {"time": 1.5, "scale_twist": [-0.1, -3.1]},
  "outgoing": {"time": 2.5, "scale_twist": [-0.1, -3.1]}
}
```

No duplicate complex node, independently authored scalar curve, sampled trace,
or compiled coefficient cache is persisted. The runtime converts these controls
to the existing `map-path/3` solver chart and uses the same intrinsic construction
below. A geometry change therefore remains separate from a coordinate change.

The chart follows the marked fixed-point research in
[PR #331](https://github.com/rhythmatician/FractalSync/pull/331):

\[
m(c)=1-\sqrt{1-4c},\qquad S=-\log|m|,\qquad T=-\arg m,
\]

with principal square root, `Re(m) < 1`, and `|m| > 1`. On this marked repelling
domain the positive real multiplier ray is absent. Version 1 uses its continuous
real angle lift `-2π < T < 0`, centered at `T = -π` for negative real multipliers.
A path crossing the negative real multiplier axis therefore has no principal-angle
jump. Inputs are never wrapped into this interval or switched to another branch.
Scale is a natural logarithm, not a positive scale factor or camera zoom.

The inverse is

\[
m=e^{-S-iT},\qquad c=\frac{m(2-m)}4.
\]

The checks `S < 0` and `-2π < T < 0` are necessary but not sufficient. The inverse
also checks the multiplier half-plane, finite numerical support, and whether the
rounded c remains on the marked repelling chart. Sensitivity paths require finite
`Re(c) < 0`; retained raster paths also keep their `|c| < 2` limit. Whole-span c hulls must conservatively
certify the baseline's marked repelling domain even when there are no routes.
This remains a numerical certificate with the limitations described below.

Let `G(c)` be the Map metric. Expressing it in these coordinates would give

\[
H(w)=D c(w)^{\mathsf T}G(c(w))D c(w),\qquad w=(S,T).
\]

The implementation evaluates the same geometry in its existing c chart instead
of introducing a second connection or treating `H` as the identity. Controls
become points on that same surface; their intrinsic displacements and transported
tangents define the spline. A regression compares both representations and
also checks that the flat-c limit differs from a flat Scale/Twist cubic. This
preserves the intended Map construction around lobes without promising that a
soft metric is a hard exclusion boundary.

Signal composition is `scale-twist-additive/1`. At each requested frame, the
compiled intrinsic path supplies `(S₀,T₀)`. Normalized sources times signed route
depths add to the appropriate coordinate, in stable route-ID order. Each cumulative
position is mapped to c by the inverse above. These are finite changes of the
analytic inverse-return observables, not finite Euclidean displacements along
unit response headings. They do not assert equivalent screen-space image changes.

Every cumulative layer must retain the declared chart, including a layer canceled
by a later route. An invalid layer produces a route-specific error instead of
clipping, wrapping, changing sheets, or displaying an invented resolved frame.
This is an instantaneous signal-domain check. Whole-time validity of arbitrary
audio modulation is not inferred from sparse preview samples. Missing active
sources remain unresolved; bypassed and zero amounts preserve the authored c.

`scale_twist_projection` returns authored/resolved `(S,T)`, authored/resolved c,
and contributions containing `axis`, `amount`, `lower`, `upper`, `lower_c`, and
`upper_c`. `parameter_stacks` also returns the two coordinate-specific signed
stacks. The retained `c_projection` preview payload contains the actual nonlinear
images of those cumulative endpoints, whose differences telescope to the resolved
c. Its zero correction does not claim a linear c-space effect model. Playback,
preview, performance export, and video use these same native frame values.

### Intrinsic Map control construction

New Scale/Twist paths derive `map-path/3` controls in memory. Retained
`instrument.c_path` documents store those complex controls directly. In that
solver chart an interior node has this shape:

```json
{
  "id": "anchor",
  "time": 2,
  "c": [-0.745, 0.186],
  "incoming": {"time": 1.5, "c": [-0.745, 0.186]},
  "outgoing": {"time": 2.5, "c": [-0.745, 0.186]}
}
```

These control points are ordinary authored positions on the Map Surface.
Both timeline coordinates and the Mandelbrot view project the same controls,
node identities and clock; they never become independently compiled curves.
The example has spatially collapsed controls and zero tangent velocity;
neighboring controls still determine its acceleration and jerk. A first node
has no incoming control, a last node has no outgoing control, and a single
constant node has neither.

Each span uses a monotone cubic clock with
`t_start < t_outgoing <= t_incoming < t_end`. Its geometric control polygon has
four points: the first node, its outgoing control, the next node's incoming
control, and that next node. Geodesic logarithms give the polygon's three edge
vectors. Parallel transport puts those vectors in each endpoint's tangent
space; first and second edge differences give the reference acceleration and
jerk, with the ordinary cubic factors 3, 6 and 6. Chain rules through the cubic
clock express these reference jets in the saved clock.

At a shared node the controls must specify one compatible tangent velocity.
The compiler reconciles acceleration and jerk with the same local inverse-span
weighting used by scalar Bézier automation below. It then solves a degree-seven
intrinsic Hermite span in the normalized parameter, using the shared jets
composed with that span's clock. The flat-metric limit reproduces an isolated
ordinary cubic. On the curved surface this is a versioned **intrinsic
control-polygon Hermite construction**, not exact recursive geodesic de
Casteljau. It is also not a minimum-snap variational spline. The choice preserves
meaningful control-point reach and compiler-owned C³ joins without exposing
acceleration or jerk as authoring knobs.

Geometry records the provider
version, raster SHA-256 identity, `d_ref`, `epsilon`, `lambda_sq`, and quality
policy. Default values come from the current canonical Map configuration, not
the Manual Flight bowl. Solver coefficients, sampled curves, rasters and chart
layers are derived data and are absent from the project file.

New `/3` paths pin `geometry-provider/1;authoring-f64/1`. This authoring provider
retains the raster's interpolated values in `f64` through numerical derivative
stencils; rounding those intermediate values to `f32` produced spurious jerk
and rejected otherwise ordinary handle gestures. It uses the same raster
coefficients, resolution, stencil policy and quality classifications. It does
not claim greater underlying Mandelbrot accuracy or provider smoothness. New
`/2` paths and explicit conversion also select this provider; retained `/1`
projects keep `geometry-provider/1` and its previous sampling behavior. The
canonical realtime physics provider is unchanged.

New native v7 projects use the quartic sensitivity metric and the authored
`map.shore_permeability` control. The normal build includes the provider, with
no metric selector required in the editor. Its historical Cargo feature name
`experimental-sensitivity-atlas` remains supported and is enabled by default.

Retained v5 projects may already have the optional
`geometry.sensitivity_metric` object on either path representation. Without the
v6 planning control, its saved `epsilon` remains fixed for that path. Older SDF
paths likewise retain their original metric. The explicit **Use sensitivity
choreography** edit adopts the new geometry and Scale/Twist controls, with Undo
available. A feature-disabled build refuses sensitivity documents; it never
substitutes raster geometry. The earlier
[fixed-metric integration report](research/342-native-sensitivity-planning.md)
describes the retained v5 extension.

The intrinsic solver uses a degree-seven **Riemannian polynomial** for the
induced Map metric, with position, covariant velocity, acceleration and jerk
prescribed at both ends. This is the polynomial definition in
[Hinkle et al., *Polynomial Regression on Riemannian Manifolds*, §2.2](https://www.sci.utah.edu/~jacob/pubs/eccv2012.pdf),
applied to endpoint interpolation. Rust solves eight scalar endpoint equations
by damped numerical shooting. A parallel frame carries the vector polynomial
along the surface; both Cartesian projections are outputs of the same solve.

The intrinsic integrator uses the fifth-order Dormand–Prince accepted step.
Fourth-order integration was insufficient for some ordinary control edits:
differentiating its local position error three times reduced dense jerk
convergence to second order. The fifth-order step and a bounded refinement
budget resolve those cases without relaxing position or derivative tolerances.
The retained `/1` solver is unchanged.

Compilation checks endpoint derivatives, integration step doubling, and dense-output
error. A node's Cartesian endpoint jets are computed once and shared by both
adjoining spans. For raster geometry, the connection's directional derivative needed for
Cartesian jerk is estimated under its pinned sampling policy. The sensitivity
connection uses its analytic spatial Hessian and the authored floor derivative. Finite tails
outside the first and last anchors use intrinsic cubic continuation with the
same endpoint jets; zero jets produce a hold.

Changing a node's position parallel-transports its control displacements along
the deterministic local old-to-new geodesic before reconstructing their surface
positions. Changing its time shifts its attached control times. Every drag
candidate starts from the installed project, so pointer-event history does not
become geometry. Editing one control couples the other through the shared
intrinsic velocity while preserving the other control's time reach. Changing a
control can alter derived jets at both ends of its span and therefore its
immediate neighbors; no global smoothing solve propagates the edit through the
entire path. Cache keys include geometry, duration and derived endpoint data.

The solver is local. Distant or ill-conditioned anchors may require an
intermediate anchor, and failures do not substitute a Cartesian segment. Sensitivity
paths use the analytic operational domain `Re(c) < 0`, subject to numerical
representability and the selected Scale/Twist chart. They can cross `c = -2` and
continue to far-exterior points such as `c = -10`; there is no radius-two cap on
this path. Retained raster paths still require their provider's `|c| < 2` domain.
The raster `raster_bridge` quality policy permits resolution-limited provider samples and
reports them explicitly. `regular_only` rejects those samples. Both reject
singular, outside-domain and failed queries. The current raster is an
approximation: sampled checks and numerical error estimates do not prove true
Mandelbrot distance accuracy or smoothness between every queried point.
The compiler shares endpoint derivative state across dense cells and authored
anchors. For short time-dependent cells it retains local RK displacements to
avoid cancellation in jerk. Local-origin reconstruction can differ by a few
f64 ULPs in position at a cell seam; this is a tested numerical C³ contract,
not an exact-real or interval-certified continuity theorem. Its intrinsic
interpretation is conditional on the geometry provider. The saved raster identity prevents substituting a
different field under the same provider contract version.

#### Retained Map interpolation versions

Native v3 files retain `map-path/1`, with nodes containing only `id`, `time`, and
`c`. Its original stopped-geodesic solver and septic timing remain unchanged,
including the existing raster query behavior. Loading or saving does not select
the new solver. The GUI offers an explicit conversion to `/3` controls; it
preserves node positions and tangent velocities, then reconstructs higher jets
and the path between nodes. This is an undoable authored change, not a migration.

`map-path/2` retains the explicit-jet compatibility model. Each node stores
`jets: {"velocity":[...], "acceleration":[...], "jerk":[...]}` in its tangent
space and saved clock, with no incoming/outgoing controls. Its degree-seven
intrinsic Hermite evaluator uses those supplied endpoint jets directly. The
compatibility API still supports explicit jet edits and diagnostic vector
handles, but these are separate from the normal `/3` control-point UI.

Native schema v4 admits all three complex path models. V5 retains them and adds
the mutually exclusive Scale/Twist representation. A v3 document rejects `/2`, `/3`,
and future node fields, including `jets`, `incoming` or `outgoing` with a null
value. The path schemas also reject mixtures of explicit jets and control
points. Older documents cannot acquire new interpolation behavior by adding a
field their declared version never supported.

#### Retained local Scale/Turn modulation

For `c_path` projects, `map-drive/1` uses the existing marked repelling fixed-point
response headings.
Scale points along its local apparent Julia scaling direction; Turn is the
associated rotation direction. They are Euclidean unit headings in c
coordinates, recalculated at the **authored position**. A route depth therefore
has `complex_coordinate` units. It is not an exact finite scale factor, an angle,
camera zoom/rotation, or distance measured in the Map metric.

For example, Low crossover RMS → Scale and High crossover RMS → Turn can act
simultaneously while the authored path moves. Each signed amount is source
value times its evaluated route depth. Rust applies the coordinate offsets in
stable route-ID order, then returns each actual before/after complex position.
The final position is another c value with its derived Map embedding. This
explicit local chart policy preserves the directional technique without
importing the historical lobe limiter or asserting an exact scale/turn flow.
There is no hard clamp or silent fallback to Cartesian axes.

When any enabled drive can be nonzero, the compiler uses outward-rounded
Bernstein hulls to certify that the complete authored path remains on the
smooth principal repelling chart. An inconclusive certificate rejects the edit.
This numeric certificate includes a documented one-ULP guard for platform square
root; it is not a machine-checked transcendental proof. Bypassed and identically
zero drives remain neutral even where the frame is unavailable. Active missing
sources remain unresolved.

Frame `c_projection` contains authored/resolved positions and signed route
contributions with cumulative `lower`/`upper` endpoints. `correction` is zero in
the current chart-offset policy; a future nonlinear composition must account
for any correction explicitly. Scalar `parameter_stacks` provide the same
before/after presentation contract, including physical values for multiplicative
zoom. The GUI draws those boundaries directly. No display layer becomes an
independent saved authority.

### Reference musical transport

The persistent map is authored data, with events positioned in fractional quarter
notes from project start. For example:

```json
{
  "version": "project-transport/1",
  "tempo_changes": [
    {"quarter_notes": 0, "quarter_notes_per_minute": 120},
    {"quarter_notes": 8, "quarter_notes_per_minute": 90}
  ],
  "meter_changes": [
    {"quarter_notes": 0, "beats_per_bar": 4, "beat_note": 4},
    {"quarter_notes": 8, "beats_per_bar": 7, "beat_note": 8}
  ]
}
```

Both lists start at zero and increase strictly. Tempo is finite and positive.
Version 1 of the map uses constant tempo between events; the last tempo and meter
continue after their last events. The compiler stores cumulative seconds and bar
offsets once, then uses binary search for either mapping direction. Exact event
boundaries select the new event. Negative/nonfinite positions, overflow and
numerically indistinguishable positions are errors.

Meter denominators must be powers of two and numerators must be positive.
A meter change must lie on a complete bar boundary in the preceding meter;
partial-bar changes are rejected. Bar and beat labels start at one and bar
numbering continues through meter changes. A displayed beat uses the denominator
note: 6/8 has six eighth-note beats here. Compound grouping, polymetric phase and
CycleBank activity do not become a universal quarter-note beat grid.

The units follow the source contract proposed in
[issue #300](https://github.com/rhythmatician/FractalSync/issues/300) and
[PR #305](https://github.com/rhythmatician/FractalSync/pull/305). That proposal
separates timestamped position belief and confidence from committed cue
progression. This module supplies an authored reference map; it does not import
or duplicate those live belief types. It does not implement tempo ramps,
score-following inference, confidence decay, occurrence/repeat progression,
one-shot cue scheduling or an external DAW clock adapter.

### Scalar Bézier automation

New scalar automation stores `kind: "bezier"`. Nodes and control points use the
selected authoring coordinate and saved clock. This brightness example defines
one cubic control polygon:

```json
{
  "kind": "bezier",
  "bezier": {
    "time_coordinate": "song_seconds",
    "coordinate": "linear",
    "nodes": [
      {
        "id": "brightness.a",
        "time": 0,
        "value": 0.4,
        "outgoing": {"time": 1, "value": 0.5}
      },
      {
        "id": "brightness.b",
        "time": 4,
        "value": 0.6,
        "incoming": {"time": 3, "value": 0.6}
      }
    ]
  }
}
```

`time_coordinate` is `song_seconds` or `score_quarter_notes`. Values and control
points are stored in the same natural coordinate:

| Coordinate | Stored node and control values | Evaluated physical value |
| --- | --- | --- |
| `linear` | Physical value. Used for brightness, additive controls and route depth. | Stored coordinate. |
| `natural_log` | `ln(physical value)`. Used for positive zoom. | `exp(coordinate)`. |
| `unwrapped_radians` | Angle with complete turns retained. | Stored angle without wrapping at ±π. |

The inspector displays physical values; a zoom handle shown at 4 is stored as
`ln(4)`. Handle motion and interpolation occur in the selected coordinate, so a
straight logarithmic path from zoom 1 to 16 passes through 4 halfway through.
This is an authoring choice recorded in the file, not just an axis display style.

For each segment, the four time coordinates define a cubic Bézier clock `T(u)`
and the four value coordinates define a reference cubic `Q_ref(u)`, with
`0 <= u <= 1`. Control times must satisfy
`t_start < t_outgoing <= t_incoming < t_end`; positive endpoint reaches and
monotonicity prevent time reversal or a singular velocity. Times must also be
distinguishable and derivatives representable in finite arithmetic. The first
node has no incoming control, the last has no outgoing control, and a singleton
has neither. Every adjoining side has exactly one control.

The compiler derives saved-clock velocity, acceleration and jerk from each
reference cubic by the chain rule through `T`. Incoming and outgoing handles
at a shared node must specify a compatible velocity. For acceleration and jerk,
the two adjacent estimates are reconciled locally. If the left and right spans
have durations `h_L` and `h_R`, the shared derivative is

\[
d = \frac{h_R d_L + h_L d_R}{h_L+h_R},\qquad d\in\{a,j\}.
\]

These are inverse-duration weights: the nearer neighboring node contributes
more strongly. The compiler composes the shared saved-clock jets back through
each span's `T` and constructs a degree-seven Hermite value polynomial `Q(u)`.
Playback solves the monotone clock and evaluates `Q(T^{-1}(t))`. This yields
shared C³ endpoint jets while preserving the authored node positions and the
first tangent direction and reach represented by the cubic controls. An
isolated span, or a chain whose reference cubics already agree through jerk,
reproduces the original cubic to numerical precision. Otherwise hidden
higher-degree coefficients change around joins. This is a local C³ policy,
not a minimum-snap optimization or a collection of independently authored jets.

The reference curvature depends on both controls of a segment. Changing one
handle's reach while holding its slope fixed can therefore change the curve
and its acceleration. A changed control can also alter the neighboring span's
shared jets; distant spans remain independent. The file stores only authored
nodes, controls, clock and coordinate. It stores no velocity/acceleration/jerk
fields, numerical solver coefficients or sampled traces.

Outside the first and last nodes, a finite cubic Taylor continuation of the
derived outer jet extends to the project edges. A singleton holds its value.
The compiler validates these tails with the same bounds as the main spans;
moving an endpoint inward does not silently replace its motion with a hold.
No evaluation is permitted beyond the project's finite duration.

Conversion from an existing envelope or Hermite curve is explicit. It preserves
node identities, positions and tangent velocities, then constructs new controls
and derives their higher jets. Clock or coordinate conversion of an existing
Bézier curve likewise preserves the node tangent under the appropriate chain
rule and reconstructs the curve; it does not promise identical motion between
nodes. Insertion samples the compiled position and velocity, creates controls
for the adjoining spans, and reconciles them again. It is not an exact split of
the degree-seven compiled curve. Deletion rebuilds controls for newly adjoining
nodes. Every edit passes complete validation before installation.

### Bounds, clocks and C³ continuity

Scalar compilers bounds-check complete polynomial spans and finite continuation
intervals using Bernstein convex hulls with adaptive subdivision. Basic
coefficient and subdivision arithmetic uses outward-rounded enclosures. The
Bézier clock is monotone, so certifying its value polynomial over all
`u in [0,1]` covers every saved-clock position. Control points may lie outside a
destination's allowed value range when the entire compiled curve stays inside;
the controls themselves must still be finite and representable in the selected
coordinate. An inconclusive certificate rejects the candidate. Overshooting
curves are not clipped into their bounds.

Log-coordinate certificates additionally use monotonic `f64::exp` with a
one-ULP outward guard, and evaluation checks the physical result. This guard is
not a formal proof of the platform transcendental library's accuracy. Finite
clock-derivative checks also reject controls too close in time for stable
evaluation. Map paths have their additional geometry and branch checks above.

The reference map is piecewise affine in time. A hard tempo change can break
C³ after composing a moving score-clock curve with that map. At every nontrivial
tempo change strictly inside the project interval, such a curve must therefore
have an exact compiled node with zero velocity, acceleration and jerk, or be
on a structurally constant span/held extension. An approximately stationary
sample does not qualify. A horizontal or spatially collapsed Bézier handle
only guarantees zero velocity; its neighboring controls can still imply
nonzero acceleration or jerk. The compiler rejects that moving boundary even
though the GUI has no jerk selector. Use a seconds-clock curve, a valid constant
region, or author a curve whose derived boundary jet passes the check.

Invalid tempo or curve edits leave the current document unchanged. Compiled
authored controls retain the transport used for validation; evaluation cannot
substitute a different map afterward. Smooth tempo ramps are separate work.

### Retained scalar representations

Constants use `{"kind":"constant","value":...}` and create no nodes. Existing
physical envelopes remain valid with `kind: "envelope"` and
`interpolation: "septic"`. Each key stores `{id, time, value}` in song seconds
and physical values. Times increase strictly and remain within the project
duration. A segment between two values uses

\[
w(u)=35u^4-84u^5+70u^6-20u^7,\qquad
a(u)=a_0+(a_1-a_0)w(u).
\]

The first three derivatives of `w` vanish at both endpoints. Adjacent segments
and held endpoint extensions therefore join C³. This representation intentionally
stops through third derivative at every node. The coefficient/derivative test
checks the actual shared polynomial, not a finite collection of sampled frames.

Zoom's editor uses a logarithmic vertical display. The existing routing evaluator
interpolates the stored **physical values**, not their logarithms. Positive C³
zoom also gives C³ log zoom, but those are different interpolation speed profiles.
Opening or saving a v1 curve preserves that rule. A logarithmic display alone
does not convert the curve's interpolation coordinate.

For through-motion and explicit derivative control, `kind: "spline"` stores a
seventh-degree Hermite interpolation between shared endpoint jets:

```json
{
  "kind": "spline",
  "spline": {
    "time_coordinate": "score_quarter_notes",
    "coordinate": "linear",
    "continuation": "hold",
    "nodes": [
      {"id":"zoom.a","time":0,"value":1,"velocity":0,"acceleration":0,"jerk":0},
      {"id":"zoom.b","time":4,"value":2,"velocity":0.1,"acceleration":0.02,"jerk":-0.01},
      {"id":"zoom.c","time":8,"value":3,"velocity":0,"acceleration":0,"jerk":0}
    ]
  }
}
```

`time_coordinate` is `song_seconds` or `score_quarter_notes`. A node's
`velocity`, `acceleration` and `jerk` are derivatives with respect to that clock,
not normalized segment progress. In the example they are value per quarter
note, per quarter note squared, and per quarter note cubed. Adjacent segments
share all four components of a node's jet, so C³ joins can retain nonzero motion.

| Spline coordinate | Stored values and derivatives | Evaluated physical value |
| --- | --- | --- |
| `linear` | Physical value and its derivatives. | Stored coordinate. |
| `natural_log` | `ln(physical value)` and its derivatives. Requires strictly positive physical bounds. | `exp(coordinate)`. |
| `unwrapped_radians` | Angular value and its derivatives, preserving every turn. | Stored angle without wrapping at ±π. |

`hold` continuation requires zero velocity, acceleration and jerk at both outer
nodes, including nodes exactly at project boundaries. Values outside the outer
knots are held. `taylor` continues each outer node's cubic Taylor polynomial to
the corresponding project edge, allowing nonzero endpoint jets. Neither policy
permits evaluation outside the finite project interval. A single node is allowed
when its continuation defines that interval.

Bounds and tempo requirements above apply to these retained representations
without changing their evaluator. Their stored jets remain explicit.

For retained Hermite curves, Rust owns clock/coordinate conversion and physical
node projection. Conversions retain IDs and apply the derivative chain rule through jerk at each
node. Changing between seconds and quarter notes scales derivatives by the
appropriate power of the local tempo and validates the result. Changing between
physical and logarithmic coordinates preserves physical jets at the knots but
changes interpolation between knots; an exponential of a polynomial is generally
not another seventh-degree polynomial. Timeline dragging updates projected time
and physical value while retaining the saved native-coordinate derivatives.
Submitting unchanged projections does not round-trip saved knots unnecessarily.

Inserting at the playhead without supplying a new value evaluates the analytic
coordinate jet and splits the existing polynomial. That preserves its shape
and motion, including Taylor continuation, to floating-point accuracy. Supplying
a clicked physical value instead creates a new zero-jet node in the saved
coordinate and intentionally changes the curve. Both operations validate the
resulting bounds and tempo compatibility before installation.

Native evaluation bounds negligible endpoint roundoff before composition. It
does not clamp an out-of-range modulated output into a discontinuity; invalid
combinations fail explicitly. Legacy linear/quintic envelopes, segmented historical
baselines, activation windows, evidence scopes and weighted historical routes are
rejected by native projects. Keep those documents in the recovery workflow until an
explicit, equivalence-tested migration exists.

### Source providers

`authored` stores a constant, Bézier curve, retained septic envelope or Hermite
spline as `value`. It is useful both for musical control gestures and as an
independent test of the whole routing workflow.

`audio_rms` stores `asset_id`, `band`, `low_hz`, `high_hz`,
`rms_window_seconds` and `normalization_gain`. Its optional `automation` object
contains overrides keyed by `low_hz`, `high_hz` or `normalization_gain`. Each
override stores physical `bounds` and an ordinary `authored` value. Omitted
overrides use the corresponding static setting. For example, this fragment
belongs inside an `audio_rms` provider:

```json
{
  "automation": {
    "low_hz": {
      "bounds": {"min":80,"max":300},
      "authored": {
        "kind":"envelope",
        "interpolation":"septic",
        "keys":[
          {"id":"bass-cutoff.start","time":0,"value":120},
          {"id":"bass-cutoff.end","time":8,"value":240}
        ]
      }
    }
  }
}
```

The runtime registry exposes these controls as
`<source_id>.dsp.<setting>`. Descriptors are returned as capability metadata;
the override map is the persistent authority. The source inspector links each
setting to the same constant/envelope/Hermite editor used by instrument controls.

| RMS setting | Unit | Evaluation rate | Automation |
| --- | --- | --- | --- |
| `low_hz` | `hertz` | Before each canonical audio sample. | Constant, septic envelope or Hermite. |
| `high_hz` | `hertz` | Before each canonical audio sample. | Constant, septic envelope or Hermite. |
| `normalization_gain` | `linear_gain` | At each completed causal RMS observation. | Constant, septic envelope or Hermite. |
| `rms_window_seconds` | `seconds` | Preparation configuration. | Static; changing it rebuilds preparation. |

Cutoff bounds must remain strictly inside `(28, 5700)` Hz. The low cutoff's
certified upper bound must be strictly below the high cutoff's certified lower
bound; a static cutoff contributes its single value to that comparison. This
conservative rule rejects overlapping declared ranges even when sampled curves
appear not to cross. Gain bounds are finite and nonnegative. The RMS window is
within `[0.001, 1]` seconds and cannot appear in the automation override map.
These settings belong to a source and affect every consuming route. They are
not modulation destinations or a general graph of chained processors.

The host decodes/downmixes media at its native sample rate. Rust owns canonical
resampling, hop timing, the existing three-band crossover and causal RMS. Its
`project-rms/2` provider starts with zero filter state and the existing crossover's
180/1600 Hz initial coefficients, smoothing toward the configured cutoffs over
50 ms. Persisted gain maps RMS with `1 - exp(-gain × RMS)`. There is no whole-file
min/max or percentile normalization. Cutoff automation is evaluated at
`n / 48000` seconds before each canonical sample, then passed through the existing
coefficient smoother. Gain is evaluated at the completed observation's time
before normalization. Score-clock DSP curves query their compiled reference map
at those times; they do not retime PCM, change the sample rate or follow render
frames. If media continues beyond project duration, authoring holds its value at
the project end for the remaining preparation.

Use PCM/WAV fixtures for sample-aligned comparisons across hosts. Compressed
media can have decoder-specific priming/alignment; this follows the decoding
boundary in [ADR 0001](adr/0001-rust-first-parity.md). Cache identity includes the
FFmpeg/FFprobe build identity and the native-rate mono decoding recipe.

Each observed RMS level becomes a target only after the samples required for it
are available. Septic reconstruction reaches it over the following canonical hop,
with a conservative two-native-sample resampling allowance. At 48 kHz the hop is
1024 samples, about 21.3 ms; RMS and filter response add their own delay. EOF has
an explicit smooth release to zero. Prepared trajectories support deterministic
seeks without resetting the filters or replaying from the beginning.

This makes the fixed native source and authored trajectories continuously
reconstructed. It does not prove continuity of rendered pixels, of the future
general instrument system, or of switching between document revisions.

### Experimental rhythmic source (native v7)

`audio_rhythm` stores an `asset_id` and a `config` object containing a persistent
`selector` (`source_id`, `min_hz`, `max_hz`, `min_confidence`), explicit
`projection: "normalized_cosine"`, and `smoothing_time_constant_seconds`.
New editor sources default to `canonical.temporal-modes`, and existing sources
retain their original analysis and prepared recipe identity. The experimental
`canonical.recent-temporal-modes` profile is an explicit opt-in. Both use
canonical Rust analysis and the `musical-observables/1` adapter; the source ID
identifies the evidence profile.
A transient mode ID is never saved as the binding. Confidence is an eligibility
threshold. The evidence profile can be changed explicitly in the source
inspector, which invalidates preparation.

The recent profile qualifies candidates against a finite history of canonical
input and observed mode phases; missing or insufficient support abstains. Its
effective bank and support settings are included in the prepared recipe.
It can miss a weaker simultaneous rhythm on a shared carrier and requires
observed phase history before reacquisition. It is not the default profile.

Exactly one currently observed eligible mode supplies phase. Its normalized
cosine becomes a target for four identical first-order smoothing stages. The
analytic reconstruction is bounded in [0,1] and C³ in exact arithmetic under
target changes. Missing, ambiguous or invalid selections and EOF target zero;
the source inspector retains the actual evidence status during that release.
The time constant is per stage. The default four-stage low-frequency delay is
about one canonical hop, in addition to observation and availability delays.

Preparation declares sample-synchronous reference availability with a
conservative native-resampler allowance. The separate causal event API accepts
actual availability; it never backdates late observations. Preview, seek,
traces, export, Scale/Twist and sensitivity planning use the same prepared
values and analytic derivatives. `ProjectFrame.source_diagnostics` exposes
selection, observation/availability stamps, target, value and EOF status.
Unsupported or missing preparation still blocks an active route; unavailable
rhythmic evidence within a valid preparation follows the declared smooth
release policy. Route depth, automation and bypass retain their existing
meanings.

The editor's **Observed rhythm · experimental** source option exposes these settings and
the explicit projection. Save/reopen preserves the evidence profile and source,
route and node IDs. Ordinary setting edits do not migrate a legacy source.
Editing source settings invalidates preparation; depth and bypass edits retain
it. Native v1–v6 files migrate without adding this provider, and an older-version
file containing `audio_rhythm` is rejected. The existing `project-rms/2` source
and its cache representation remain unchanged. See the
[rhythmic-source contract](research/326-native-rhythmic-source.md) for clock,
reconstruction and evidence limits.

## Storage, media and efficient opening

The default working directory layout is:

| Path | Role |
| --- | --- |
| `Name.fractalsync` | Explicit authored save. |
| `media/<sha256>` | Imported media, addressed by exact bytes. |
| `.cache/<key>.json` | Regenerable prepared RMS or rhythmic source. |
| `.recovery.json` | Atomic recovery revision and, when needed, its portable source locator. |
| `.tmp/` | In-progress uploads, retained lazy archives and export intermediates. |

Prepared analysis caches have a separate 128 MiB read limit so longer rhythmic
recordings can reuse their evidence history. Authored documents retain the
existing 16 MiB limit.

Opening an ordinary project reads and compiles the authored document, checks
asset availability and returns the editor state. It does not decode audio,
generate frame traces for the whole song, load Lateralus evidence or render video.
The editor requests a bounded trace for its visible time range separately.

The persistent Rust process indexes and orders the graph for each accepted
document revision. Frame requests reuse the compiled plan. Envelope, Hermite
and Bézier spans use ordered nodes and binary search on seeks. Bézier playback
also inverts its monotone cubic clock; it does not rebuild polynomial
coefficients, solve intrinsic endpoints or repeat bounds certification for
each frame. Parsing, explicit validation and installation can repeat checks,
so document-open cost includes
those paths. The transport caches tempo integrals and bar offsets. The current
IPC projection still allocates inspectable output maps; it is not a hard
real-time audio-thread API.

Media preparation runs only when requested or required for export. The saved
project remains editable with unavailable media. Relinking accepts only the exact
promised hash and byte length. References cannot escape the project directory
through relative traversal or symlinks. Required media is authenticated again
before export, including when an in-memory analysis cache already exists.

Analysis caches are keyed by source content, provider settings including DSP
automation and its bounds, the reference transport, project duration, engine
version and audio-provider version, plus the host decoder identity. Transport
changes can move score-authored DSP targets; duration changes can move their
held continuation boundary. Both therefore invalidate prepared audio. Invalid or
stale caches rebuild from the source.

Instrument-curve, route, title and workspace-only edits retain prepared audio
when those source dependencies are unchanged. Source configuration, DSP curves,
transport, duration or media changes invalidate the affected provider keys.
Each RMS trajectory retains about one value per canonical hop, not decoded PCM
or render-rate samples in the authored file.

Cold and warm media preparation are distinct from document-open latency. The
current local service serializes writes and Rust requests. A long preparation
therefore delays queued evaluation/edit requests, although the existing document
stays visible and `/api/session` remains available. Dedicated preparation workers
are an extension point; this implementation does not claim concurrent realtime
playback during preparation.

### Portable form

Portable export is a standard ZIP with `project.fractalsync` first and media under
`media/<sha256>`. The manifest's relative paths are normalized; IDs, hashes and
authored intent remain unchanged. Media is stored without redundant compression.
The loader reads the compact manifest and ZIP directory first. Hash verification
and extraction occur when media is requested, a working save collects it, or an
export requires it. A corrupt/missing member prevents materialization.

Duplicate members, unexpected members, oversized documents/assets and conflicting
asset identities are refused. No arbitrary archive member name becomes an
extraction path. Current transport limits are 16 MiB for a document, 1 GiB per
asset and 4 GiB total portable assets. These are explicit host limits, not a claim
about optimal future large-project storage.

### Compatibility and recovery

The native schema, routing contract and engine version are independently checked.
Unknown fields outside the intentionally open workspace object and unsupported
versions are rejected before replacing the session. There is no native v0
migration and no lossy Lateralus-overlay import.

The explicit v1 migration requires `version: 1`,
`engine_version: "fractalsync-project/1"`, routing version `1`, the original zoom
and brightness descriptors, and supported native v1 authoring. It preserves
physical septic keys without resampling or converting them to logarithmic
interpolation. Project, source, route, depth, marker and node IDs remain intact,
as do asset references and workspace preferences. The old
`instrument.julia_seed` values become constant `julia.seed_real` and
`julia.seed_imag` controls; the other new controls receive their neutral defaults.
A default 120-quarter-note/minute 4/4 reference map is added.

V2 files retain their original scalar c curves, derivative jets, routes, clocks,
IDs and sampled behavior. Both v1 and v2 migration use explicit **Legacy
Cartesian** mode, with no `instrument.c_path`. Opening does not reinterpret a
Cartesian spline as an intrinsic spline. The GUI offers deliberate conversion
for a constant legacy position with no incoming Cartesian c routes. Automated
legacy trajectories and existing Cartesian routes require an authored
replacement; automatic lossy conversion is refused.

Migration validates the complete result. It refuses identities that collide with
new parameter or DSP-control IDs rather than silently renaming saved objects.
Julia seed components outside the implemented renderer's `[-1e6, 1e6]` range are
also refused. Unknown v1 fields, incompatible descriptors, unsupported old
authoring or malformed data do not get discarded to force a migration through.
V3 files retain their `map-path/1` nodes and exact previous solver. The migration
does not add derivative fields or select a new path model. A separate fixture
records outputs from the prior v3 binary so migration is checked against the
previous evaluator, not only against a round trip through the new code.
Scalar `kind: "bezier"` requires native v4 or later. Older document versions
reject it even inside authored sources or DSP controls. V3 likewise rejects
future Map versions and node fields before deserialization can discard them.
V4 migration preserves its c controls, interpolation versions, signal routes,
and c-coordinate depth units. `native_v4_map_reference.json` records 13 authored
and driven frames from the pre-v5 executable. As with the v3 reference, the tests
require bit identity on the original Linux x64 platform and a stated tolerance
elsewhere. Legacy IDs are not rejected merely because a new coordinate mode
introduces another identifier.

No load automatically converts a path to Scale/Twist. The explicit **Use Scale /
Twist coordinates** command accepts a `/3` path and rejects any legacy Scale/Turn
route, even if bypassed. It retains the surface construction and changes the
saved coordinate representation, with ordinary floating-point conversion error.
The operation is undoable. Historical route-depth units have no exact general
conversion to finite log/radian offsets and are not silently relabeled. An invalid
chart or path rejects the entire candidate. Native v2/v3/v4 reject the future
`scale_twist_path` field, including null.

Opening leaves the original bytes untouched; the next explicit save writes v7.
V5 migration copies its saved geometry and controls without adding permeability
or changing its path. A v5 document containing the new planning control is
rejected rather than being reinterpreted as v6.
Future schema changes likewise require explicit migrations and fixtures that
prove saved intent survives.

Save uses a flushed sibling temporary file followed by rename. It never deletes
the previous save to make room for replacement. The host also compares the saved
file's content fingerprint before commit. This protects ordinary external-edit
conflicts; it is not a distributed multi-writer locking protocol. Failed save
keeps the dirty document available. Autosave is separate, and a recovery write
failure is reported instead of silently claiming recovery succeeded.

## Headless commands and verification

```sh
# No media preparation needed for authored control-only projects.
target/debug/fractalsync_project validate examples/native-project.fractalsync
target/debug/fractalsync_project new MyProject.fractalsync "My project"
target/debug/fractalsync_project export MyProject.fractalsync performance.json 60

# Host path includes decoding, asset verification and derived cache preparation.
node scripts/project/cli.mjs performance MyProject.fractalsync performance.json --fps 60
node scripts/project/cli.mjs portable MyProject.fractalsync project.fractalsync.zip
node scripts/project/cli.mjs video MyProject.fractalsync performance.mp4 --fps 30

cargo test -p runtime_core --test project_document --test project_audio --test project_v2 --test project_registry
cargo test -p runtime_core --test project_transport --test project_spline --test project_authoring --test project_spline_insert
cargo test -p runtime_core --test project_bezier --test project_bezier_authoring --test project_geometry_precision
cargo test -p runtime_core --test project_map_path --test project_map_drive --test project_v3
cargo test -p runtime_core --test project_map_bezier --test project_map_jets --test project_v4
cargo test -p runtime_core --test project_scale_twist --test project_scale_twist_path --test project_scale_twist_authoring --test project_v5
cargo test -p runtime_core --lib project_map_spline::tests
cargo test -p runtime_core --lib project::regularity_tests
node --test scripts/project/project-files.test.mjs scripts/project/workflow.test.mjs scripts/project/advanced-workflow.test.mjs scripts/project/map-workflow.test.mjs scripts/project/map-jets-workflow.test.mjs scripts/project/bezier-workflow.test.mjs
node scripts/project/check-editor.mjs
node scripts/project/check-advanced-editor.mjs
node scripts/project/check-bezier-editor.mjs
node scripts/project/check-map-editor.mjs
node scripts/project/check-map-handles.mjs
node scripts/project/check-scale-twist-editor.mjs
node scripts/project/check-video.mjs
node scripts/project/benchmark-load.mjs 20000
node scripts/project/benchmark-map.mjs 32 5
node scripts/project/benchmark-map.mjs 32 5 --free-jets
node scripts/project/benchmark-map.mjs 8 3 --control-points
node scripts/project/benchmark-scale-twist.mjs 8 3
```

The original [native project example](../examples/native-project.fractalsync)
retains its v1 document, authored source and persistent routes, so opening it
also exercises migration. The v2
[Musical automation study](../examples/native-musical-project.fractalsync)
opens with score-clock logarithmic zoom selected, an explicit 120-to-90 BPM and
4/4-to-7/8 change at four seconds, and a seconds-clock unwrapped camera rotation
through two complete turns. Its zoom nodes demonstrate both nonzero through
velocity and a zero-jet tempo boundary. Both examples open without audio or
recovery evidence.

The v3 [Map Surface and stacked drive study](../examples/native-map-project.fractalsync)
opens on the Real lane. It contains three shared complex anchors, two authored
signal gestures driving Scale and Turn, and an automated Scale route depth.
The Turn route uses negative depth. It needs no recording, so the geometric
path, signed stacks, popup and Save/Open behavior are immediately reviewable.
To use crossover RMS instead, import audio and connect an RMS source to the
same Scale or Turn ports; this path is exercised by the browser integration test.

The v4 [Map Surface Bézier handles study](../examples/native-map-handles-project.fractalsync)
uses the same signed signal gestures with `/3` control points. Select an anchor
to expose its incoming/outgoing squares in both the timeline and persistent
Map view. Move a timeline square horizontally and vertically to change its
time reach and one spatial component; move it in the Map view to edit both
spatial components at its saved time. The opposite side follows the shared
intrinsic tangent and keeps its own reach. Fit and Zoom make small motions
visible without changing the project. Alt-drag a selected Map anchor to pull
out a spatially collapsed control point.

The v5 [Scale and Twist study](../examples/native-scale-twist-project.fractalsync)
opens on the Scale lane with three shared anchors, noncollapsed control points,
two authored signal gestures, and an automated Scale route depth. Scale adds
natural-log offsets; Twist has a negative radian depth. This is a deliberately
authored new example, not a relabeling performed during old-project migration.
It needs no media. Select a node, switch between the two lanes, or drag it on
the Mandelbrot preview to edit the same saved controls. Import audio and connect
Low/Mid/High RMS to either coordinate to use the same workflow with prepared audio analysis.

The v5 suites check the marked chart and its continuous angle lift, finite
observable laws, typed depth units, whole-baseline chart certification, signed
stacks in both views, exact constant/no-op identity, intrinsic geometry
invariance, invalid-edit rollback, and pre-v5 evaluated reference frames. The
new Chromium check includes actual WAV/RMS preparation, both timeline and Map
control gestures, cancellation/stale responses, coordinate conversion, undo/redo,
and Save/Open. The complete current native run passes 180 integration tests;
the six filesystem/HTTP files pass 28 tests. All six browser checks and an actual
H.264/AAC export check passed locally on Linux. Windows execution is not yet part
of this local validation record.

Tests cover identity/evaluation round trips, v1 migration,
malformed input, failed/conflicting saves, missing/altered media, cache reuse and
invalidation, causal prefix invariance, portable recovery and source status
distinctions. Focused v2 suites additionally cover analytic endpoint jets, bounds
between nodes, finite continuation, score/seconds conversion, tempo/meter
boundaries, derivative-preserving coordinate conversion and analytic insertion.
The Bézier suites cover actual parametric cubic reproduction, nonuniform clocks,
reach-dependent curvature at fixed tangent slope, two-sided C³ joins,
logarithmic positivity, unwrapped rotation, whole-span bounds, finite tails and
save/recompile determinism. Map control tests also use a known hyperbolic
geodesic and the flat-metric limit; numerical provider limits remain explicit.

The advanced host checks exercise actual `/api/transport` and authoring
requests, registry metadata, migration/save/reopen, atomic rejection of unsafe
tempo edits, and audio cache dependencies. Authoring inspect/convert/move/insert
operations return projections or validated drafts; they do not modify the active
revision. `/api/update` compiles and installs an accepted candidate. Browser
checks exercise the corresponding controls and persistence. Video is an offline
use of the preview adapter, not a different curve evaluator.

`/api/bezier-authoring` maps to Rust's `bezier_authoring` operation, with actions
`inspect`, `convert`, `move`, `handle`, `insert` and `delete`. Requests identify
the selected control through `authored_id`. Handle edits specify `node_id`,
`side`, `time_seconds` and `physical_value`; Rust converts the display values
into the saved clock/coordinate, couples the opposite tangent and compiles a
validated draft. Responses return the authored object, projected nodes and
handles, and optionally evaluated trace frames. `/api/authoring` retains the
older Hermite conversion, numeric editing and analytic insertion contract.

`/api/map-authoring` provides `inspect`, `constant`, `convert`, `convert_handles`,
`convert_coordinates`, `move`, `move_point`, `control`, `insert` and `delete`.
`convert_handles` is the explicit transition from a retained path to `/3`;
`convert_coordinates` changes an eligible retained `/3` path to Scale/Twist.
A `control` edit supplies `node_id`, `side`, an optional `time_seconds`, and either
`physical_value` for the chosen `scale`/`twist` axis (retained paths use
`real`/`imag`) or a full complex `c` point, never both. Rust
updates the paired intrinsic tangent and validates the candidate. The separate
`jet`, `handle` and `stop` actions remain for the `/2` compatibility model;
their derivative-vector displays are not `/3` control points.

`/api/map-preview` accepts one candidate `scale_twist_path` or retained `c_path`,
never both. New-mode drafts send the saved Scale/Twist data directly, avoiding an
extra round trip through the derived solver chart. It uses the same compiled
candidate, prepared source samples and frame evaluator; it returns local path
samples, signed stacks and a Rust-rendered Mandelbrot raster. It never installs
the draft. The browser coalesces pointer updates and discards responses from a
canceled or superseded gesture. The most recent valid compiled draft is reused
for its preview, avoiding a second solve for the same candidate.
Constant-position previews sample the visible timeline to include audio-driven
excursions even though their authored path has only one node.

Native project creation/export does not certify historical recovery fixtures.
Their authenticated evidence and tests remain in the existing recovery modules.

### Load measurement and validation boundary

#### Scale/Twist v5 measurement

The optimized v5 benchmark used Linux x64 / AMD EPYC 9V74 / Node 24.22.3, after
other build and validation processes had finished. Its eight nearby anchors and
seven intrinsic spans occupy 5,054 bytes as compact JSON or 8,757 bytes in the
editor's pretty saved format. There are no audio sources. Three repetitions
per operation gave:

| Operation | Median | Compiled spans reused |
| --- | ---: | ---: |
| Load constant project | 0.342 ms | 0 |
| Fresh path compile in an existing process | 122.196 ms | 0/7 |
| Load unchanged path | 0.624 ms | 7/7 |
| Interior anchor retime draft | 67.920 ms | 3/7 |
| Scale control-point draft | 77.774 ms | 3/7 |

Separate single observations were 145.883 ms for a new process plus fresh path
load, and 42.640 ms for a new process plus New constant project. These are separate
observations, not cold/warm or cross-version speed claims. The
[complete record](benchmarks/native-scale-twist-linux-release.json) includes every
sample, file and binary hashes, the stored chart/geometry versions, and diagnostics.
Reproduce with the release binary selected and
`node scripts/project/benchmark-scale-twist.mjs 8 3`.

The measured requests include JSON, local IPC, parsing, validation, compilation,
and the normalized response. Draft requests also return native control projections
and diagnostics. Setup conversion, disk file creation/read, audio preparation,
Mandelbrot raster generation, rendered frames, and browser drawing are excluded.
The benchmark verifies the saved-file round trip, exact retained coordinates on
retiming, unchanged companion coordinates on control edits, and non-installation
of drafts. All seven spans report resolution-limited geometry. The initial
controls are spatially collapsed, so this local example establishes no worst-case
or realtime bound.

Loading converts each saved node and control independently.
Unchanged controls reconstruct identical c content keys; all seven spans were
reused. Shared higher derivatives still make one interior edit invalidate four
spans. Fresh processes solve again; compiled geometry is not stored in the file.

#### Retained c-coordinate measurements

The earlier `map-path/3` benchmark was run with an optimized release build on the
Linux x64 development host (AMD EPYC 9V74, Node 24.22.3). Its 4,124-byte document
contains eight nearby alternating anchors, seven spans, and no audio sources.
Three requests were measured for each repeated operation:

| Operation | Median | Compiled spans reused |
| --- | ---: | ---: |
| Load constant project | 0.43 ms | 0 |
| Fresh path compile in an existing process | 180.67 ms | 0/7 |
| Load unchanged path | 0.88 ms | 7/7 |
| Retime an interior anchor | 75.62 ms | 3/7 |
| Move an interior anchor | 102.01 ms | 3/7 |
| Coordinate edit through authoring-draft API | 77.33 ms | 3/7 |
| Control edit through authoring-draft API | 73.21 ms | 3/7 |

One process-start-plus-path-load observation was 135.36 ms. These are separate
observations, not a claim that cold loading is faster than warm loading.
The [complete measurement record](benchmarks/native-map-controls-linux-release.json)
includes every sample, binary/raster identities, and solver metadata. Reproduce
it by selecting the release binary with `FRACTALSYNC_PROJECT_BIN` and running
`node scripts/project/benchmark-map.mjs 8 3 --control-points`.

These requests include JSON serialization, local IPC, parsing, validation,
compilation, and the normalized response. Audio preparation, preview raster
generation, browser drawing and video encoding are excluded. All seven spans
reported resolution-limited raster geometry. The fixture starts with collapsed
spatial controls before the measured handle edit; this is a local example, not
a worst-case or realtime guarantee. The corresponding debug run took 2,182.67 ms
for fresh compilation and 1,138.83 ms for a control draft. Build optimization
therefore matters for this editor.

One edited interior node/control can invalidate four spans: each neighboring
polygon contributes to shared acceleration and jerk at its endpoints. Reuse is
based on complete immutable content keys, and the remaining spans stay cached.

The retained `map-path/1` harness is reproducible with
`node scripts/project/benchmark-map.mjs 32 5`. An unoptimized debug build on the
Linux x64 development host (AMD EPYC 9V74, Node 24.22.3) produced these observations
for a 4,451-byte document with 32 nearby alternating anchors and 31 spatial spans:

| Operation | Median over five requests | Spatial spans reused |
| --- | ---: | ---: |
| Load constant project | 1.01 ms | 0 |
| Fresh path compile in a warm process | 1,121 ms; range 1,116–1,186 ms | 0/31 |
| Load unchanged path | 4.67 ms | 31/31 |
| Retime an anchor | 4.33 ms | 31/31 |
| Move an interior anchor in c | 78.15 ms | 29/31 |
| Same coordinate edit through authoring-draft API | 85.10 ms | 29/31 |

Process startup plus creating a constant project took 249.5 ms in one
measurement; startup plus loading the moving path took 1,442 ms in one
measurement. The request timings include JSON, local IPC, Rust compilation and
the normalized response, with prerequisite resets and diagnostic reads outside
the timed interval. Audio, preview raster generation, browser rendering and
export are excluded. The fixture uses 64 solver steps per span and reports
resolution-limited bridge geometry. It is a favorable local case, not a worst
case or a real-time guarantee. The harness records binary and raster identities.

For this retained `/1` model, compiled spatial spans are immutable shared
objects. Equal geometry and paired endpoint coordinates permit reuse after
retiming; moving one node changes its
two neighboring spans. Clock checks, branch certificates and raster identity
checks still run. A fresh process solves the path again; this version does not
persist solver caches or hide that first-load cost.

These observations do not measure `/2` endpoint-jet or `/3` control-point
compilation. The `--free-jets` switch measures `/2` separately; `/3` introduces
clock-dependent endpoint reconciliation and can invalidate adjacent spans when
a control changes. No `/3` timing guarantee is inferred from the `/1` table.

The v2 load harness was run in the Linux x86_64 development environment with an
unoptimized Rust build while other verification was running:

| Authored curve | Nodes | JSON bytes | First load | Subsequent observations |
| --- | --- | --- | --- | --- |
| Physical septic envelope | 20,000 | 1,219,451 | 548 ms | Eight loads: median 422 ms, range 386–570 ms. |
| Zero-jet Hermite diagnostic | 20,000 | 1,999,512 | 752 ms | Second load 731 ms; only two loads measured. |

Both documents declared an unavailable 512 MiB asset and opened without reading
or decoding it. The measurements include Node JSON serialization, IPC, Rust
deserialization/validation/compilation and the normalized document response.
They exclude media preparation and are not GUI startup or real-time deadline
guarantees. The envelope harness prints its configuration and timings so it can
be rerun on another machine; the two-load Hermite diagnostic is a limited size
and compilation comparison, not a latency distribution.

Focused native verification is distinct from broader base-branch gates. The
earlier full-branch checks found two historical routing adapter tests stopping at
`Pre2 fixture source hash mismatch`, and the architecture guardrail reported
inline cardioid calculations in 17 unchanged Lateralus recovery scripts. These
checks have not been weakened or added to an exception list by the native-project
work. The PR records verification results so a passing native slice is not
mistaken for full recovery-suite validation.

## Next extensions

The stable interfaces are document → validated compiled plan → evaluated frame,
and source binding → prepared provider → timestamped signal. The current native
registry, authored time map and spline jets provide concrete implementations at
those boundaries, with persisted intent and shared Rust evaluation.

Remaining work includes the complete shader/instrument registry; a typed general
DSP graph with processors, buses and explicit scheduling/feedback semantics;
tempo ramps and live transport sources with #300's occurrence, confidence and cue
policies; and continuity rules for live retargeting or switching document
revisions. Bounds-certified C³ control curves are not a proof of pixel-level
regularity or completion of #308. Patchbay, matrix and richer timeline layouts
should remain projections of the saved graph. None requires ordinary projects
to depend on the recovery archive.


## Landmark-relative camera

The optional native v5 root field **landmark_camera** is independently versioned
as **landmark-camera/1** for the named catalog and **landmark-camera/2** for
tracks containing recursive inverse branches. Version 2 also accepts the named
catalog and fixed references. It is authored state, not a workspace preference.
Omitting it retains the previous camera evaluator and frame serialization.
The field is not accepted by the v1–v4 migrations. This is an additive
extension of the as-yet unmerged v5 format in #330; pre-extension v5 binaries
reject the unfamiliar field rather than silently discarding it.

At a paused resolved Julia preview, choose **Choose landmark**, select one of
the visible highlighted points, set a positive transition duration, and choose
**Latch** or **Retarget**. The first supported catalog contains both repelling
fixed-point branches and their opposite preimages on the marked repelling
chart, and the existing #291 period-two tracker within its rehearsal disk.
This is explicit analytic landmark picking, not arbitrary feature discovery.
The marker projection is computed by Rust against the same resolved c and
camera snapshot used for rendering. The browser only places the controls in
CSS pixels. A marker is not proof of perceptually recognizable spiral structure.

The reference event track has stable IDs and nonoverlapping transition intervals
in song seconds. At a latch or retarget the destination is a named landmark,
not a pixel or a rounded point used to infer a branch. For source and destination
references a(t), b(t), the resolved center is the independent routed camera
center plus (1-w(u)) a(t) + w(u) b(t), where u is normalized transition time
and w(u)=35u^4-84u^5+70u^6-20u^7. The first three endpoint derivatives of w
vanish. Under smooth valid reference and framing inputs this preserves pose and
derivatives at both joins, without introducing tick-history dependence or
assuming that arbitrary external audio is C³.

Camera center Real/Imaginary controls become Julia-plane framing offsets relative
to the reference. Zoom and rotation remain independent. A zero framing offset
centers the landmark after the transition; nonzero offsets retain intentional
composition. Release records the current reference displacement as a fixed
offset and smoothly transitions to it. That retains the current reference
position instead of jumping to the origin. A moving landmark can move slightly
during release. Later edits can change the path into the stored fixed reference.
There is no overlap of reference transitions; remove an event or seek outside a
transition before adding another. Events are shown on the timeline and in a
seekable/removable list, and changes use the normal revision/undo/save mechanism.

The resolved center lives in the optional frame.camera_tracking snapshot,
separate from the parameter stacks for the framing channels. Preview and
performance/video export consume that same center; the old parameter binding
is retained when the optional snapshot is absent. Seeking directly to any time
does not require replaying earlier frames. This is a native authored-camera
adapter using the same period-two tracker, not a port of the discrete cockpit
command replay in #306.

The revision-checked **/api/landmark-authoring** endpoint supports candidates,
latch, release and validate_path. Ordinary named-landmark drafts validate identity,
interval structure and the resolved transition endpoints, including prepared
audio. Inverse drafts additionally run the sampled path check described below.
They never install a candidate; /api/update is the normal transaction boundary. Subsequent
frames check that all needed landmarks remain available. If a needed landmark
becomes invalid, frame evaluation fails explicitly, the preview retains the
last completed render and pauses, and export fails. The user can remove the
offending event or author an earlier release. This is not a whole-path
landmark-validity proof or a confidence-aware automatic recovery policy.
Fixed-point residuals and the existing period-two numerical estimate do not
certify shader pixel accuracy. General deep preimage continuation, causal
initialization and live tracker loss/reacquisition remain #323/#309 work.

### Bounded recursive inverse catalog

Enable **Inverse branches** before choosing a landmark to include the finite
preimage trees rooted at the two supported fixed points. The browser submits the
resolved preview pose and its CSS dimensions; Rust selects a depth limit that
grows with zoom, filters against the viewport, deduplicates nearby markers, and
returns at most 40 inverse candidates. The depth limit is
`min(12, 4 + floor(log2(max(1, zoom))))`. With the current native camera zoom cap
of 64, the picker reaches depth 10. The general catalog API caps depth at 12 and
examines at most 8,190 branches. Candidate markers have at least 20 CSS pixels
of separation from previously retained markers. Offscreen parents are still
searched because their children may be visible.

This catalog extends the set of mathematical points available for a human to
select. It does not classify visible spiral eyes, and a selected point does not
imply a uniform rendering-error bound. A higher zoom exposes a bounded deeper
search, not a complete catalog at arbitrary magnification. Existing named
landmarks remain available with the inverse option disabled.

An inverse reference stores the repelling fixed-point anchor, initialization
parameter, finite depth, and an explicit inverse sign word. For example, a
reference target can be:

```json
{
  "kind": "inverse_branch",
  "branch": {
    "anchor": "marked_fixed_point",
    "initial_c": [-1.5, 0.0],
    "depth": 3,
    "word": 2
  }
}
```

At inverse level `i + 1`, bit `i` chooses the negative principal root when it is
one. Unused high bits must be zero. The initial principal root of a negative real
radicand has positive imaginary part regardless of the sign of zero, so browser
JSON normalization cannot introduce an implicit branch-sign bit. All ancestors
are reconstructed from the saved word. The picker ID and rounded endpoint are
not persistent identity. Inserting an inverse target upgrades its camera track
to `/2`; `/1` rejects inverse targets, and unknown camera versions are rejected.
Removing inverse events does not silently downgrade an existing `/2` track.

Each evaluated parameter must lie in a conservatively guarded disk about the
saved initialization. The anchor remains on the marked repelling chart, and each
inverse root remains in the same local analytic branch. Root signs are chosen
relative to the corresponding initialized ancestor, never the last rendered
frame. This makes arbitrary seeking deterministic within the accepted domain.
The implementation uses padded f64 inequalities and residual checks; the padding
is an operational margin, **not an outward-rounded numerical certificate**.
A failed disk check can be inconclusive even at a regular point. It does not
establish that the mathematical landmark has disappeared. No implicit chart
reinitialization, different-root substitution, or monodromy recovery occurs.
The local analytic reasoning is informed by #324; general multi-chart continuation
and certified numerical error propagation remain separate work.

### Checking the intended tracking passage

For an inverse latch, **Release at (s)** optionally creates both the latch and
its release in one ordinary undoable transaction. It gives the start of the
release blend, using the same transition duration as the latch. The release
must start after the latch blend and end within the project, without crossing
another reference event. Its fixed offset is captured at the requested release
time from the candidate's actual resolved frame. Leaving the field blank tracks
until the next stored reference transition completes, or the project ends.
A rejected whole-passage check leaves the selection available so the release can
be moved earlier before retrying.

Before returning the draft, Rust evaluates the resolved trajectory through the
end of the next release or retarget blend. The old branch contributes during
that outgoing blend and must remain valid throughout it. The check uses a grid
no coarser than 1/120 second, augmented by actual authored knots, tempo changes,
reference boundaries, and prepared RMS reconstruction observations. Discrete
boundaries also include their immediately adjacent representable times. It
uses the same compiled project and authenticated prepared audio providers as
preview/export; missing active sources are errors, never substituted baselines.
A candidate initialized at a stale resolved parameter is rejected even if the
project revision has not changed.

The result explicitly reports `method: "sampled"`, checked intervals, sample
count, and maximum sample gap within those intervals. A failure identifies a
song time. The 250,000-sample budget rejects an oversized check without silently
coarsening it. Sampling can miss a violation between samples, especially for
rapid analytic modulation. **It is not a continuous-time validity proof.**
Ordinary frame evaluation still applies the branch guard at every requested
preview/export time and fails explicitly if that time is outside the domain.

**Check path** rechecks every stored inverse passage against the current project
and prepared audio. Released gaps are excluded and the report identifies
disjoint intervals. No approval flag or frame cache is persisted. Editing a
path, source, route depth, or audio recipe therefore cannot preserve a stale
validation status in the file. The runtime preserves lazy project loading:
opening a document validates its structure and initialized identities but does
not decode media or scan its whole timeline. Prepare the audio and recheck after
changes that affect a saved inverse passage. Performance export checks its
actual output frames and removes an incomplete output on failure.

### Verification

The native landmark workflow is covered by Rust document/camera/inverse/interval
tests, native host tests, and real Chromium interactions. The named-landmark
parent #335 passed its focused CI on `0483268`; #337 adds the inverse regressions.
The inverse tests cover saved identity and arbitrary seeking, signed-zero JSON
normalization, root-cut continuation, critical-root rejection, camera version
compatibility, atomic planned release, valid endpoints with an invalid interior,
and actual decoded PCM through Rust resampling, crossover and RMS. A later
Drive edit can invalidate the trajectory while leaving the stored branch intact.

```sh
cargo test -p runtime_core --release --test project_landmark_camera --test project_inverse_landmark --test project_landmark_validation --test project_document --test project_v5
cargo build -p runtime_core --release --bin fractalsync_project
FRACTALSYNC_PROJECT_BIN=target/release/fractalsync_project node --test scripts/project/landmark-workflow.test.mjs scripts/project/inverse-landmark-workflow.test.mjs
FRACTALSYNC_PROJECT_BIN=target/release/fractalsync_project node scripts/project/check-landmark-editor.mjs
FRACTALSYNC_PROJECT_BIN=target/release/fractalsync_project node scripts/project/check-inverse-landmark-editor.mjs
```

The browser checks require the frontend dependencies and Chromium as described
above. The focused `Native landmark authoring` workflow includes the stacked
base branches explicitly and runs these checks on changes to the native editor.
These checks cover the native authoring slice, not the separate historical
Lateralus recovery suite or general live landmark tracking.


### Moving-chart inverse references

Enable **Moving charts** alongside **Inverse branches** to select the new
tracking semantics explicitly. The catalog itself still has the bounded
depth/zoom policy described above. The runtime identity supports depth 255;
a depth-250 identity can be imported at the Rust seam from a complete
selected chain, not from a rounded deepest endpoint. New moving references
use camera version **landmark-camera/3**; existing /1 and /2 tracks retain
their original behavior. A /3 track can mix named, fixed-chart and moving
references. Opening an old file never converts its saved tracking mode.

The moving target stores its initial resolved c and a word with a depth
and 32 bytes (one fixed-point sign bit, then one bit per inverse level,
low bits first, zero unused bits). The principal negative-real square root
is defined independently of signed zero. At each accepted chart boundary
the sign word is re-encoded relative to the new parameter. The identity
is not a global function of c; paths winding around a degeneracy may return
to a different local word.

Rust's LandmarkAtlas compiler requires a parameter evaluator and a
whole-subpath enclosure radius. The native provider estimates the radius
using Bernstein derivative controls of the actual compiled dense Map
polynomials, scalar curves and their clock chain rules. For a normalized
source v and depth d, |(vd)'| is bounded by |d'| + sup|d| sup|v'|.
Prepared RMS uses its actual septic reconstruction, not render samples.
For Scale/Twist Drive the multiplier m=m0 exp(-D), D=scale+i twist,
propagates the baseline and cumulative Drive displacement bounds through
c=m(2-m)/4. All cumulative layers must stay within their marked chart.
Adaptive bisection evaluates the actual native path rather than replacing
it with a straight segment. Legacy local Scale/Turn Drive is not yet
supported for moving references; ordinary fixed-chart references remain
available.

The estimates inherit the rounded-polynomial derivative bounds, clock
estimates and heuristic f64 margins of existing evaluators. They are
operational whole-interval bounds in the mathematical model, not rigorous
IEEE or shader-error certificates. Inconclusive intervals subdivide within
explicit chart and recursion budgets; exhausted budgets reject. Global
speed estimates may be unnecessarily conservative. Ordinary sampled path
checks still run for missing sources and other frame-domain errors, and
each actual evaluated frame can fail explicitly.

Each accepted local interval stores a start time, end time, c, packed
word and enclosing radius, not its entire ancestor chain or per-frame
camera samples. Arbitrary-time seeking binary-searches the chart and
continues within it to the actual routed c. Preview and performance/video
export use the same native camera evaluator. The native host lazily
compiles an immutable atlas for each moving event through its outgoing
release/retarget transition. An exact candidate can reuse the preflight
atlas on installation; a changed document or newly prepared audio
invalidates it. Derived atlases are never persisted or imported from
workspace data. Direct low-level evaluation without the prepared atlas
fails for moving references instead of falling back to the old mode.

A planned release is inserted before compiling the candidate's atlas;
its offset is captured from the outgoing reference at the release start,
and then committed with the latch as one transaction. A changed initial c
requires explicit reselection, not a silent identity change. Check path
reports atlas counts and ordinary sample coverage. These are authored
trajectory features; arbitrary visual reassociation, live stream recovery,
multi-chart Scale/Twist authoring itself, and rigorous numerical error
certification are separate work.

## Continuous native preview execution

The native editor's installed `CompiledProject` is the authored performance authority. Its immutable Map path, scalar curves, musical-clock mapping, prepared causal RMS curves, route composition and resolved landmark camera are evaluated together at the requested song seconds. Preview and sampled performance/video export enter the same Rust frame evaluator. A `performance/1` interchange conversion or independent interpolation of the editor lanes is not required, and the captured Lateralus rehearsal stays separate. The native registry has its own presentation controls; this does not add the standalone experimental score's accent channel.

The browser's playback adapter selects the media clock when monitoring an asset, or a monotonic clock when playing without monitored media. Buffering retains media time. If monitored media pauses or ends, playback stops at its actual position, even when the project extends beyond the asset. Seek within the monitored recording to resume; offline preview and export can still inspect the entire project. No wall-clock fallback jumps across a pause or EOF. Starting, pausing, editing and seeking are explicit transport contexts, not live C3 retargets.

At most one preview request is in flight and one latest request is waiting. Requests carry the installed revision and exact unrounded song seconds. Seek/pause/revision replacement invalidates obsolete replies and errors. During uninterrupted playback slow evaluations may drop intermediate samples but never interpolate missing frames. The Rendered readout reports the actual accepted sample time separately from the playhead. The renderer receives the resolved native parameters directly. This does not establish a minimum real-time frame rate, display/audio latency bound or numerical C3 certificate for every rendered pixel; unsupported geometry, out-of-range routes and missing sources still refuse under the native project rules. Saved projects retain their curve, routing, evidence and geometry semantics; new v7 projects use the sensitivity default described above.

Regression: `node --test scripts/project/editor-playback.test.mjs` and `node scripts/project/check-continuous-editor.mjs` after the native build and Chromium/FFmpeg setup. The latter edits a zoom curve through the editor, uses real prepared PCM modulation and Scale drive, compares actual WebGL uniforms at fractional times in one 60 Hz frame interval, tests a delayed obsolete seek, matches preview to export, and checks monitored-media EOF. It does not depend on studio recordings.
