# Native FractalSync projects

This is the implemented native authoring workflow. Start with an empty project,
author its controls, and reopen it without a recorded Lateralus score or recovery
evidence. The existing Lateralus editor remains available for reconstructing that
performance. Its overlay JSON is a different document and is not silently imported.

Native v3 stores one authored complex path for c on the Map Surface. Real and
Imaginary timeline lanes project that path and display signed Scale/Turn signal
contributions as stacked areas above its editable baseline. Crossover RMS can
drive either local direction, with automation on the route depth. Holding a c
node opens a local Mandelbrot preview of the actual compiled path.

Seven other scalar instrument controls, authored control sources, low/mid/high
crossover RMS, persistent routes, and an authored tempo/meter map remain
available. Their C³ Hermite curves support editable velocity, acceleration and
jerk. Map path anchors currently use zero temporal jets and a separate geometric
construction described below. Preview and exports execute the same Rust plan.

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

## File menu and editing

| Operation | Behavior |
| --- | --- |
| New | Creates a fresh project ID, seven constant scalar controls, one constant complex Map position, a 120-quarter-note/minute 4/4 reference map, empty route/source/asset/marker lists and an explicit duration. |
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
creates a physical-value septic envelope. **Derivatives…** converts the selected
constant or envelope to Hermite authoring, then exposes clock, interpolation
coordinate, endpoint continuation, and each selected node's velocity,
acceleration and jerk. Source and route selection refer to the saved control;
they do not create another copy of its curve.

For c, **Constant** stores one shared complex anchor and **Automate** creates
two endpoint anchors. The Real and Imaginary inspectors edit the coordinates of
the same node IDs and times. Moving either timeline projection recalculates the
geometric path and its signal contributions. Adding an anchor introduces a
zero-velocity/acceleration/jerk stop; unlike analytic insertion in a scalar
Hermite curve, it can change the intervening trajectory and timing.

Press a c node to show its neighboring path segments on a Mandelbrot raster.
The preview viewport stays fixed for that gesture. Pointer movement asks Rust
to compile a draft and return both path projections and stack boundaries. The
solid path is authored; the dashed overlay is the resolved driven position.
Release commits a valid edit as one undo operation and dismisses the preview.
Escape or pointer cancellation discards the draft. Failed geometry edits leave
the installed project unchanged. Missing audio leaves the authored path visible
and does not invent a driven overlay.

Nodes have stable identities. Numeric edits, individual/group dragging,
undo/redo, deletion and double-click insertion modify the document. For a Hermite
curve, **Add at playhead** splits the existing curve using its analytic jet;
double-clicking a specific value deliberately inserts a zero-derivative node at
that value. The timeline ruler seeks independently of node selection. Markers
label structure and do not truncate or own envelopes.

The **Musical time map** section edits tempo and meter event lists. Transport
shows seconds, bar/beat, meter and tempo, and accepts a quarter-note seek position.
The timeline remains a seconds/physical-value projection. A score-clock spline's
numeric inspector uses its stored quarter-note positions and per-quarter-note
derivatives. Rust supplies the mappings, node projections and evaluated traces;
the browser does not implement another clock or spline evaluator.

New connections start at zero depth so adding a route preserves the current
output, including parameters already at a bound. Set its depth to introduce
modulation. Routes remain configured at zero depth and while bypassed. Their
depth parameter can itself have an envelope or Hermite spline. Route changes
and all other document edits pause playback. This version does not claim
continuous live retargeting while editing.

For audio: import a recording, add one or more RMS sources, choose a band and
calibration gain, connect them to a parameter, then **Prepare audio analysis**.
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
| `format`, `version` | `"fractalsync"`, `3`: document syntax and schema. |
| `engine_version` | `"fractalsync-project/3"`: interpretation and supported runtime behavior. |
| `id`, `title` | Persistent project identity and display name. |
| `duration_seconds` | Positive finite playback extent in song seconds. It also bounds curve continuation and validation. |
| `instrument` | `{"kind":"julia","c_path":{...}}` in new projects. One versioned complex path owns c. Omitted `c_path` explicitly retains the legacy Cartesian lanes on migration. |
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

The three version fields have different jobs: native document schema `3`,
native engine interpretation `fractalsync-project/3`, and routing contract `2`.
The embedded reference map separately declares `project-transport/1`. Unknown
source types, dangling identities, duplicate persistent IDs, unsupported
units/clocks and invalid bounds are rejected before a candidate replaces the
session. Missing or invalid active sources prevent a resolved frame; they are
not silently interpreted as silence. Zero-depth and bypassed routes can still
evaluate without their source.

### Executable parameter registry

`runtime-core/src/project_registry.rs` defines the native capabilities under
`native-parameters/3`. The session returns descriptors, including stable IDs,
units, physical limits, preferred editor ranges, defaults, supported authoring
forms, evaluation rate and the actual renderer or processor target. The
surface instrument requires these seven stored scalar parameters:

| Parameter ID | Stored unit | Route composition | New-project default |
| --- | --- | --- | --- |
| `camera.zoom` | `zoom_factor` | `multiply_one_plus` | `1.35` |
| `color.brightness` | `brightness` | `add` | `0.4` |
| `camera.center_real` | `complex_coordinate` | `add` | `0` |
| `camera.center_imag` | `complex_coordinate` | `add` | `0` |
| `camera.rotation` | `radians` | `add` | `0` |
| `color.palette_phase` | `turns` | `add` | `0` |
| `color.saturation` | `normalized_scalar` | `add` | `1` |

Zoom composes positive one-plus route contributions using the existing indexed
multiplicative evaluator. Other controls use the indexed additive evaluator.
Route-depth units follow the descriptor: additive position, angle and color
controls use their destination units, while zoom and the legacy brightness
contract use `unitless` depths. These controls bind to the native Julia shader
adapter; no inert descriptor is presented as an available instrument input.

Supported `bounds` are validation limits. `preferred_bounds` choose an initial
editor viewport; they do not clamp, wrap or restrict the saved curve. A project
may narrow an instrument control's bounds and disable its automation or
modulation eligibility, but cannot relabel its ID, owner, unit, composition or
coordinate to acquire different runtime semantics. Rotation and palette phase
remain unwrapped, preserving multiple turns. This registry covers the native
preset's implemented scalar inputs, not every uniform or feature of the full
Julia shader.

The registry also exposes `julia.seed_real` and `julia.seed_imag` as
`map_projection` targets, and `julia.scale`/`julia.turn` as `map_drive` input
ports. In surface mode these four entries do not occur in
`routing.parameters`: neither the two path projections nor the two drive ports
may store separate scalar baselines. New paths start at `[-0.745, 0.186]`.
Real/Imaginary are editable projections but are ineligible for incoming signal
routes. Scale/Turn are eligible signal destinations but have no authored curve.
The runtime uses derived zero-baseline adapters to execute these two ports
through the shared typed routing engine; those adapters are never persisted.

### Map Surface path and Scale/Turn

`instrument.c_path` stores `version: "map-path/1"`, a seconds or score-quarter-note
clock, explicit geometry configuration, and shared nodes of the form
`{"id":"anchor","time":0,"c":[-0.745,0.186]}`. Geometry records the provider
version, raster SHA-256 identity, `d_ref`, `epsilon`, `lambda_sq`, and quality
policy. Default values come from the current canonical Map configuration, not
the Manual Flight bowl. Solver coefficients, sampled curves, rasters and chart
layers are derived data and are absent from the project file.

Each pair of distinct anchors is connected by a **local numerical geodesic of
the induced Map metric**. Rust solves the geodesic boundary-value problem with
RK4 shooting, checks step doubling and dense-output position error, and compiles
the result to shared C³ Hermite dense output. A septic time law brings velocity,
acceleration and jerk to zero at each authored anchor. Both planar projections
come from this one solved path. It is not an ambient hyperbolic geodesic, the
older cornered metric-grid prototype, a global shortest-path guarantee, or a
minimum-snap solver with arbitrary covariant endpoint jets.

The solver is local. Distant or ill-conditioned anchors may require an
intermediate anchor, and failures do not substitute a Cartesian segment. New
Map nodes must lie within the current provider domain `|c| < 2`. The default
`raster_bridge` quality policy permits resolution-limited provider samples and
reports them explicitly. `regular_only` rejects those samples. Both reject
singular, outside-domain and failed queries. The current raster is an
approximation: sampled checks and numerical error estimates do not prove true
Mandelbrot distance accuracy or smoothness between every queried point.
Compiled polynomial seams and authored anchor joins are structurally C³ in c
coordinates; their interpretation as a smooth intrinsic curve is conditional on
the geometry provider. The saved raster identity prevents substituting a
different field under the same provider contract version.

`map-drive/1` uses the existing marked repelling fixed-point response headings.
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

### Curves, coordinates and regularity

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

The compiler bounds-checks complete spans and continuation intervals using
Bernstein convex hulls with adaptive subdivision, not a fixed collection of
frame samples. Basic coefficient and subdivision arithmetic uses outward-rounded
enclosures. An inconclusive certificate is an error; derivatives are not changed
and overshooting curves are not clipped into their bounds. Log-coordinate
certificates additionally use monotonic `f64::exp` with a one-ULP outward guard,
and evaluation checks the physical result. This guard is not a formal proof of
the platform transcendental library's accuracy.

The reference map is piecewise affine in time. A hard tempo change can break
C³ after composing a moving score curve with that map. At every nontrivial tempo
change strictly inside the project interval, a score-clock spline must therefore
have an explicit node with zero velocity, acceleration and jerk, or be on a
structurally constant span/held extension. An approximately stationary sampled
point does not qualify. Invalid tempo or curve edits leave the current document
unchanged. Compiled authored controls retain the transport used for validation;
evaluation cannot substitute a different map afterward.

Rust owns GUI clock/coordinate conversion and physical node projection.
Conversions retain IDs and apply the derivative chain rule through jerk at each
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

`authored` stores a constant, septic envelope or Hermite spline as `value`. It is useful both for
musical control gestures and as an independent test of the whole routing workflow.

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

## Storage, media and efficient opening

The default working directory layout is:

| Path | Role |
| --- | --- |
| `Name.fractalsync` | Explicit authored save. |
| `media/<sha256>` | Imported media, addressed by exact bytes. |
| `.cache/<key>.json` | Regenerable compact RMS trajectory. |
| `.recovery.json` | Atomic recovery revision and, when needed, its portable source locator. |
| `.tmp/` | In-progress uploads, retained lazy archives and export intermediates. |

Opening an ordinary project reads and compiles the authored document, checks
asset availability and returns the editor state. It does not decode audio,
generate frame traces for the whole song, load Lateralus evidence or render video.
The editor requests a bounded trace for its visible time range separately.

The persistent Rust process indexes and orders the graph for each accepted
document revision. Frame requests reuse the compiled plan. Envelope and Hermite
spans use ordered nodes and binary search on seeks; frame evaluation does not
rebuild Hermite coefficients or repeat bounds certification. Parsing, explicit
validation and installation can repeat checks, so document-open cost includes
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
Opening leaves the original bytes untouched; the next explicit save writes v3.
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
cargo test -p runtime_core --test project_map_path --test project_map_drive --test project_v3
cargo test -p runtime_core --lib project::regularity_tests
node --test scripts/project/project-files.test.mjs scripts/project/workflow.test.mjs scripts/project/advanced-workflow.test.mjs scripts/project/map-workflow.test.mjs
node scripts/project/check-editor.mjs
node scripts/project/check-advanced-editor.mjs
node scripts/project/check-map-editor.mjs
node scripts/project/check-video.mjs
node scripts/project/benchmark-load.mjs 20000
node scripts/project/benchmark-map.mjs 32 5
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

Tests cover identity/evaluation round trips, v1 migration,
malformed input, failed/conflicting saves, missing/altered media, cache reuse and
invalidation, causal prefix invariance, portable recovery and source status
distinctions. Focused v2 suites additionally cover analytic endpoint jets, bounds
between nodes, finite continuation, score/seconds conversion, tempo/meter
boundaries, derivative-preserving coordinate conversion and analytic insertion.

The advanced host checks exercise actual `/api/transport` and `/api/authoring`
requests, registry metadata, migration/save/reopen, atomic rejection of unsafe
tempo edits, and audio cache dependencies. Authoring inspect/convert/move/insert
operations return projections or validated drafts; they do not modify the active
revision. `/api/update` compiles and installs an accepted candidate. Browser
checks exercise the corresponding controls and persistence. Video is an offline
use of the preview adapter, not a different curve evaluator.

`/api/map-authoring` similarly returns inspected nodes or validated constant,
convert, move, insert and delete drafts. `/api/map-preview` uses the same compiled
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

The v3 Map-path harness is reproducible with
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

Compiled spatial spans are immutable shared objects. Equal geometry and paired
endpoint coordinates permit reuse after retiming; moving one node changes its
two neighboring spans. Clock checks, branch certificates and raster identity
checks still run. A fresh process solves the path again; this version does not
persist solver caches or hide that first-load cost.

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
