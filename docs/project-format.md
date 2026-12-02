# Native FractalSync projects

This is the implemented native authoring workflow. Start with an empty project,
author its controls, and reopen it without a recorded Lateralus score or recovery
evidence. The existing Lateralus editor remains available for reconstructing that
performance. Its overlay JSON is a different document and is not silently imported.

The current native instrument exposes camera zoom and brightness. It supports
authored control sources and low/mid/high crossover RMS sources, persistent routes,
constant values and C³ septic envelopes. This is the first complete native project
workflow, not completion of the broader parameter registry, patchbay/matrix,
musical transport or instrument-regularity work in #326, #327, #320, #300 and #308.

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
| New | Creates a fresh project ID, two constant instrument parameters, empty routing/source/asset/marker lists and an explicit duration. |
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

Select a destination, an authored source or a route depth to use the shared
inspector. Constants do not create automation nodes. **Automate** makes an
explicit envelope. Nodes have stable identities; numeric edits, individual/group
dragging, undo/redo, deletion and double-click insertion modify the document.
The timeline ruler seeks independently of node selection. Markers label structure
and do not truncate or own envelopes. Source and route selection reveal the same
underlying values, not another copy of a curve.

Routes remain configured at zero depth and while bypassed. Their depth parameter
can itself have an envelope. Route changes and all other document edits pause
playback. This version does not claim continuous live retargeting while editing.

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
| `format`, `version` | `"fractalsync"`, `1`: document syntax and schema. |
| `engine_version` | `"fractalsync-project/1"`: interpretation and supported runtime behavior. |
| `id`, `title` | Persistent project identity and display name. |
| `duration_seconds` | Positive finite extent in song seconds. Musical-position clocks are not inferred from seconds. |
| `instrument` | Julia seed and the native instrument configuration. |
| `routing` | The existing `choreography_routing::Document`, including parameters, source descriptors, persistent routes and route-depth parameters. |
| `source_bindings` | Executable provider definition for each source ID. Every source has exactly one provider. |
| `assets` | Stable IDs, display names, media types, exact-byte SHA-256 hashes, byte lengths and optional relative locations. |
| `markers` | Stable marker IDs, labels and times. |
| `workspace` | Optional JSON object for selection, timeline viewport and audible-preview selection. It has no effect on Rust parameter evaluation. |

The file is validated by `runtime-core/src/project.rs`. Rust owns the schema,
defaults, source contracts, route composition, curve evaluation and export values.
Node owns local files, uploads, decoding and process lifecycle. Browser JavaScript
owns interaction, timeline geometry and shader bindings. There is no JavaScript
spline or modulation evaluator.

The native instrument's zoom uses the existing positive multiplicative route
composition; brightness uses additive composition. Both use the shared indexed
evaluators, not recovery's reference-output adjustment functions. Unknown source
types, dangling identities, duplicate IDs, unsupported units/clocks and invalid
bounds are rejected. Missing or invalid active sources prevent a resolved frame;
they are not silently interpreted as silence. Zero-depth and bypassed routes can
still evaluate without their source.

### Curves and regularity

Native v1 accepts constants and envelopes with `interpolation: "septic"`. Each
key stores `{id, time, value}`. Times increase strictly and remain within the
project duration. A segment between two values uses

\[
w(u)=35u^4-84u^5+70u^6-20u^7,\qquad
a(u)=a_0+(a_1-a_0)w(u).
\]

The first three derivatives of `w` vanish at both endpoints. Adjacent segments
and held endpoint extensions therefore join C³. This primitive stops through
third derivative at every node; it does not yet expose freely editable endpoint
tangent, acceleration and jerk constraints. The coefficient/derivative test
checks the actual shared polynomial, not a finite collection of sampled frames.

Zoom's editor uses a logarithmic vertical display. The existing routing evaluator
interpolates the stored **physical values**, not their logarithms. Positive C³
zoom also gives C³ log zoom, but those are different interpolation speed profiles.
Native v1 preserves the existing rule instead of changing historical behavior.

Native evaluation bounds negligible endpoint roundoff before composition. It
does not clamp an out-of-range modulated output into a discontinuity; invalid
combinations fail explicitly. Linear/quintic curves, segmented historical
baselines, activation windows, evidence scopes and weighted historical routes are
rejected by native v1. Keep those documents in the recovery workflow until an
explicit, equivalence-tested migration exists.

### Source providers

`authored` stores a constant or septic envelope as `value`. It is useful both for
musical control gestures and as an independent test of the whole routing workflow.

`audio_rms` stores `asset_id`, `band`, `low_hz`, `high_hz`,
`rms_window_seconds` and `normalization_gain`. These are static provider settings
in this version. They are not advertised as generic automatable processor ports.

The host decodes/downmixes media at its native sample rate. Rust owns canonical
resampling, hop timing, the existing three-band crossover and causal RMS. Its
`project-rms/1` provider starts with zero filter state and the existing crossover's
180/1600 Hz initial coefficients, smoothing toward the configured cutoffs over
50 ms. Persisted gain maps RMS with `1 - exp(-gain × RMS)`. There is no whole-file
min/max or percentile normalization.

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

The persistent Rust process validates, indexes and orders the graph once per
accepted document revision. Frame requests reuse that plan. Envelopes use ordered
nodes and binary search on seeks. The current IPC projection still allocates
inspectable output maps; it is not a hard real-time audio-thread API.

Media preparation runs only when requested or required for export. The saved
project remains editable with unavailable media. Relinking accepts only the exact
promised hash and byte length. References cannot escape the project directory
through relative traversal or symlinks. Required media is authenticated again
before export, including when an in-memory analysis cache already exists.

Analysis caches are keyed by source content, provider settings, engine version
and audio-provider version, plus the host decoder identity. Invalid or stale
caches rebuild from the source.
Constant/envelope/route/workspace edits retain prepared audio when source
configuration is unchanged. Source configuration or media changes invalidate the
affected provider keys. Each RMS trajectory retains about one value per canonical
hop, not decoded PCM or render-rate samples in the authored file.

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

The native schema and engine version are independently checked. Unknown fields
outside the intentionally open workspace object and unsupported versions are
rejected before replacing the session. There is no native v0 migration and no
lossy Lateralus-overlay import. Future schema changes require explicit migrations
and fixtures that prove saved intent survives.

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

cargo test -p runtime_core --test project_document --test project_audio
cargo test -p runtime_core --lib project::regularity_tests
node --test scripts/project/project-files.test.mjs scripts/project/workflow.test.mjs
node scripts/project/check-editor.mjs
node scripts/project/check-video.mjs
node scripts/project/benchmark-load.mjs 20000
```

The example has an authored source and persistent routes and opens without any
external media. Tests cover identity/evaluation round trips, malformed input,
failed/conflicting saves, missing/altered media, cache reuse, causal prefix
invariance, portable recovery, source status distinctions and real browser edits.
Video is an offline use of the preview adapter, not a different curve evaluator.

Native project creation/export does not certify historical recovery fixtures.
Their authenticated evidence and tests remain in the existing recovery modules.

### Initial measurement and validation boundary

The included load harness was run in the Linux x86_64 development environment
with an unoptimized Rust build. A document with 20,000 envelope nodes occupied
1,217,055 JSON bytes. It also declared an unavailable 512 MiB asset, which was
not needed to open the authored state. The first measured request took 421 ms;
the median of eight subsequent requests was 310 ms (range 290–327 ms). This
measurement includes Node serialization, IPC, Rust deserialization/validation/
compilation and the normalized document response. It excludes media preparation
and is not a GUI startup or real-time deadline guarantee. The harness prints its
configuration and timings so those claims can be checked on another machine.

The focused native suites, existing scalar routing tests and real browser
workflow pass in this implementation. Broader base-branch gates are not green:
two historical routing adapter tests stop at `Pre2 fixture source hash mismatch`,
and the architecture guardrail reports existing inline cardioid calculations in
17 unchanged Lateralus recovery scripts. These checks have not been weakened or
added to an exception list by the native-project work. The PR records them so a
passing native slice is not mistaken for full recovery-suite validation.

## Next extensions

The stable seams are document → validated compiled plan → evaluated frame, and
source binding → prepared provider → timestamped signal. Extend those contracts
for the full parameter registry and typed processor graph before exposing more
ports in the GUI. Musical clocks need #300's transport/occurrence semantics.
General spline jets need #320/#308's endpoint and live retarget rules. Patchbay,
matrix and richer timeline layouts should remain projections of the saved graph.
None requires making ordinary projects depend on the recovery archive.
