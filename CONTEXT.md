# FractalSync — Context

FractalSync is a geometry-native musical instrument for choreographing Julia
set performances. The native project editor is the primary authoring workflow.
Rust compiles the saved project and evaluates the performance for preview,
seeking and export. New native v7 projects use sensitivity geometry, coupled Scale/Twist spline
authoring, and an automatable/audio-routable Shore permeability limit. Landmark
tracking, preview, seeking and export consume the same compiled trajectory. The
learned Player is a future consumer of the instrument interface. Existing live and training workflows retain their contracts.

Native v7 also provides an experimental observed-rhythm source. Persistent
frequency/confidence criteria select canonical temporal evidence, with explicit
phase projection, causal C³ reconstruction and separate evidence diagnostics.
Prepared reference availability and actual live delivery remain distinct.
The [controlled baseline](docs/research/326-rhythm-source-characterization.md)
finds good stationary-rate tracking but persistent selection during zero PCM
and slow adaptation to changing rates. An explicit
[recent-evidence profile](docs/research/326-recent-temporal-evidence.md)
adds shorter bank memory and three-period observed-phase input qualification.
It improves the controlled transition and silence cases, but loses a weaker
shared-carrier rhythm and delays reacquisition. Legacy remains the default;
representative passages and intended visual behavior are the next authoring
input before selecting or promoting an evidence policy.

See [Studio convergence](docs/studio-convergence.md) for the authoring milestone
and criteria for retiring older paths.

## Glossary (from docs/DOMAIN_CONTRACT.md)

- **The Map** — Mandelbrot set, connectedness atlas of the quadratic Julia family
- **c** — current position on the Map; selects the Julia set on screen
- **Inside / Outside** — c within / beyond the Map (connected vs dust Julia set)
- **The Shore** — edge of the Map; richest visual structure
- **Energy / Brightness** — loudness / high-frequency character of the music
- **Map Surface** — geometry and metric for motion cost, routes, and timing
- **Trajectory executor** — continuous motion with position, velocity, acceleration, and jerk retained at retargets
- **Player / Controls / Hands off** — performance choices and their continuous execution policy
- **Physics** — legacy force execution retained for historical replay and consumers awaiting migration

See `docs/DOMAIN_CONTRACT.md` for the full domain contract (obligations, world facts, design discipline).

## Key technical contracts

### Rust-first parity (ADR 0001)
`runtime-core` is the single source of truth for all runtime-consumed math: orbit synthesis, geometry, feature extraction, minimap, and visual metrics. Mirrors (`backend/src/cspace_proxies.py`, `backend/src/python_feature_extractor.py`, `frontend/src/lib/canonicalFeatures.ts` via `wasm-orbit`) must stay in behavioral parity, verified by `shared/golden_vectors.json` and `scripts/preflight_parity.py` (wired into `backend/train.py`). See `docs/adr/0001-rust-first-parity.md`.

### Continuous trajectory execution (ADR 0005)

The 2026-12-02 owner decision makes Rust-owned C³ trajectory execution the
destination architecture for the visual instrument. Map geometry remains useful
for cost, planning, and timing; thrust, gravity, friction, and a work ledger are
not requirements of direct trajectory execution. The first implementation supplies
an analytic Cartesian seed path, a causal executor, shared bindings, and an
explicit rehearsal audition. Live Patchbay, Manual Flight, modulation, and other
presentation controls remain separate migration work. Preserve the approved
Lateralus recorded replay and legacy controller semantics.

Scale and Twist are authoring coordinates for one shared intrinsic path; the new
Cartesian executor alone does not implement that planner. No global `|c| < 2`
limit applies to the instrument. See `docs/adr/0005-trajectory-execution.md`.

### Versions
- `FEATURE_VERSION` (`runtime-core/src/features.rs`): current `features/2`. History: `features/1` causal baseline (fixed transforms, frame-major), `features/2` flux-mean fix. Bumped with `shared/golden_vectors.json` regeneration in the same commit; browser and trainer refuse mismatched `feature_version` in ONNX metadata.
- `CONTROLLER_VERSION` (`runtime-core/src/controller.rs`): current `orbit-controller/6`. The experimental two-source gesture is separate from `OrbitController::step`. Same refusal/stale-golden guards as above.
- The trajectory execution contract is versioned independently as `trajectory/1`.
  Adding it does not change the historical `orbit-controller/6` contract.

### Legacy controls training ↔ browser contract
Training with `--controls-version controls/2` exports a versioned `player_location` input alongside `audio_features`. Rust packs the pre-action position and Cartesian velocity, the signed log-scale and angle response on two axes of the local metric-orthonormal frame, and a directional validity flag. The rates describe the deep inverse-return response of the marked repelling fixed-point branch. They are zero with validity off when the branch or geometry is unavailable. Training advances the Rust integrator between observations within each clip. ONNX inference reads its own current state before applying the returned controls.

Training exports ONNX (`opset 18`) + `*_metadata.json` with `input_shape`, `output_dim`, `parameter_names`, `parameter_ranges`, `feature_mean`/`feature_std`, `model_type: orbit_control`, `k_bands`, `feature_version`, `controller_version`. The browser (`frontend/src/lib/modelInference.ts`) loads them and refuses mismatched versions.

These metadata and refusal rules remain in force while this path is supported.
Moving a Player to trajectory commands requires an explicit model-I/O version and
training/runtime agreement; old force-control outputs must not be reinterpreted.

## Repository layout
- `runtime-core/` — canonical Rust runtime
- `backend/` — Python/PyTorch training pipeline + FastAPI artifact server
- `frontend/` — React + Vite + onnxruntime-web + `wasm-orbit` visualizer
- `wasm-orbit/` — wasm-bindgen bindings for the browser
- `shared/golden_vectors.json` — parity oracle generated by `runtime-core/src/bin/generate_golden_vectors.rs`

## Where to look next
- Domain: `docs/DOMAIN_CONTRACT.md`
- Architecture decisions: `docs/adr/`
- Agent guidance: `AGENTS.md`, `docs/agents/`
