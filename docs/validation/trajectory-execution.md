# Continuous seed trajectory execution

This is the first implementation slice of [#308](https://github.com/rhythmatician/FractalSync/issues/308)
and [ADR 0005](../adr/0005-trajectory-execution.md). It executes the paired
Cartesian Julia parameter directly, without a force integrator. It does not yet
replace live Patchbay, Manual Flight, the pending choreography editor, or the
camera and presentation channels.

## Audition in the existing rehearsal

Build the browser bindings from the repository root:

```sh
wasm-pack build wasm-orbit --target web --out-dir ../frontend/public/wasm
```

Start the existing rehearsal with a locally prepared score and recording, as in
the [Lateralus instructions](../research/lateralus/choreography.md). While paused,
use **Continuous seed path → Load path** and choose
[`trajectory-seed-demo.json`](../examples/trajectory-seed-demo.json), or another
valid `trajectory/1` document. **Restore recorded replay** restores the original
seed. Neither operation edits the recorded score.

The supplied five-second path is a numerical demonstration, not an improved or
approved Lateralus choreography. It includes a moving interior knot and ends at
`c=-10`; it then holds there. Camera and presentation continue to use the recorded
rehearsal. Use a separate authored revision to assess musical quality.

An active path is evaluated at the actual playback time on each render request,
including multiple requests inside one recorded frame interval. Paused imports
compile and validate before replacing the current path. Failed imports preserve
the active path. Live file replacement is rejected; causal live changes use the
executor API instead. Offline seeking starts a separate audition position.

## Shared runtime contract

`runtime_core::trajectory` contains three layers:

- `SepticSegment`: degree-seven endpoint-jet interpolation on its closed time
  interval. A general nonstationary endpoint is not clamped into a hold.
- `TrajectoryScore`: immutable knots with one shared jet at each join. First and
  last knots must be at rest; outside the interval the score holds those values.
- `TrajectoryExecutor`: a causal clock and current executed jet. A rest-target
  command samples the current trajectory at its command time, matches that full
  jet, and arrives at the new target at rest.

The jet is position, velocity, acceleration and jerk, each a Cartesian pair.
Time is in seconds. Binding samples use the shared layout
`[px, py, vx, vy, ax, ay, jx, jy]`. WASM and Python both expose
`C3TrajectoryScore` and `C3TrajectoryExecutor`; they call the same Rust pipeline.
Documents include `version: "trajectory/1"` and `knots: [{time, jet}]`. Unknown
fields, unsupported versions, invalid endpoint states and unordered times are
rejected. See the demo for the complete document.

For example, a Rust caller can change its destination during a move:

```rust
use runtime_core::trajectory::{Jet, TrajectoryExecutor};

let mut motion = TrajectoryExecutor::new(0.0, Jet::at_rest([-0.5, 0.2]))?;
motion.retarget(0.0, [-2.125, 0.0], 2.0)?;
let incoming = motion.advance(0.75)?;
let outgoing = motion.retarget(0.75, [-10.0, 0.0], 4.0)?;
assert_eq!(incoming, outgoing); // Position, velocity, acceleration and jerk.
let current = motion.advance(0.8)?;
# Ok::<(), &'static str>(())
```

Repeating a target deliberately replans its deadline. Call `advance` to keep
executing the current plan. Commands cannot move the live clock backward, and
rejected commands leave both clock and plan unchanged. A deadline must be
representably later than its start; coefficients and derivative polygons must
remain finite. These numeric validity checks are not artistic jerk limits.

The construction gives C³ joins in real arithmetic. Evaluation uses ordinary
floating-point arithmetic, with no interval rounding-error certificate or new
Lean proof. It neither limits derivative magnitudes nor asserts smooth pixels.
The Cartesian execution kernel also does not define an intrinsic Scale/Twist
route, a geodesic, or a metric-driven progress clock.

## The Map Surface as a cost

```sh
cargo run -p runtime_core --example trajectory_probe -- docs/examples/trajectory-seed-demo.json 1001
```

The probe evaluates the continuous path and then queries the existing Map metric.
It reports analytic jets, Euclidean speed, metric speed, and sampled trapezoid
length estimates. The default `manual-flight` metric profile uses its current
geometry continuation. No gravity, friction, potential or force step executes.
An optional final `map` argument selects the default Map provider profile.

Geometry refusal is reported separately and cannot change the executed path.
If any sampled query fails, the total intrinsic-length estimate is unavailable;
the covered-interval estimate is separately labeled. Sampling does not certify
provider validity or quadrature error between samples. This diagnostic uses the
existing metric, not the quartic sensitivity candidate in PR #351.

## Verification and limits

```sh
cargo test -p runtime_core --test trajectory --test trajectory_io
python -m pytest backend/tests/test_trajectory_binding.py -q
npm --prefix frontend test -- src/lib/__tests__/trajectory.test.ts
npm --prefix frontend run build
```

The Python test requires the current PyO3 build installed in the project venv.
The frontend compiled-WASM test requires the built package in `frontend/src/wasm`,
as supplied by CI. These generated WASM assets are not source changes.

The core tests include an independent degree-seven polynomial oracle for all four
jet components, time scaling, full-jet retargets, cadence independence, rest
holds, conjugation, `c=-10`, numeric refusal, strict interchange and golden replay.
The Python and Node-WASM tests enter the public bindings and replay the same
golden score and causal commands. Node verification can be reproduced with:

```sh
wasm-pack build wasm-orbit --target nodejs --out-dir ../tmp/trajectory/wasm-node
node scripts/check_trajectory_wasm.cjs tmp/trajectory/wasm-node/orbit_synth_wasm.js
```

The rehearsal DOM integration test uses the actual compiled Rust/WASM evaluator
with a substituted renderer. It checks fractional playback times within one
recorded frame, camera preservation, failed imports, live replacement lockout,
unchanged reference frames, and complete recorded renderer-parameter restoration.
It is not a WebGL or real-media clock test.

For an actual browser and renderer check, start the rehearsal server and run:

```sh
node scripts/lateralus/check_trajectory_rehearsal.mjs http://127.0.0.1:3191/trajectory-rehearsal docs/examples/trajectory-seed-demo.json
```

That check needs Playwright Chromium or `CHROMIUM_PATH`. No rendered comparison
was obtained in the development workspace: its Chromium executable was missing
and the browser download returned HTTP 403. Musical quality, actual morphology,
clock/modulation composition, the sensitivity-field candidate and broader
consumer migration remain explicit follow-up work.

### Reconciliation with the merged choreography editor

The continuous seed audition is served at `/trajectory-rehearsal`, derived from the current `/rehearsal` page by the server after its presentation adapters. The captured `rehearsal.html`, evidence-byte manifest, approved score, and default editor iframe remain unchanged. On the derived page an active seed path overrides only the seed; restoring it returns to the current base (recorded score or accepted same-origin editor preview). The editor's existing automation contract is not replaced by this audition.
