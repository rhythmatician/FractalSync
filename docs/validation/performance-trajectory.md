# Full-presentation trajectory audition and metric pacing

Follow-up to #355 / ADR 0005, refs #308, #320, #342. The approved recorded rehearsal, live Patchbay and legacy control/checkpoint semantics are unchanged. This adds a separate score and browser audition rather than changing the existing recorded performance.

## performance/1

The shared Rust execution document contains one time and four ten-component vectors at each knot, in this order:

1. seed real and imaginary
2. camera center real and imaginary
3. natural log of magnification, unwrapped camera rotation (radians)
4. unwrapped palette phase (turns), saturation
5. brightness, accent

The first and last knot are at rest; each internal knot owns the full common jet. All five pairs use the existing trajectory/1 septic kernel, with one common clock. sample returns 40 values grouped by derivative order; render_values returns ten positions with magnification exponentiated. PyO3 and WASM call the same Rust implementation. The phase and angle are lifted authored values; no shortest-path branch selection is imposed. The renderer's palette phase is periodic. This is not yet OKLab color or continuous harmony interpolation; harmony is fixed and the new audition does not use the historical CSS palette switches, background or echo. The independent camera center is authored, not a landmark tracker or proof of continuity for lock/reacquisition.

The bounded channels are screened using the actual stored Bézier control polygons, a sufficient convex-hull test. Reject a potentially out-of-range curve rather than clamp the executed curve. Log zoom respects the renderer's positive minimum and finite float32 magnitude range. These are real-arithmetic range arguments applied to floating-point controls, not interval-certified roundoff or guarantees of visible fidelity at deep zoom.

## Causal level modulation

A normalized held input x(t) is represented by strictly increasing time-stamped observations. Let H(u)=35u^4-84u^5+70u^6-20u^7 on [0,1], extended by 0 and 1. The output is

    y(t) = x_initial + sum_j (x_j - x_(j-1)) H((t-t_j)/tau).

Future events contribute zero. Only transitions not yet finished need evaluation; the last completed held value supplies the base. This equals convolution with the nonnegative unit-mass kernel H'/tau. Thus the exact output is in the convex hull of the held levels, including with rapid overlapping observations. Each step has matching first three derivatives at its endpoints, so finite event histories give C3 output. A dropout can be represented by a timed neutral-level event; an actual live source-loss policy is not implemented.

The kernel is symmetric on [0,tau] and has centroid tau/2; that is its low-frequency group delay, not an onset deadline. A larger tau attenuates faster variation. The initial experiment blends authored brightness and the causal drive with a fixed mix in [0,1], preserving C3 and normalized range in exact arithmetic. This is not the editor's signed additive routing contract and does not replace it. The test fixture uses synthetic observations; it does not yet ingest real RMS or CycleBank live. No blanket pixel smoothing or derivative-magnitude limit is asserted.

## Audition

Use the existing rehearsal server and compiled web WASM:

    wasm-pack build wasm-orbit --target web --out-dir ../frontend/public/wasm
    node scripts/lateralus/serve.mjs path/to/rehearsal.json path/to/audio.mp3

Open http://127.0.0.1:3191/performance. The independent page loads the synthetic demo and accepts a performance/1 file while paused. The preview time is an offline sample. During media playback the Rust score is evaluated at actual media time; no independent force integration or per-channel frame interpolator. Invalid files preserve the active score. The historical /rehearsal page is unchanged.

The Chromium smoke harness uses the canonical JuliaRenderer and shader with compiled WASM, captures synthetic score frames, checks replay at the same time, verifies a refused import preserves the score, and reports simple downsampled RGB differences. It is not a real-media latency or artistic comparison. CI uploads the screenshots/report as separate evidence.

## Offline metric pacing

    cargo run -p runtime_core --example pace_trajectory -- docs/examples/trajectory-seed-demo.json tmp/paced.json 2.0

The planner screens an existing C3 trajectory on two different time grids, uses the static Map metric to estimate length and peak speed, and chooses a single positive dilation of its entire clock. A positive dilation preserves spatial geometry and C3 joins while dividing derivatives of order j by the jth power of the dilation. It does not preserve fixed musical arrival times, locally equalize sensitivity, or preserve a currently executed nonzero live jet, and must not be used as a live retarget algorithm. No geometry refusal is replaced by a Euclidean fallback. The current metric and Manual Flight geometry continuation supply cost only, without running the bowl forces.

The sampled peak is checked again after retiming; neither the speed bound nor provider validity between samples is certified. There is no global radius-two restriction in the new executor. The quartic sensitivity provider in #351 is not imported into this stack; a later comparison can supply a new metric to the same screen. Route selection and shape optimization, live retarget timing, Scale/Twist chart continuation, and musical landmark timing remain follow-ups.

## Validation boundary

Rust and Python tests use independent endpoint/midpoint and derivative formulas. Existing trajectory/1 and legacy golden fields are not modified by the separate score version. The rendered check is configured in CI. This work was assembled through the GitHub repository API because the development checkout/toolchain was unavailable; no local Cargo, PyO3, WASM or browser pass is claimed by this note.


## Direct live destination audition

Open http://127.0.0.1:3191/performance-live with the same server. A new explicit
context initializes at rest. The user chooses a destination pose and duration;
the Rust live executor stages a candidate for every coordinate pair, including
a convex-hull screen for bounded controls. Failure in any pair rejects the
entire command, including its clock change. The accepted plan carries its
actual full jet into the next retarget. The UI uses monotonic browser time,
not a simulation timestep, and renders only the Rust-evaluated pose. This
provides a separate force-free manual alternative, not a migration of the
legacy cockpit UI or trained Patchbay controller. There is no implicit
geodesic or duration optimization in this live mode. Commands are explicit
rest targets, not a high-rate stream of independent audio target commands.
