# Migrating the remaining seed routes

The preserved score remains the reference. `scene-routing-recovery.md` gives
the scene-level comparison; this note describes an incremental migration,
not a claim that all controls have already been recovered.

The existing `runtime-core/examples/rehearse_lateralus_full.rs` generator
is already Rust and reproduces many current seed values. Extract its existing
per-frame seed calculation, with its dependencies and inputs, into a library
function rather than writing a second version. Keep the existing example as a
caller and compare every generated frame before and after extraction. Inputs
include the 60 Hz audio features, phrase and route data, finale samples, cue
times, and any history required by smoothing. Hash the actual assets: section
names alone are insufficient to reproduce their timing.

At 60 Hz, a scan of the preserved score against the regenerated score found
continuous seed matches within `1e-7` over these approximate intervals:
0–152.967, 170.800–273.033, 290–370.517, 377–381.900,
405.283–432.033, 441–486.933, and 520.650 seconds through the end. These
are output matches for the studio inputs, not proof that any parameter edit
can simply replace every value in an interval. Some early and late frames in
a scene include a neighboring transition. Use the frame-aligned output audit,
not the UI scene names, to set the exact scope of each recovery.

For each verified contribution, evaluate an original and edited version
against the same pinned inputs and apply their difference to the preserved
reference. This guarantees that an unchanged setting remains exact, while
retaining unrelated later edits. A simple additive difference is appropriate
only where the contribution is truly separable. Lobe limits, normalization,
tracking, interpolation, and crossfades are nonlinear: changes to their
inputs must rerun the entire affected operation, then subtract its original
output. Avoid pretending that a clipped direction is an independent gain.
Where a later operation replaces a seed rather than adding to it, rerun the
ordered operations on both original and changed inputs. Reject or explicitly
mark unverified combinations rather than stacking incompatible deltas.

## Later operations to recover, in dependency order

1. **Chorus 1 mini-Julia.** Existing `chorus1-recovered-automation.md` and
   its verified low/high recovery supply a starting seam. The zoom and tracked
   center are coupled to the moving mini-Julia; a change in c cannot safely
   leave its recorded camera center untouched. Compare before and after the
   zoom and preserve the mini-Julia framing.
2. **Post-chorus 2 cardioid route, 4:40–4:50.** The captured
   `post2-cardioid-run.py` in `session-automation-provenance.json` starts from
   a prior score, smooths a join, traces an arc-length-parameterized exterior
   cardioid path with power `2.1`, derives wobble from a Gaussian-filtered
   prior imaginary coordinate, and uses a deliberate two-frame snap. Extract
   the exact prior input and verify replay against the current score before
   exposing speed, path, wobble, or destination. The Gaussian filter uses
   future samples, so label this as studio/offline evidence, not live audio.
3. **Bridge-to-spiral and Human, 6:10.5–6:41.** Captured session commands
   39633 and 40083 show, respectively, a smoothed seed interpolation and a
   later Hermite-style replacement beginning at 399.2 s. Replaying command
   39633 from `lateralus-spiral-seed-journey.json` exactly reproduces all 360
   c frames at 371–377 s. It is a quintic smoothstep from
   `-0.8638978302549478 + 0i` to `-0.7447784989759795 - 0.11296212223279489i`.
   Command 39672 also exactly reproduces all 288 zoom frames at 371.2–376 s
   using Hermite interpolation of log zoom. Replaying command 40083 from
   `lateralus-before-human-delay.json` reproduces all 117 c and camera-center
   frames at 399–400.95 s exactly. The latter computes
   a tracked repelling fixed-point center from c, with endpoint velocity and
   acceleration fitted from recorded samples. These are coupled c-and-camera
   operations: expose start, end, or motion strength only after reconstructing
   the exact ordered intermediate score and validating derivatives and
   rendered framing. Earlier microdrift experiments are not automatically
   the final control: subsequent commands replace or modify their output.
   `scripts/lateralus/check_swing_recovery.py` and
   `scripts/lateralus/check_human_seed_recovery.py` reproduce these checks;
   their intermediate input scores currently live in local `tmp/live-setlist`,
   so retain and hash those inputs before treating them as durable assets.
4. **Guitar solo 2 pit stops, 7:12–7:21.** Captured
   `finale-pitstops.py` and `finale-reactive-attractions.py` contain the
   landing route, plus audio-reactive scale and turn perturbations and
   cardioid clipping. Their ordering matters. Confirm exact replay against
   the corresponding before/after files before exposing the path and gains;
   retain the final recorded segment where the proof does not hold.
5. **Finale through spiral-out, 7:23–8:40.** The 7:23–8:03.21 sawtooth
   has a separately recovered, hash-bound editable gain. From 8:06.93 to
   8:40.65, later seed and camera changes include the deep-zoom handoff;
   recover these as a coordinated camera-and-seed operation, not independent
   c edits. The offline deep-zoom remains an explicitly marked special case.
6. **Held-chord outro.** The seed from about 8:40.65 onward matches the Rust
   generator, including the start of the held chords. Extract and validate
   its actual low/high routing and timed drift; do not infer it from the
   fact that the final image is a zoom-out.

For every recovered stage, save reproducible provenance: reference and input
hashes, the input frame range, algorithm version, source timebase and whether
its signal is live, recorded, or uses future samples. Tests should establish
exact unchanged output, demonstrate a meaningful parameter change, check
scene boundaries and neighboring transitions, and reject mismatched inputs.
Short audio-synced previews remain necessary to assess the result visually.
