# Metric timing validation after the first A/B audition

## Result

The original audition's longer visible tail under the quartic sensitivity field
is real. It does not establish generally better pacing. In a fixed suite of six
endpoint pairs, image-change timing favors each metric on different routes, and
one route reverses its ordering when only the camera changes. Retain the
sensitivity field as an explicit experimental authoring choice. These results
do not justify a global metric replacement.

This follows [the initial audition](342-metric-audition.md) and the viewer's
observation that Shore appeared finished around three quarters through the clip
while sensitivity continued moving. The new measurement checks both the opening
and the ending. Its reference is the existing stopped-anchor easing, including
intentional acceleration and deceleration.

All paths still come from the Rust native project compiler. The new Python code
is offline image analysis and reporting only. It supplies no runtime or training
metric, planner, easing policy, or renderer. Production defaults are unaffected.

## Fixed experiment

The six endpoint pairs below were frozen before compilation. Only the original
reference forward direction occurs in the preceding 54-route screen; the other
eleven directed inputs had not been tested. The five new endpoint pairs also do
not occur in reverse in that earlier screen. These are deliberate coverage
cases in the main cardioid and period-two bulb, not a random domain sample.

| Pair | Forward departure | Forward arrival |
| --- | --- | --- |
| Original cardioid reference | `[-0.25, 0.10]` | `[-0.25, 0.63]` |
| Cardioid oblique | `[-0.52, 0.14]` | `[-0.22, 0.40]` |
| Cardioid upper horizontal | `[-0.46, 0.27]` | `[-0.08, 0.27]` |
| Cardioid left vertical | `[-0.42, 0.08]` | `[-0.42, 0.43]` |
| Bulb interior chord | `[-1.10, 0.10]` | `[-0.90, 0.10]` |
| Bulb outward | `[-1.00, 0.06]` | `[-1.00, 0.24]` |

Every pair was requested in both directions, then in two predetermined fixed
camera conditions: overview at center `[0, 0]`, zoom `0.9`; upper detail at
center `[0, 0.65]`, zoom `2.5`. The new detail condition differs from the first
audition's `[0, 0.8]`, zoom `4` closeup. Camera changes leave all native `c`
samples exactly unchanged.

All projects last ten seconds, hold for the first and last second, and travel
from 1 to 9 seconds. Every metric pair shares authored anchors, native
`map-path/1` timing, 30 fps sampling, fixed camera, effective hue `0.35`,
saturation `0.85`, and brightness `0.65`. Each rendered panel is 555 by 490
pixels. The existing authoring-f64 Shore settings and sensitivity epsilon `0.5`
with operational-continuation policy remain fixed. No metric floor was tuned
against these results.

The complete inputs and predeclared interpretation are in
[candidates.json](342-metric-validation/candidates.json) and
[protocol.json](342-metric-validation/protocol.json). All jointly compiled
conditions were rendered. None was omitted for looking similar or favoring
Shore. Reverse directions and camera variants are related controls, not
independent route replications.

## What the timing diagnostic measures

For each pair, the unchanged Julia fragment shader renders the native frames
through the existing diagnostic EGL/GLES adapter. Measurements use uncompressed
RGB arrays before labels, overlays, or video encoding. Let `delta_i` be the mean
absolute per-channel change from frame `i-1` to frame `i`, in 0–255 channel
units. Within the active interval, define

\[
M=\sum_i\delta_i,\qquad C_i=\frac{\sum_{j\le i}\delta_j}{M}.
\]

Each trajectory is normalized by its own total image variation `M`, which is
also reported. The departure image contributes zero active change. The
diagnostic hypothesis is that, if the metric makes intrinsic path progress a
useful proxy for whole-image change, the cumulative image activity should
approximately follow the shared native stopped-anchor progress:

\[
S(u)=35u^4-84u^5+70u^6-20u^7,\qquad u=(t-1)/8.
\]

This is an explicit reference for comparing timing. It is not a perceptual law
or a claim that every desirable musical gesture should follow this profile.
Uniform wall-clock image change would be a different target and would discard
the authored endpoint easing.

The principal summary is

\[
E=\int_0^1|C(u)-S(u)|\,du.
\]

The tables report `100 E` in percentage points: average absolute cumulative
timing mismatch over the move. Smaller values indicate closer agreement with
this reference. Signed area and the maximum early/late cumulative discrepancies
remain separate in the data so opposite biases cannot cancel. Activity
quantiles, first/last-quarter fractions, and absolute total variation accompany
the normalized score.

For final-image proximity, the analysis records the first time after which
**every remaining active frame** stays within a specified mean absolute RGB
distance of the arrival image. A corresponding sustained departure measurement
uses the first image. Thresholds are 0.25, 0.5, 1, 2, and 4 channel counts. These
are explicit display-space diagnostics; none is asserted to be a human
visibility threshold. Changed-pixel profiles at channel differences above 1, 4,
8, and 16 counts provide additional descriptive measurements.

## Results across routes

The following table uses forward traversals only. Exact values, reversed
directions, threshold sweeps, and robustness results are retained in
[timing-summary.json](342-metric-validation/timing-summary.json).

| Pair | Overview `100 E`, Shore / sensitivity | Detail `100 E`, Shore / sensitivity | Timing result |
| --- | ---: | ---: | --- |
| Original cardioid reference | 7.41 / 7.46 | 3.07 / 11.87 | Overview near tie depends on sampling; detail closer under Shore |
| Cardioid oblique | 0.76 / 0.89 | 0.34 / 1.84 | Shore closer; overview difference small |
| Cardioid upper horizontal | 2.96 / 1.06 | 2.59 / 2.19 | Sensitivity closer |
| Cardioid left vertical | 3.70 / 2.18 | 1.43 / 4.37 | Ordering reverses with camera |
| Bulb interior chord | 0.70 / 1.53 | 1.07 / 1.67 | Shore closer |
| Bulb outward | 5.80 / 4.90 | 5.99 / 4.57 | Sensitivity closer |

The left-vertical result is a substantive counterexample to a universal timing
improvement. Identical native trajectories produce opposite orderings solely
through the fixed camera view. Both independently compiled directions and both
declared spatial/temporal sampling checks retain this camera reversal.

The original overview nearly ties on whole-envelope timing. Shore's median
image activity occurs at 4.287 seconds, sensitivity's at 5.711 seconds, against
the shared reference midpoint of 5 seconds. It largely trades an early
concentration of change for a late concentration. At 15 fps the small numerical
ordering flips, so this case does not establish a whole-envelope winner.

The viewer's observation about the tail remains supported:

| Original overview measurement | Shore | Sensitivity |
| --- | ---: | ---: |
| Activity in first quarter of travel, 1–3 s | 16.83% | 5.64% |
| Activity in last quarter of travel, 7–9 s | 4.70% | 21.33% |
| Sustained departure beyond 1 RGB count | 2.03 s | 2.50 s |
| Sustained final-image proximity within 1 RGB count | 7.10 s | 8.10 s |

The septic reference allocates 7.06% to each outer quarter. Sensitivity's later
settling persists across all five endpoint thresholds, while its opening also
departs later. A viewer may prefer that allocation for the gesture; the pixel
diagnostic does not override that preference.

Total accumulated image variation differs by at most 1.42% between the two
metrics within any paired condition. The minimum active total is about 33.3
channel counts accumulated over the move. These results primarily describe
timing redistribution rather than a large difference in total measured action
or normalization of an almost static image.

## Compilation coverage and controls

Shore compiles ten of the twelve directed routes. Sensitivity compiles all
twelve. Both cameras therefore yield twenty rendered pairs; four requested
view instances have no Shore counterpart. The two unique Shore failures are:

```text
cardioid-reference-reverse:
Map span departure → arrival: Map geometry is singular (cut_locus)
at [-0.66397961, 0.50293243]

bulb-outward-reverse:
Map span departure → arrival: Map geometry is singular (cut_locus)
at [-0.75098895, -0.01907675]
```

These are failures of the implemented shooting solve, not evidence that a
reversed geometric path cannot exist. The comparisons did not substitute
reversed frames for failed native compilations or relax validity checks.

For routes with both native directions available, comparing `c_forward(t)`
with `c_reverse(10-t)` yields a maximum discrepancy below `7.51e-7`, below the
corresponding native span tolerances. Exact reversal would preserve `E` because
`C_reverse(u)=1-C(1-u)` and the reference is symmetric. Reversed results are
therefore consistency checks, not additional independent timing wins.

[native-summary.json](342-metric-validation/native-summary.json) preserves the
actual solver diagnostics, refusals, source/export fingerprints, and 337 native
and packaging checks. All 44 available exports preserve exact anchors and
stationary parameter holds. All twenty pairs pass the existing fairness
validator. Regeneration on the recorded native base produces exactly the same
`c` samples and solver diagnostics as the prior audition base.

## Measurement verification and limits

All twenty paired departure images and all twenty paired arrival images are
pixel-identical. Held-frame RGB drift is at most `4.22e-6` of active accumulated
variation. An independent recomputation of all forty primary error values from
the saved raw deltas, using the Beta(4,4) CDF for the reference, agrees within
`5.6e-16`.

The declared robustness checks use 2-by-2 spatial averages of the captured
images and every other 30 fps frame, giving 15 fps. Nineteen paired conditions
retain their primary ordering under both checks. The only ordering change is
the original overview near tie. Pixel-difference thresholds are auxiliary
profiles; their temporal resolution and weighting differ from raw RGB MAE.

The exact GLSL ES shader runs in Mesa EGL/GLES. This is an offscreen rendering
diagnostic; browser execution remains unvalidated in this environment. The
HTML auditions embed the canonical browser renderer and shader, and the EGL
adapter remains protected by its audited canonical-adapter source hash.

Raw RGB activity depends on crop, contrast, shading, resolution, and temporal
sampling. It is neither optical flow nor calibrated perceptual motion. These
six routes cover two interior components and do not test general Shore
crossings, exterior dust, moving cameras, musical preference, or joint camera
and seed choreography. The quartic field remains a marked-response operational
construction, not a certified whole-image sensitivity metric.

## Consequence for the instrument

The evidence supports an explicit, auditionable metric choice. It does not
support using increased late activity as the sole acceptance criterion, nor
does it establish a metric that automatically preserves visual pacing across
views. If the authoring contract is that a given easing means comparable visual
timing, evaluation must specify the camera and check the entire phrase.

Any later attempt to correct timing should first isolate progress along a fixed
route, preserve native C3 execution, and test against this retained suite.
Changing route geometry and timing together would make the cause harder to
identify. No image-derived clock or corrective production policy is introduced
by this experiment.

## Reproduce

The native export base is
`6d71d619a651976855a564d7e4b7e8fc6319d61f`. The report/tool commit is separately
identified by Git history. Measured HTML and export source metadata retain the
native base; they are not relabeled as if a later packaging commit generated
the earlier trajectories.

Before publication, the generator was also rebuilt at main
`2a4ce187eb3a14d3d52547d2ad66eeb9658c627e`. All 89 exported project,
performance, and screening files match the measured run byte for byte. Relevant
project/geometry code and the shader/adapter are unchanged between these bases.
[publication-base-check.json](342-metric-validation/publication-base-check.json)
records this check; the measured images and analysis remain unchanged.

From the repository root:

```bash
cargo run --locked -p runtime_core --release \
  --features experimental-sensitivity-atlas \
  --example metric_planning_audition -- \
  /tmp/fractalsync-validation/exports \
  docs/research/342-metric-validation/candidates.json

node scripts/project/metric-validation.mjs \
  --input /tmp/fractalsync-validation/exports \
  --output /tmp/fractalsync-validation/views \
  --source-commit "$(git rev-parse HEAD)"

python scripts/project/metric-audition-analysis.py \
  /tmp/fractalsync-validation/views/*-overview.html \
  /tmp/fractalsync-validation/views/*-detail.html \
  --output /tmp/fractalsync-validation/analysis.json

python scripts/project/metric-validation-report.py \
  /tmp/fractalsync-validation/analysis.json \
  /tmp/fractalsync-validation/report \
  --manifest /tmp/fractalsync-validation/views/auditions.json
```

The presentation directory must be empty before packaging, so old successful
HTML cannot survive a newly refused condition. Report generation requires
exactly the full presentation manifest and verifies measured HTML hashes before
writing summaries or plots. Open `views/index.html` for all available native
comparisons and refusals. Each audition HTML is self-contained.

Use the project's Python environment with NumPy 2 or later, Pillow, Matplotlib,
and system EGL/GLES. The recorded run used NumPy 2.3.5 and Mesa llvmpipe
25.0.7. The analysis file includes all 300 raw samples per metric, fingerprints,
backend identity, normalized curves, threshold profiles, and diagnostics. Its
SHA-256 is
`6d3c0005c638734e9e378d088ffeb183eeb7a5f272fc6bf02c738161b719c5d2`.

Validation also covered the diagnostic's exact-reference, asymmetric-reversal,
zero-activity, and odd-dimension averaging cases; packaging stale-output and
partial-report refusals; source syntax; and the architecture guardrail. The
native generator was rebuilt against both recorded bases, and the guardrail
passed before and after the intervening main merges.
