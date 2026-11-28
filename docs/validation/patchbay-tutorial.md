# Patch-bay tutorial replay

Run these commands from the repository root with the project Python environment
active. The camera sweep uses the current Python runtime-core binding and
Playwright Chromium. The capture uses the same Julia shader as the browser.

## Generate geometry and camera inputs

```powershell
New-Item -ItemType Directory -Force tmp/tutorial-rebuilt | Out-Null
$env:PATCHBAY_ANCHOR_SPACING = "0.0002"
cargo run --release --manifest-path runtime-core/Cargo.toml --example patchbay_anchor_lesson -- tmp/tutorial-rebuilt/anchor-probes.json -0.7569 0.1439 -0.7559 0.1451 -0.7579 -0.1439 -0.753 0.147
Remove-Item Env:PATCHBAY_ANCHOR_SPACING
python backend/src/patchbay_camera_lesson.py --capture-sweep tmp/tutorial-rebuilt/camera-sweep.json
```

Pass those files to `patchbay_build_lesson_models.py` with
`--anchor-probes tmp/tutorial-rebuilt/anchor-probes.json` and
`--camera-sweep tmp/tutorial-rebuilt/camera-sweep.json --camera-held-sites 2 4 7`.
The anchor probes measure bounded Physics headroom. The camera sweep measures
rendered pixel changes from camera rotation at fixed Julia seed.

## Generate the recorded replays

Set `$audio` to the directory with the five recordings. The replay uses the
Rust sample clock and CycleBank through the current Python binding.

```powershell
python backend/src/patchbay_lesson.py --output tmp/tutorial-rebuilt/baseline
$baseline = "tmp/tutorial-rebuilt/baseline/fixed-bindings.onnx"
$replay = "backend/src/patchbay_audio_replay.py"
python $replay "$audio/TheGrudge.mp3" "$audio/RightInTwo.mp3" --binding reassociate --model $baseline --output tmp/tutorial-rebuilt/gain-train.json
python $replay "$audio/ThirdEye.mp3" --binding reassociate --model $baseline --output tmp/tutorial-rebuilt/gain-held.json
python $replay "$audio/TheGrudge.mp3" "$audio/RightInTwo.mp3" "$audio/ThirdEye.mp3" "$audio/Eulogy.mp3" "$audio/Stinkfist.mp3" --binding fixed --record-candidates --model $baseline --output tmp/tutorial-rebuilt/role-candidates.json
```

## Build the models and check the combined lesson

```powershell
python backend/src/patchbay_build_lesson_models.py --output tmp/tutorial-rebuilt `
  --role-candidates tmp/tutorial-rebuilt/role-candidates.json --role-held Eulogy.mp3 Stinkfist.mp3 `
  --gain-train tmp/tutorial-rebuilt/gain-train.json --gain-held tmp/tutorial-rebuilt/gain-held.json --gain-baseline $baseline `
  --anchor-probes tmp/tutorial-rebuilt/anchor-probes.json `
  --camera-sweep tmp/tutorial-rebuilt/camera-sweep.json --camera-held-sites 2 4 7 `
  --reprise-train "$audio/TheGrudge.mp3" "$audio/ThirdEye.mp3" `
  --reprise-held "$audio/Eulogy.mp3" "$audio/RightInTwo.mp3" "$audio/Stinkfist.mp3"
python backend/src/patchbay_reprise_fixture.py "$audio/Eulogy.mp3" tmp/tutorial-rebuilt/eulogy-quiet-reprise.wav
node frontend/scripts/check_patchbay_combined_lesson.mjs http://localhost:3186 tmp/tutorial-rebuilt/eulogy-quiet-reprise.wav tmp/tutorial-rebuilt reprise-navigation
```

Point the last command at a running development server with the current
WebAssembly build. The browser check requires Playwright Chromium. It verifies
the learned waypoint and arrival, gesture settings, reprise, and presentation
on this controlled passage.

### Excursion forecast on held audio

The live checker can record exact Physics inputs with
`PATCHBAY_CAPTURE_EXCURSION` when adaptive excursion is enabled. In the
Stinkfist passage from 22 to 25 seconds, replaying those inputs through the
same WASM entry points reproduces all 117 geometry-limited ticks out of 140.
With the same gesture at the candidate waypoint `(-0.7579, 0.1435)` and zero
starting velocity, fixed excursions of 0.25 and 0.5 hit no geometry limits.
Excursion 1.0 hits 58.

Repeating the last 16 or 46 commands at 22 seconds predicts zero geometry
limits in the next 46 ticks, while the actual commands at fixed excursion
0.5 hit 21. Holding four recent commands individually also misses that
transition at 22 seconds. At 22.4 seconds the held-command test predicts at
least one limit at the live position at all three excursions and none at
the waypoint. This is evidence for testing waypoint headroom under sustained
load. It leaves early warning at a routing transition unverified.

At the first blended tick (22.144 seconds), a one-second stress test holds
the new rotating source vectors and assumes both gains recover to 1. At
excursion 0.5 it predicts 28 geometry-limited ticks at the live position
and zero at the candidate waypoint. The live clip follows 0.36 seconds later.
This test uses the current source sample and a hypothetical gain recovery.

From the recorded state at that routing change, the existing waypoint
controller reaches the destination in 4.22 seconds. A three-second timeout
rejects that same approach. The routing preview therefore arrives in time
to revise the immediate gesture, while relocating to this waypoint for
that passage would require an earlier decision.

With the one-second Rust probe enabled on entry to rotating routing, the
live Player held excursion at 0.25 through the 134-tick interval starting
at 22.144 seconds. Geometry limits fell from 117 to 69 and moving
intervals rose from 20 to 68 (movement above `1e-8` in parameter space).
The cap is held through the rotating gesture and cleared on exit or
navigation. The result tests a runtime policy on this passage. Whether the
Player should keep, lower, or later release the cap remains a training
question.

The two-second probe reduced the Stinkfist count further to 48 geometry
limits. To check the displayed result, render every fourth analysis tick
from the exact captures at 256 × 256 with a fixed palette and camera.
Identical seed rerenders matched pixel for pixel.

| Passage | Changed intervals at zoom 1.6 | Median absolute RGB change at zoom 1.6 | Median at zoom 3.2 |
| --- | ---: | ---: | ---: |
| Stinkfist without the probe | 6 / 33 | 0.000 | 0.000 |
| Stinkfist with the two-second probe | 24 / 33 | 0.779 | 1.028 |
| Right in Two at excursion 0.0625 | 39 / 39 | 0.393 | 0.503 |

RGB change is averaged across pixels and channels in 8-bit units. This
measures image response. It leaves rhythmic legibility and the distinction
between apparent scale, turn, and residual deformation for further tests.

With periodic excursion rechecks, the live Right in Two passage widened
from 0.0625 to 0.125 at 29.056 seconds. A paired WASM replay kept excursion
at 0.0625, using the same starting state, source samples, gains, and
routing. Both paths had zero geometry limits. Across 16 frame intervals
after the decision, mean absolute RGB change increased from 0.276 to
0.367 at zoom 1.6 and from 0.384 to 0.518 at zoom 3.2. The renderer used
the same fixed palette and framing for both paths. The paired replay
supports a training comparison between two feasible actions with
different visible effects.

A 30-tick candidate sweep in Right in Two used the live starting state
and recorded inputs at four decision times. Excursion 0.5 completed all
30 ticks without geometry limits in each window. At 29.056 seconds, mean
absolute RGB change rose from 0.323 at 0.0625 to 0.927 at 0.5.
Excursion 1.0 produced a larger image change and hit nine geometry limits.
At 28.373 seconds, the two-second held-vector probe supported only
0.0625, while the recorded 30-tick gesture supported 0.5. These windows
can supply retrospective labels for a short-horizon excursion lesson.
Future source samples are available for labeling only.

The excursion labeler now includes 134 windows across Stinkfist, Right
in Two, and Third Eye. A first model using past requested rates and
held-command Physics outcomes was evaluated with each recording held
out in turn. Compared with fixed excursion 0.25, it reduced limited
windows from 33 to 27 across the recordings. Its mean excursion across
successful choices, with failed choices counted as zero, fell on every
track. The fit is an offline experiment and was not adopted by the Player.

The rotating phase forecast reproduces the current requested rates to
floating-point precision. Over the next 30 ticks, the forecast-selected
excursion hit geometry or throttle limits in 37 of 59 windows with
unchanged routing and no gain movement of 0.15 or more. The held-command
baseline hit limits in 34 of those windows, and fixed excursion 0.25 in
17. Gain and routing changes therefore explain only part of the miss.
The forecast output is available for training, but its widest predicted
excursion is unsuitable as a live decision rule on this evidence.

On 102 rotating windows, a held-recording fit combining phase, held-command,
and repeated-history rollouts reduced limited choices from 27 to 24
relative to fixed 0.25. Mean usable excursion rose on Stinkfist and fell
on both other recordings. A rule that used the same fit only to widen
above 0.25 never widened at the evaluated confidence threshold.
Predicting the number of limited ticks instead of a binary outcome also
failed to improve the tradeoff across all three recordings.

`PATCHBAY_LABEL_HORIZON` can shorten the replay horizon while keeping the
same causal observations. At eight ticks the phase forecast alone hit
limits in 36 of 106 windows, matching the held-command baseline. A
consensus rule capped at 0.5 and using all three forecasts hit 20 limits
versus 16 for fixed 0.25 and 24 for fixed 0.5. The consensus choice was
wider on successful windows than fixed 0.25, with failed windows counted
as zero. These are independent starting-state replays. In live use,
each excursion choice would influence the next starting state.

A continuous replay carried position and velocity forward and changed
excursion only during fully rotating routing. The eight-tick consensus
rule hit limits on 101 of 406 rotating ticks in Stinkfist, 11 of 457 in
Right in Two, and 236 of 804 in Third Eye. The existing recorded policy
hit 4, 5, and 152 limits respectively. Source signals, gains, and routing
were replayed from the recordings. These results favor evaluating learned
excursion choices over connected trajectories before deploying them.

Training on connected states improved the held Third Eye ranking of
feasible versus limited states for the same gesture and excursion from
302 to 351 correct comparisons out of 389. In continuous replay,
however, the trained policy hit 7, 6, and 174 limits on Stinkfist, Right
in Two, and Third Eye. Restricting changes to one doubling or halving
per decision yielded 4, 3, and 198. The recorded policy's counts were
4, 5, and 152. Neither learned variant was deployed.

Set `PATCHBAY_LABEL_CONNECTED=1` and `PATCHBAY_LABEL_CONTINUATION=1`
to label connected starting states and evaluate the next window at
excursion 0.25. Each continuation starts at the end state produced
by the candidate action. In 512 examples, the widest immediately
feasible candidate led to a limited continuation in 138 cases.
A smaller immediately feasible choice also passed the continuation
in 90 of those cases. This label measures whether a particular
follow-up gesture stays feasible.

### Choosing source shape

Set `PATCHBAY_CAPTURE_SHAPE_FORECASTS=1` alongside
`PATCHBAY_CAPTURE_EXCURSION` to record circular and axis-aligned
commands for each tick, with solo commands for both sources. A paired
replay from the same Physics state can then render silence, each solo,
and the combination with fixed presentation. In 31 of 33 windows
across Stinkfist and Right in Two, each axis assignment lowered the
absolute similarity between the two solo image responses relative to
circles.

For a stronger target, measure each solo's independent contribution
to the combined image and score the weaker contribution, subtracting
0.03 per limited combined tick. A fit using only the past nine samples
and current position and velocity scored 0.207 on held Stinkfist and
0.135 on held Right in Two. The best fixed shapes for those recordings
scored 0.235 and 0.189 respectively. Per-window choices with access to
the rendered outcomes reached 0.274 and 0.196. The fit is an offline
comparison and the score is a render proxy for source visibility.

Retrospective shape choices held for three consecutive decision
windows scored 0.264 on Stinkfist, 0.196 on Right in Two, and 0.175 on
Third Eye. The best fixed per-track shapes scored 0.245, 0.193, and
0.125 respectively. This comparison breaks at gaps in eligible windows
and uses five candidates, including the intermediate ellipses. It
estimates the opportunity for sustained choices from independent
rendered windows. It does not evaluate transitions or carry Physics
state forward between decisions.

Rendering the same five shape candidates at zoom 3.2 preserved the
zoom 1.6 winner in 11 of 18 Stinkfist windows and 10 of 15 Right in
Two windows. Selecting the zoom 1.6 winner cost a mean 0.006 on the
source-visibility score at zoom 3.2 in each recording. These results
support measuring score loss across zooms as well as agreement on
the winning label. Both measures are from retrospective windows
with fixed presentation and matched initial Physics state.

A two-zoom shape selector used the recent rendered score of each
candidate at zooms 1.6 and 3.2 to predict the lower of the two scores
in the next window. In leave-one-recording-out evaluation, the ridge
selector scored 0.209 in Stinkfist, 0.129 in Right in Two, and −0.027
in Third Eye. A fixed shape chosen from the other recordings scored
0.193, 0.096, and 0.045 respectively. Picking the recent winner
directly scored 0.225, 0.184, and 0.006. The retrospective ceilings
were 0.275, 0.200, and 0.246 on 15, 12, and 25 paired windows.
Recent rendering helped on two recordings and failed to transfer to
Third Eye. The score includes the combined gesture's Physics limits.

`frontend/scripts/evaluate_patchbay_shape_headroom.mjs` compares
the recent winner with a selector that minimizes the current
30-tick Physics preview's limit count before using the recent score
to break ties. In Third Eye it improved the weaker-zoom score from
0.006 to 0.130 and reduced observed limits from 176 to 80 across
25 matched windows. In Stinkfist the score stayed near 0.225 and
limits fell from two to one. Right in Two stayed at 0.184 with zero
selected limits. The preview flagged 33 of 48 limited Third Eye
candidate windows and none of the three limited Right in Two
candidates. This evaluation uses independent replay windows at
excursion 0.25. It leaves continuous shape transitions untested.

Pass an optional output path to the evaluator to export matched
windows with candidate features and outcomes for training. A ridge
tie-breaker trained on candidates with the fewest predicted limits
used their recent scores at both zooms and shape identity. In
leave-one-recording-out evaluation, it scored 0.194, 0.121, and
0.122 on Stinkfist, Right in Two, and Third Eye, versus 0.225, 0.184,
and 0.130 for the recent-score tie-breaker. Selecting with hindsight
from the same screened candidate sets scored 0.273, 0.200, and
0.245. On Third Eye, it left 15 limits instead of 80. In these
windows the screen preserved much of the opportunity. The current
observations and model did not learn to exploit it on held-out tracks.

We also rendered the 30-tick decision-time CycleBank forecast for
each candidate, replaying silence, each source alone, and both
together at zooms 1.6 and 3.2. Ranking by forecast images alone
helped Stinkfist and lost ground on Right in Two and Third Eye. A
ridge tie-breaker combining forecast and recent image scores within
the same Physics screen scored 0.246, 0.184, and 0.137 in the three
leave-one-recording-out folds, versus 0.225, 0.184, and 0.130 for
recent scores alone. Selected limits were one, zero, and 67,
versus one, zero, and 80. This uses the same 52 independent windows
and offline 96-pixel forecast renders. It leaves live render cost
and continuous shape selection untested.

Reducing the forecast renders from 96 to 48 pixels per side and
sampling every sixth tick instead of every third dropped pixel work
to one eighth of the first experiment. The learned selector's scores
fell to 0.231, 0.181, and 0.129, with one, zero, and 80 selected
limited ticks. This setup lost most of the benefit of the larger
forecast renders over the recent-score baseline.

At 48 pixels, restoring the every-third-tick sampling gave learned
scores of 0.226, 0.187, and 0.126, with the same limit totals as the
48-pixel sparse setup. It improved Right in Two but failed to recover
the Third Eye gain. In this experiment, keeping the original temporal
sampling was insufficient to make the lower-resolution forecast a
useful replacement. Pixel work is a workload estimate, and these
runs did not measure the live frame budget.

Timing ten Third Eye forecast windows in headless Chromium measured
1.41 s mean and 1.46 s maximum for the two zoom passes combined.
This includes the 400 rendered frames, synchronous pixel readbacks,
and image statistics for five candidates, excluding browser startup
and Physics replay. Chromium used SwiftShader even without forcing
that backend. The audio decision interval is about 0.341 s. The
Physics screen left a mean of 4.6, 4.75, and 3.92 candidates tied
for fewest predicted limits across the three recordings, so screening
first would save only part of the render work. These measurements
rule out a synchronous implementation at the tested cadence on this
software renderer. Hardware WebGL timing has not been measured.

A cheaper shape model used four features from the parameter-plane
forecast paths for silence, each solo, and their combination. The
features describe each solo's independent contribution to the
combined displacement, their alignment, and their relative energy.
Training targets still came from rendered Julia images at two zooms.
Within the same Physics screen, leave-one-recording-out ridge scores
were 0.232, 0.113, and 0.169 on Stinkfist, Right in Two, and Third Eye,
with one, one, and 48 observed limits. Fixed candidate order scored
0.218, 0.088, and 0.081 with two, four, and 96 limits. The recent
image-score heuristic remained stronger on Right in Two. The
forecast-path model uses no images at decision time and has not been
integrated or tested in continuous playback.

The shape label exporter now computes these trajectory inputs through
the Rust WASM binding. It exports the four features and an unresolved
indicator for each forecast with both solo streams. All 260 candidates
in the three recordings matched the exploratory calculation within
`1.2e-16`. This pins the feature calculation for a future inference
comparison against the existing headroom selector.

Run `backend/src/patchbay_shape_ranker.py --output OUTPUT LABELS...`
with the project Python interpreter and one Rust label export per
recording. It writes one ONNX model per held-out recording and a
report, comparing the ranker against first-candidate order among
shapes tied for fewest predicted limits. All 52 held-out window
choices matched NumPy and reproduced the scores and limit counts
above. The model takes five trajectory features per candidate and
returns one visibility score per candidate. Use each fold's model
only with the corresponding held-out recording for comparison.

`frontend/scripts/render_patchbay_shape_labels.mjs` generates the
past and future image labels directly from a browser capture. Run
both modes at zooms 1.6 and 3.2, using the same window stride, and
pass the four files to the headroom evaluator. A stride of four
added 16 complete Eulogy windows and four from The Grudge, bringing
the held-out dataset to 72 windows across five recordings. The
retrained ranker beat fixed candidate order in four folds. On The
Grudge it scored 0.168 versus 0.190 and incurred 14 limits versus
10. That fold has only four complete windows. Exported ONNX
predictions matched NumPy in all five folds.

The trainer accepts `--limit-penalty` and reports unpenalized
visibility and actual limits alongside the original evaluation score.
Across the 72 held-out windows, training weights of zero, 0.03,
and 0.06 produced 99, 102, and 117 limited ticks respectively.
Zero penalty on The Grudge reduced limits from 14 to 10 relative
to the default model, with a visibility drop from 0.273 to 0.240.
On Third Eye it reduced visibility from 0.229 to 0.222 and increased
limits from 48 to 50. These are offline choices from Physics-screened
candidates. The training weight is not a reliable way to order the
resulting policies by limit count.

In continuous playback with the 32-tick hold and eight-tick
override, the visibility-only folds reproduced every matched Julia
seed from the earlier penalized ONNX runs on The Grudge and Third Eye.
The Grudge still incurred 204 limits versus 198 with Physics ordering
over 1,968 ticks. Third Eye still incurred 84 versus 112 over 1,406
ticks. Removing the penalty changed some independently replayed
window choices but did not change the decisions reached in these
continuous passages.

`--within-window` trains on differences from the mean among each
decision's screened candidates. On Third Eye this raised the offline
score from 0.171 to 0.197 and lowered limits from 48 to 32 relative to
the absolute-score model. Eulogy gained 12 limits and The Grudge
still incurred 14. In two 30-second browser-checker runs with the
same hold and override, the relative model reduced Third Eye limits
from the Physics baseline of 112 to 77, with six retargets in both.
It matched the Stinkfist baseline of 229 limits and three retargets,
removing the regression of the absolute-score model in that passage.
In the other three held-out recordings, 42-second comparisons
with the same hold and override reproduced all 1,968 matched Julia
seeds on Right in Two and The Grudge. Those passages had three and
198 limited ticks respectively. Eulogy rose from 67 to 71 limits
and from four to five retargets. The relative model's Third Eye gain
therefore coexists with an Eulogy regression in the continuous
comparison.

In Eulogy, the relative model favored the line over the ellipse by
only 0.000228. The next 30 ticks had 22 limits versus 17 under Physics
ordering. The Third Eye decision that changed the trajectory had a
margin of 0.01187. Setting `PATCHBAY_TEST_SHAPE_RANKER_MARGIN=0.001`
in the checker reproduced all 1,968 Eulogy Physics-baseline seeds
and all 1,406 seeds from the improved Third Eye run. This threshold
was chosen after inspecting these passages and needs fresh validation.

With the margin frozen, a continuation of Eulogy from 42 to 65
seconds reproduced the Physics trajectory on all 1,078 matched
ticks. Each arm incurred 34 limits. The model scored two new ties
and agreed with Physics ordering on both, so this continuation
adds evidence for preserving the baseline but does not test a new
learned override.

The frozen margin was also tested on Third Eye from 30 to 48 seconds.
The ranker overrode Physics ordering on two of eight scored ties,
with score advantages of 0.0358 and 0.0257. The learned trajectory
incurred 165 limits versus 184 under Physics ordering over 844
matched ticks. The runs entered this passage with different states
because of an earlier override, so the aggregate does not isolate
the effect of the two new choices.

The checker now accepts `PATCHBAY_TEST_SHAPE_RANKER_STOP` in audio
seconds to fall back to Physics ordering during a continuous run.
Cutoffs at 31 and 35 seconds isolated the two later Third Eye
overrides. Each cutoff run matched the learned run's Julia seeds
through the decision at which it first differed. From 30 to 48
seconds, keeping neither later override produced 182 limits,
keeping only the first produced 181, and keeping both produced
165. The first reduced limits by one before the second decision.
The second reduced limits from 131 to 115 across the following
601 matched ticks, conditional on the earlier decisions.

At that second override, the ranker chose the turn-first line pair
over the circular pair. In the first 30 ticks, the learned branch
incurred zero limits versus one for the cutoff branch. In ten matched
render intervals beginning at the shared decision state, mean pixel
change increased by 2.7% at zoom 1.6 and 5.1% at zoom 3.2. Presentation
was held constant. This checks motion amount around the retarget.
These captures lack onset features, so timing alignment remains
unmeasured. A separate 16-tick replay of the captured solo and
combined commands from the shared decision state showed a tradeoff.
At zoom 1.6, the first source's partial correlation rose from
0.352 to 0.396 while the second fell from 0.351 to 0.335. At zoom
3.2, the first rose from 0.328 to 0.402 while the second fell from
0.343 to 0.319. The weaker-source score fell at both zooms, even
though the learned branch produced more overall image motion and
fewer later limits. These are image-based scores from one decision.

Extending the shared-state replay to 30 ticks preserved the same
tradeoff. Scoring only frames from offsets 12–29, after allowing
the 0.25-second shape transition to settle, the weaker-source score
fell from 0.332 to 0.316 at zoom 1.6 and from 0.351 to 0.324 at zoom
3.2. The first source improved at both zooms. Across the full replay
its solo branch also went from 12 limited ticks to zero, while both
combined branches stayed clear. The weaker contribution persisted
after the transition, so the loss cannot be explained solely by
frames rendered during interpolation.

In the same shared-state replay, increasing the second source's
gain by 12.5% during the learned shape raised the settled weaker-source
score from 0.316 to 0.354 at zoom 1.6 and from 0.324 to 0.357 at
zoom 3.2. Both exceeded the circular comparison scores of 0.332
and 0.351. All four counterfactuals for the adjusted shape ran
without limits for 30 ticks. Larger boosts improved the second
source while making the first the weaker one. This sweep directly
scaled the captured commands. It does not establish that the gain
controller would choose this adjustment or sustain the longer
playback benefit.

The 12.5% boost was a command-level counterfactual. Source two's
captured gain was already 0.99992 at the decision, and Physics
requires gains in `[0,1]`. It therefore cannot be applied as a live
gain action. Reducing source one's gain by 12.5% is within range.
In the settled image replay that reduction gave weaker-source
scores of 0.337 and 0.365, versus 0.332 and 0.351 for the circular
branch. In a 601-tick replay, applying the reduction for the first
30 ticks and then restoring the captured gain left 113 limits.
The unadjusted learned replay reproduced all captured seeds and
115 limits, and the circular-choice cutoff had 131. The long replay
retains the captured downstream commands, so it does not test later
policy decisions reacting to the adjusted state.

In the browser checker, `PATCHBAY_TEST_SHAPE_BALANCE_AT` schedules
the same 30-tick source-one reduction after a specified audio time.
In Third Eye the scheduled run matched all 1,649 prior seeds, then
changed the gain for exactly 30 rotating ticks. With later choices
free to react, the adjusted run incurred 96 limits over the next
601 matched ticks, versus 115 without the reduction. Both cleared
the first 30 ticks. This verifies the intervention in continuous
playback at one scheduled decision, with gain selection still
supplied by the checker.

At that decision, the 30-tick forecast in the parameter plane
also favored a reduction of source one. Its weaker partial
correlation was 0.371 with the captured gains, 0.416 with the
source-one reduction, and 0.330 with a source-two reduction. Across
ten scored Third Eye decisions, maximizing the weaker forecast
contribution preferred reducing source one five times, source two
three times, holding once, and abstaining once because both solo
responses could not be resolved. At 31.765 s the first source had
more displacement energy but the weaker independent contribution.
Comparing energy alone would have reduced the opposite gain there.
These are causal parameter-plane features. Only the scheduled
35.179 s intervention has a corresponding gain-adjusted image
and continuous playback evaluation from the initial investigation.

A later replay evaluated all ten decision windows from their own
shared post-decision states. It compared hold and a 12.5% reduction
of either source over 30 ticks, scoring the weaker contribution
across both zooms after the shape transition. Forecast selection
raised the mean image score from 0.222 to 0.230 and reduced combined
limits from 122 to 111. The hindsight image winner averaged 0.247
with 111 limits. The forecast choice lowered the image score in
three windows, including an increase from 17 to 18 combined limits
in one. These replays cover one recording and reuse captured commands.

Recomputing candidate selection directly from the WASM features with
a strict maximum and hold on exact ties selected a different action
in two of the ten windows than the earlier tally. Under this explicit
rule the score was 0.223 and the limit count was 115, against 0.222
and 122 for hold. The candidate Physics preview predicted zero
limits for all 30 candidates, so screening against the hold preview
made no difference. This exact rerun is the baseline for the strict
selection rule. The fixed forecast does not guard against the
observed limits in this gain experiment.

The shape label renderer's `gain` mode now produces the three gain
labels at each scored shape decision. It branches from the next
tick's Physics state, replays 30 captured commands, and renders
samples at offsets 12, 15, 18, 21, 24, and 27. Run it at both zooms
and feed the labels to `evaluate_patchbay_gain_balance.mjs`. The
strict selector reproduced Third Eye's 115 limits versus 122 for
hold. Six additional windows from Eulogy, Stinkfist, The Grudge,
and Right in Two lowered aggregate limits from 41 to 35. Mean
visibility improved on the first three recordings and was unchanged
on Right in Two. The windows were selected by availability of a
scored shape decision, and each additional recording contributed
only one or two windows. This is an offline gain baseline.

A leave-one-recording-out ridge fit used each candidate's five
trajectory features relative to hold and a target of rendered
visibility improvement minus a per-limit penalty. With penalty
0.03, it selected 148 limited ticks over the 16 windows, versus
150 for the forecast rule and 163 for hold. It scored lower than
the forecast rule on The Grudge, Eulogy, and Third Eye, and tied
on the other two recordings. The unpenalized and 0.01 fits incurred
161 and 156 limits. Since the small gain dataset already favors the
forecast rule on visibility, these fits supply no basis for deploying
a learned gain ranker. They also leave playback feedback untested.

`patchbayAdaptiveBalance=1`, together with `patchbayAdaptiveShape=1`,
enables forecast-based gain balancing in the Player. In a matched
30-second Third Eye check with the Physics shape selector, it chose
three source-one reductions and held twice. Limits rose from 128
to 130 over 1,406 matched ticks. The opt-in verifies live action
selection. Its tracking result differs from the checker experiment
below, which used the learned shape ranker and a longer passage.

`PATCHBAY_TEST_ADAPTIVE_BALANCE=1` tests the forecast rule during
continuous browser playback with the learned shape ranker. It
considers gain reductions at scored shape decisions and runs each
selected reduction for the following 30 ticks before restoring the
gain model's output. In Third Eye it selected five reductions across
seven decisions and cut limits from 242 to 219 over 2,250 matched
ticks through 48 seconds. Later shape choices reacted to the
resulting states. This comparison measures Physics only and uses
one recording. The policy remains in the checker.

Two more matched browser comparisons used the same shape model
settings in each arm. Automatic balance reduced Eulogy limits from
67 to 65 over 1,968 ticks and Stinkfist limits from 229 to 228 over
1,406 ticks. The checker selected one gain reduction on each track,
reducing source one in Eulogy and source two in Stinkfist. Across
ten matched image intervals at each decision, mean Julia motion
rose 4–12% in Eulogy and fell 1–6% in Stinkfist at the two zooms.
These measures describe motion amount and do not resolve how
well the two sources remain distinguishable.

Solo and combined replays from the shared post-decision state
resolved both sources in each of those windows. At zooms 1.6 and
3.2, the weaker-source score in Eulogy rose from 0.041 and 0.048
to 0.073 and 0.080. In Stinkfist it rose from 0.192 and 0.243
to 0.229 and 0.267. The other source's score fell at both zooms
on both tracks. The measurements use the settled frames from
30 ticks of captured commands and evaluate one gain decision
per recording.

In continuous browser playback with the 32-tick hold and eight-tick
override, the expanded Eulogy fold reduced limits from 67 to 55
over 1,968 matched ticks, with five retargets instead of four. The
expanded Stinkfist fold reproduced the earlier regression, leaving
241 limits versus 229 over 1,406 matched ticks and making five
retargets instead of three. Both are checker comparisons against
the Physics tie-breaker. Adding the two recordings did not resolve
the Stinkfist regression.

On The Grudge, a new matched 42-second checker run with the same
hold and override compared the held-out ranker directly against the
Physics tie-breaker. Both made nine retargets over 1,968 matched
ticks. The single learned tie decision left 204 limits over the
run, versus 198 for Physics ordering. The small offline regression
therefore also appeared in continuous playback on this passage.

Set `PATCHBAY_TEST_SHAPE_RANKER` to a held-out model path in the
browser checker to break ties among targets with the fewest predicted
limits. The current shape is still preserved when the preview finds
no improvement. In continuous learned-binding playback, ONNX changed
four of five ties in Third Eye and reduced limits from 101 to 82.
It changed two of two in Stinkfist and increased limits from 229 to
241. Right in Two retained the original target on its only tie and
stayed at three limits. These are matched comparisons with the
checker selector and no dwell, across 1,406, 1,406, and 1,968 ticks
respectively. Feature computation, ranking, and candidate checks
took 28–53 ms per scored decision. This is below the decision
interval but above a single 21.3 ms Physics tick. The checker awaits
the result during playback. The normal Player does not load this model.

A timing breakdown on a separate Third Eye replay measured 10.5–26.3
ms across five scored decisions: 4.6–13.2 ms to recheck candidates for
ties, 5.8–20.1 ms for trajectory features, and 0.10–0.18 ms for ONNX.
These timings start after the initial Physics selection and exclude
forecast generation. Two of five decisions already exceeded the tick
interval in this subset alone. A standalone WASM replay of the same
feature batches averaged 10.0 ms over 25 warm repetitions. The
ranker's matrix operation accounts for little of the delay.

The Rust shape preview now returns per-candidate limit counts with
its selection. The checker uses those counts to find ties without
replaying the candidate Physics. The counts and tie ordering matched
52 archived decisions, and the new Third Eye run reproduced all
1,406 matched seeds and 82 limits from the earlier ONNX run. With
the initial screening pass included, the five scored decisions took
15.0–24.7 ms, still excluding forecast generation. One decision
exceeded a Physics tick. The before and after timing ranges cover
different work because the earlier timing began after the initial
screen.

With the 32-tick hold and eight-tick override in both checker arms,
the ONNX ranker reduced Third Eye limits from 112 to 84 but increased
retargets from six to nine. In Stinkfist, it increased limits from
229 to 241 and retargets from three to five. Both comparisons use
1,406 matched ticks and the corresponding held-out model. Replaying
the two Stinkfist tie windows from a common starting state improved
the weaker-source image score at both zooms for the first tie and
reduced it at both zooms for the second. The hold rule did not
remove the Stinkfist regression.

The Stinkfist ranker preferred the second choice by 0.053 over the
Physics tie-breaker, compared with 0.026 for the first choice. The
larger margin accompanied the weaker source-visibility result. The
two runs had identical limit counts up to the second decision.
Over the following 30 ticks, the learned arm hit 22 limits versus
seven. Blending the current and candidate rate forecasts over
0.25 s as an approximation of the shape transition still predicted
zero limits for both candidates at that decision. The same
approximation broke two ties in Third Eye. Neither score margin
nor this approximate transition preview identified the Stinkfist
regression in advance.

Repeating the decision-time shape forecast out to 60 and 120 ticks
also left the regressing Stinkfist choice and its fixed-order
alternative tied at zero limits. On The Grudge, the learned
`scaleFirst` and fixed-order `ellipseScaleFirst` both remained at
zero through 120 ticks. The same stress test preferred the learned
target at the first Eulogy tie and at one Third Eye tie, but would
have rejected the first Stinkfist learned target, which had improved
the short-window source-visibility score. These comparisons used
the archived post-tick decision states. A longer repetition of the
same forecast did not expose either observed playback regression.

`PATCHBAY_CAPTURE_SHAPE_TRANSITIONS=1` records a second preview
alongside shape selection. It advances the same Rust shape transition
as the Player and begins forecast phases one tick after the captured
decision. It still extrapolates the current CycleBank state and holds
other controls fixed. The exact shape interpolation left both
Stinkfist choices tied at zero predicted limits, including the
regression. It distinguished one of the five learned ties in
Third Eye. This capture is observational. Both 1,406-tick comparisons
reproduced the prior learned trajectories exactly.

The browser checker can now run a continuous comparison with
`PATCHBAY_TEST_SHAPE_HEADROOM=1` and `PATCHBAY_CAPTURE_EXCURSION`.
The checker considers five targets every 16 captured ticks and
retargets through the Player's existing transition only when the
30-tick preview predicts strictly fewer limits than the current shape.
In Third Eye with sources 13 and 4 pinned and excursion 0.25, it
retargeted three times in 70 decisions. The matched 30-second
playbacks produced 140 limited ticks with the fixed shape and 60
with retargeting. Across 27 matched intervals around and after the
first retarget, mean pixel change increased from 0.296 to 0.576
at zoom 1.6 and from 0.361 to 0.801 at zoom 3.2. This measures motion
amount. It leaves source separability and learned source binding
untested in continuous playback.

With learned source binding and continuity models loaded, the same
browser comparison selected pair 13/4 on Third Eye and pair 8/6 on
Stinkfist in both runs of each recording. Across 1,406 matched ticks
per recording, limits fell from 169 to 101 on Third Eye and from
310 to 229 on Stinkfist. The preview chose 12 and three retargets
respectively. Both pairs of runs completed without browser errors.
No source replacement occurred in these passages. In 27 matched
intervals near the first Third Eye retarget, mean pixel change rose
from 0.301 to 0.514 at zoom 1.6 and from 0.415 to 0.677 at zoom 3.2.
The shape decision still ran in the checker, and the image
measurements still cover motion amount alone.

Extending learned-binding playback to 42 seconds exposed the effects
of retargets just before or after 35 seconds. Over 1,968 matched ticks
per recording, Right in Two fell from 121 to three limits with one
retarget, and Eulogy fell from 150 to 91 with ten. Both comparisons
kept the same source pair throughout and reported no browser errors.
From 34.75 to 42 seconds, mean pixel change rose 25% at both zooms in
Right in Two and stayed within 2% of baseline in Eulogy across 113
matched intervals. The Eulogy retargets sometimes alternated on
consecutive decisions, so stability of the selected shape remains
an open question even when accumulated limits fall.

`PATCHBAY_TEST_SHAPE_DWELL_TICKS` sets the minimum interval between
accepted retargets. At 32 and 64 ticks, Eulogy accepted four retargets
instead of ten and left 67 and 83 limits, compared with 91 without
dwell and 150 with the fixed shape. Eulogy's 32-tick dwell preserved
mean pixel change within 2% of fixed shape at zoom 1.6 and increased
it by 5% at zoom 3.2 in the 34.75–42 s window. In Third Eye, 32 ticks
of dwell reduced retargets from 12 to seven but raised limits from
101 to 130. Fixed shape incurred 169. Both results use learned binding
and matched playback ticks. A minimum hold improves persistence, with
a recording-dependent effect on Physics.

`PATCHBAY_TEST_SHAPE_DWELL_OVERRIDE` allows a retarget during the
hold when the preview predicts at least that many fewer limited ticks.
With a 32-tick hold and an eight-tick override threshold, Third Eye
overrode twice, accepted six retargets, and left 112 limits. The
unconditional hold accepted seven and left 130. Eulogy never crossed
the threshold and repeated its four retargets and 67 limits. Eight
was chosen from preview margins in these same recordings, so this
comparison is a development check rather than a holdout result.

Shape capture now records solo commands for the active shape on each
tick, including during smooth retargets. In Third Eye with learned
binding, we replayed silence, each source solo, and their combination
from each run's own live state near 12 retargets. At six matched
windows with measurable independent contributions in both runs,
the weaker source's mean partial correlation rose from 0.198 to
0.236 at zoom 1.6 and from 0.189 to 0.256 at zoom 3.2. The other six
windows had a degenerate solo comparison in the fixed-shape run and
were omitted from these means. The estimates include differences in
state accumulated during playback. They are image-based proxies for
source visibility and do not establish human recognition.

Repeating the comparison from the same initial position and velocity
in both branches reduced the state confound. From the fixed-shape
states, the six eligible windows scored 0.198 versus 0.229 at zoom
1.6 and 0.189 versus 0.252 at zoom 3.2. From the retargeted states,
ten windows were eligible and the separation narrowed to 0.233 versus
0.236 and 0.223 versus 0.243. The retargeted command sequence still
reduced mean combined limits from 11.5 to 8.2 per window from that
starting state. The checker verifies that the two solo commands sum
to the captured active command and match the applied rotating command
after excursion. Both equalities held across all 1,694 eligible
captured ticks in the two runs.

Shape forecast ranking now runs in `runtime-core`, exposed through
WASM. The checker still supplies the candidate forecasts and applies
the experimental dwell rule. Rust matched the previous ranking on
282 archived decisions. A new learned-binding Third Eye run reproduced
all 1,406 matched Julia seeds, 12 retargets, and 101 limited ticks from
the baseline browser-selector run.

`patchbayAdaptiveShape=1` enables an experimental selector in the
Player's normal playback path. WASM generates and ranks the five
candidate forecasts from the live CycleBank and Physics state. The
Player checks on the 16-tick audio grid during paired rotating motion
and applies a winning target through its existing shape transition.
With learned binding in Third Eye, this path accepted 12 retargets
and left 117 limits versus 169 for fixed shape over 1,406 matched
ticks. Its audio-grid decisions differ by one tick from the earlier
checker schedule in this run. This opt-in uses Physics headroom only
and does not yet include a learned shape model.

The live selector now holds each adaptive target for 32 audio ticks
unless the preview predicts at least eight fewer limited ticks. In
Third Eye it made six retargets, two at the first 16-tick opportunity,
and left 128 limits over 1,406 matched ticks. Without a hold it made
12 retargets and left 117. In Eulogy it made four retargets, all at least
32 ticks apart, and left 65 limits versus 150 for fixed shape over
1,968 matched ticks. The live selector uses its own audio-grid schedule.

With the same hold rule in live playback, Right in Two fell from
121 to 34 limits over 1,968 matched ticks and Stinkfist from 310 to
246 over 1,406. Each accepted two shape targets. Over 47 matched
intervals near and after the first change, Right in Two's mean image
motion fell 5–9%, while Stinkfist's rose by a factor of 2.6–2.8 at
zooms 1.6 and 3.2. In a new shape-evaluation recording, The Grudge
fell from 451 to 194 limits over 1,968 matched ticks with nine shape
targets. Both Grudge runs recorded three source replacements and no
browser errors. The 1,312 matched seeds through the first Grudge
decision agreed exactly. These checks evaluate the fixed Physics
selector and motion amount, with no listener judgments.

### Phase and Kepler attack alignment

`PATCHBAY_CAPTURE_ARTICULATION=1` records candidate timing commands and
the rolling audio feature window. Use the onset value from the newest
feature frame. The oldest frame has a zero onset at the start of the
window and gave a misleading zero in the initial audit.

In four Stinkfist windows with the largest positive onset changes, a
quarter-cycle first-source lead improved onset-rise-weighted Julia
image change in two windows with zero limited ticks. A phase lag
gave the highest score in a third window with zero limits. Every
candidate hit a limit in the remaining window. The replay held framing,
palette, and excursion fixed and used the recorded source estimates.

The same four-window comparison finds a different limit-free winner
from baseline in each Right in Two window. A quarter-cycle lag wins
twice, a lead once, and first-source Kepler once. In Third Eye, the
baseline wins twice, a lag wins once, and no candidate is limit-free
in the fourth window. These are retrospective labels from the
strongest onset rises in each captured passage.

Across 59 regularly spaced windows, a causal timing selector replayed
the last 16 commands over a 30-tick Physics preview. It ranked fewer
predicted limits first and used recent onset-weighted command magnitude
to break ties. The selected actions hit 1, 0, and 156 actual limits on
Stinkfist, Right in Two, and Third Eye, compared with 1, 0, and 199 for
unchanged timing. Mean onset-rise-weighted Julia image change improved
on Right in Two and Third Eye and fell slightly on Stinkfist. This
comparison uses independent starting states and instantaneous candidate
changes. Live transitions and their effect on later states remain to test.

In continuous Third Eye playback at a 0.125 excursion ceiling, both
the causal selector and fixed timing passed all 802 rotating ticks
without geometry or throttle limits. The selector made 33 decisions
using hold, lead, and lag. At fixed presentation across 266 paired
image intervals, onset-rise-weighted image change was 0.20669 with
the selector and 0.20861 with fixed timing. The parameter-motion
alignment improvement did not carry over to the image score.

At the same 0.125 ceiling, continuous Stinkfist and Right in Two
replays stayed free of geometry and throttle limits with either
timing policy. Across 131 and 147 paired image intervals respectively,
the selector increased the onset-weighted score at zoom 1.6 and 3.2
on both recordings. Mean image change fell at both zooms in Right in
Two and at zoom 3.2 in Stinkfist. The selector ran only in the browser
checker and the measured benefits depend on the recording and framing.

The paired render checker also reports image change weighted by onset
rise and divided by total onset rise. This exposes whether motion during
attacks increased in absolute terms. The selector increased this measure
by about 3% in Stinkfist at zoom 1.6, but reduced it by about 6% at both
zooms in Right in Two despite improving the relative alignment score.
Use both measures when evaluating a timing lesson.

A held-recording model trained on onset-weighted image change with a
penalty for limited ticks improved the absolute image measure by about
3% in Right in Two and 12% in Third Eye across the regular windows.
The Third Eye replay also had 43 fewer limited ticks. The same fit
reduced the measure by 16% in Stinkfist and introduced one additional
limited tick. Filtering its choices by the 30-tick repeated-history
forecast did not cure the Stinkfist regression and worsened Third Eye.
The fit was evaluated offline and was not used in continuous playback.

The combined `reprise-navigation` browser check also passed after the
live timing controls were added. It reached the learned waypoint at
15.531 seconds, resumed the gesture, and accepted the planted reprise
at 20.885 seconds. This check uses configured timing and shape lessons.

On 30 untouched Eulogy windows, the fit trained on the other three
recordings chose lead 26 times and lag four times. Its mean
onset-weighted image-change score was 0.0953, versus 0.1016 for fixed
timing. It reduced limited ticks from six to five. A retrospective
selection scored 0.1140 and held fixed timing in 11 windows.

A follow-up fit predicted improvement over fixed timing and chose a
change threshold using only the training recordings. It changed three
of 30 Eulogy windows, raising the score from 0.10157 to 0.10275 and
reducing limited ticks from six to five. It held fixed timing on all
other held recordings. This calibration avoided the observed
regressions, but also withheld potentially useful moves in Third Eye.

At the 11 Eulogy decision ticks from the live render preview, the
ONNX ranker's highest-scoring action from the fixed-timing trajectory
agreed with the preview action twice. The timestamps matched exactly,
and the comparison ignored the ONNX threshold. The two trajectories
can diverge after a timing change, so this comparison does not isolate
the effect of either score on identical Physics states.

In continuous Third Eye playback, the learned waypoint supported
excursion 0.25 on all 678 rotating ticks after arrival without a
Physics limit. Relative to the fixed-anchor run with a ceiling of
0.5, the waypoint run increased attack-aligned image change by
36% at zoom 1.6 and 30% at zoom 3.2 across 225 paired intervals.
A waypoint run with a ceiling of 0.5 produced more image motion
and hit limits on 103 of 678 rotating ticks. These runs compare
navigation and excursion configurations on one recording.

In a fixed-anchor Third Eye replay, a 12-tick gesture pause after a
wider plan cut later Physics limits from 76 to one. Halving excursion
for the same duration cut them to 53. At fixed presentation the pause
reduced attack-aligned image motion during the transition by 36–46%.
Halving reduced it by 11–16%. Both brought more image motion back in
the later interval. These are offline interventions at one decision
time. The replay continued processing audio throughout the reduction.

Delaying that pause by three ticks to reduce overlap with audio onsets
still left one Physics limit. Compared with the immediate pause, the
delayed pause produced 16% less onset-weighted image change at zoom 1.6
and 9% less at zoom 3.2 during the transition (nine matched intervals).
Across the replay (266 matched intervals), it gained 1% at zoom 1.6 and
lost 4% at zoom 3.2. This replay does not support choosing the pause
from audio onset overlap alone.

The half-excursion intervention preserved the most onset-weighted
image change of the three recovery options during the transition at
both zooms. The immediate pause produced the most during the later
interval at zoom 3.2, while the delayed pause led at zoom 1.6. Over all
266 matched intervals, half excursion and immediate pause differed
by less than 0.1% at zoom 3.2 despite the large difference in later
Physics limits. Keep transition and later image change as separate
label measurements so that a passage average cannot hide this tradeoff.

The recovery replay script reports prelude and post-decision limits
separately. In a Stinkfist passage starting at 16.043 s with the
60-tick widening prelude, only the delayed pause cleared both limits.
It reduced onset-weighted image change across 43 matched intervals by
14% at zoom 1.6 and 15% at zoom 3.2 relative to holding.

In Right in Two at 23.147 s, all three interventions cleared the
single limit when allowed to act without the widening prelude.
Halving excursion retained the most onset-weighted image change
among them, within 1% and 7% of holding at zoom 1.6 and 3.2. At
26.560 s, every intervention left the same single limit. With the
widening prelude, the limits in both windows occurred before the
decision. Use post-decision limits to assign credit to the action,
and retain holding as a candidate when recovery buys no headroom.

Set `PATCHBAY_RECOVERY_WINDOW` to `START:END` tick indices when running
`frontend/scripts/compare_patchbay_articulation.mjs` to report whole,
transition, and later image scores in one pass. The transition uses
matched intervals wholly inside the window. The later score uses
intervals beginning at or after the end tick. Use a common window for
all candidate actions, including hold.

Set `PATCHBAY_RECOVERY_RENDER_ORIGIN` to the running frontend URL
when calling `frontend/scripts/replay_patchbay_recovery.mjs` to write
an additional `-labels.json` file. It contains the replayed position
and velocity before the decision tick, that tick's captured audio
features and excursion, and four counterfactual outcomes with Physics
and image measurements. The outcome scores use future replay samples
and belong in supervision only. Split examples by source recording
when evaluating generalization.

With a shared 15-tick window, the Stinkfist delayed pause reduced
onset-weighted image motion by 97% during the transition at both zooms.
Later motion was within 3% of holding. In the first Right in Two window,
halving reduced transition motion by 29% and 23% at zooms 1.6 and 3.2.
Later motion was within 5% of holding. Each transition includes five
matched intervals. The whole-pass scores conceal both short losses.

Across five selected decisions on three recordings, holding incurred
120 post-decision limits. A hindsight selector that minimizes limits
subject to a transition image-loss ceiling at both zooms incurred
120 limits at a 25% ceiling, 119 at 30%, and 96 at 35%. Without a
ceiling it incurred 42. These counts weight long windows and repeated
limits heavily. They describe this small set of replays, and the
ceilings are experimental values. A policy can only approach this
baseline after its observations and decisions are evaluated on held-out
recordings.

In the Third Eye widening replay, shortening the delayed pause from
12 to nine ticks still left one limit and retained about 2.4 times
as much transition image motion at both zooms. It still lost 86–87%
relative to holding over the common 15-tick evaluation window. Six
ticks left 63 limits and lost 44–51% of transition motion. Three
ticks increased limits to 86. Recovery duration has a nonlinear effect
in this replay, so success at one duration does not support treating
shorter pauses as proportionately milder versions of that action.

`PATCHBAY_RECOVERY_EXCURSION_FRACTION` sets the retained excursion
for the partial reduction candidate. In a 12-tick sweep of the same
Third Eye replay, retaining 62.5% reduced limits from 76 to 59 and
lost 15% and 24% of transition image motion at zooms 1.6 and 3.2.
Retaining 87.5% left 69 limits with a loss of 7–8%, while retaining
12.5% left nine limits with a loss of 54–57%. The image measurements
use the same five intervals for every candidate. This finer set of
actions supplies useful tradeoffs in this replay at ceilings where
the original hold, half, and pause choices supplied none.

`PATCHBAY_RECOVERY_REDUCTION_DELAY` sets the partial reduction's delay
in ticks. In Stinkfist, delaying half excursion by three ticks cleared
both limits, matching the delayed pause while retaining 74–80% of
transition motion relative to holding. Delaying a reduction to 75%
left one limit and retained 84–91% of transition motion. Immediate
reductions across the tested fractions left both limits in place.
In the first Right in Two passage, an immediate reduction to 87.5%
cleared the single limit while retaining 91–93% of transition motion.
In its second passage, all seven tested immediate reductions left
the single limit in place.

Set `PATCHBAY_RECOVERY_TRAINING_MENU=1` to generate the same five
actions for every decision: hold, retain 87.5%, retain 62.5%, halve
after three ticks, and pause immediately. Each outcome records its
delay and retained fraction explicitly. On six selected decisions
across four recordings, holding left 121 limits. A hindsight choice
with at most 30% transition image loss at both zooms left 101.
It chose an intervention in three passages and held in the other
three, including the sampled Eulogy passage. This is a replay
baseline for the fixed menu, with no learned policy in the loop.

A leave-one-recording-out ridge baseline predicted the change in
limit count and the worst transition loss across the two zooms for
each action. It chose the largest predicted improvement within the
30% predicted loss ceiling, with hold as fallback. Position, velocity,
and recorded excursion alone resulted in 161 limits. Adding the
captured audio features gave 133. Both exceeded the 121 limits from
always holding, although neither exceeded the measured image-loss
ceiling. Fitting a bounded benefit/harm target instead yielded 62
limits with two image-loss violations for motion alone and 127 limits
with one violation with audio included. With six sampled decisions,
none of these results supports enabling a learned policy. The two
training targets also show why the validation must report Physics
limits and actual image-loss violations together.

Recovery labels now include per-action headroom from the current
CycleBank forecast and the replayed decision state. The 30-tick preview
uses runtime-core Physics with the decision's current excursion held
as the baseline. It predicted zero limited ticks for every candidate
in the sampled Third Eye, Stinkfist, and Right in Two passages, even
though their later outcomes differed. In Eulogy it predicted one
limit for hold and the partial reductions, and four for an immediate
pause. This preview can expose near-term risk. It did not distinguish
the beneficial actions in these three delayed-recovery examples.

Repeating the same decision-time forecast for 120 ticks also failed to
distinguish the Right in Two and Stinkfist actions. All preview counts
were zero, while the hold replay first hit limits at offsets eight and
14 respectively. In Third Eye, the repeated forecast predicted 18–19
limits by tick 120 for all actions. Every captured-audio replay stayed
clear until offset 182. The repeated forecast is a stress probe. These
results show that its counts should stay separate from predictions of
when an actual limit will occur.

A rolling preview on the corresponding captured live states matched
the observed limit flag on the current tick throughout the sampled
windows. For advance warnings, we excluded ticks already limited and
asked whether the next seven ticks would contain a limit. It detected
0 of 7 positive windows in Right in Two, 0 of 7 in Stinkfist, and
12 of 31 in Third Eye, with no false alarms in these windows. The
windows overlap. At the first missed limit in Right in Two and
Stinkfist, both signed rate components of the earlier CycleBank
forecast had reversed relative to the rate captured on that tick.
Refreshing the same forecast is therefore insufficient as a reliable
advance trigger in these examples, even though the current-tick check
matches the live limit flag.

With `PATCHBAY_RECOVERY_REACTIVE=1`, the replay also tests the current
tick's rotating command through Physics before committing. If holding
would hit a limit, it tries successively retaining 87.5%, 62.5%, 50%,
and 0% excursion and takes the first that clears the limit. This
used only the current command and replayed state. It cleared no
limits in Right in Two or Stinkfist. In Eulogy, one adjustment cleared
the sole limit and changed whole-window onset-weighted image motion
by less than 2% at either zoom. In Third Eye, 79 adjustments reduced
limits from 76 to one. Whole-window image motion fell by less than 1%,
but it fell 59–68% over the five intervals around the first adjustment.
This is an offline reactive baseline. Use local image scores to judge
the cost of repeated interventions.

`PATCHBAY_RECOVERY_REACTIVE_FLOOR` sets the minimum excursion retained
on an adjusted tick. In the same Third Eye run, a floor of 25% needed
20 adjustments and left 62 limits, compared with 76 for hold and one
for unrestricted reactive recovery. It retained 65–69% of the local
onset-weighted image motion near the first adjustment, versus 32–41%
for unrestricted recovery. A 50% floor left 71 limits, and floors of
75% or higher left more limits than holding. The floor trades away
much of the recovery benefit in this passage, and a smaller adjustment
can still put the system on a trajectory with more later limits.

`PATCHBAY_RECOVERY_REACTIVE_THROTTLE` lets the replay reduce excursion
before predicted throttle reaches one. In Third Eye, a threshold of
0.8 with no excursion floor left one limit and used 72 adjustments,
compared with 79 when waiting for saturation. Motion around its first
adjustment was within 3% of holding at both zooms, and motion around
the later adjustment window from the saturation-only replay rose
40–43% relative to holding. Neither this threshold nor 0.9 or 0.95
reduced limits in the sampled Stinkfist and Right in Two passages.
This is evidence for an earlier trigger in one window. Higher image
motion alone does not establish a perceptual improvement.

Five additional windows used the same 0.8 trigger with no excursion
floor. Limits fell from 40 to one in the second fixed-anchor Third
Eye window, from 15 to 14 in the first Eulogy window, and from one
to zero in the second Eulogy window. The second Right in Two window
kept its sole limit despite nine adjustments. The Third Eye arrival
window stayed clear with no adjustments. In the first Eulogy window,
46 adjustments bought one fewer limit at the cost of 3–4% of
whole-window onset-weighted image motion, or 2–9% near the first
adjustment at the two zooms. A single threshold fits the tested
fixed-anchor Third Eye windows better than the broader set.

Across the five added windows, image motion near the first adjustment
stayed within 4% of holding at both zooms in the second fixed-anchor
Third Eye and second Eulogy passages. The second Right in Two passage
saw 3–5% more motion there without any reduction in limited ticks.
These comparisons use the five matched intervals nearest the first
trajectory change and describe image motion only.

After restarting excursion probes on waypoint arrival, continuous
Stinkfist and Right in Two runs at a 0.5 ceiling hit three and two
limits respectively after arrival. In matched rotating intervals,
compared with no-navigation runs at a 0.125 ceiling, attack-aligned
image change rose by 49% and 40% at zoom 1.6 and by 38% and 32%
at zoom 3.2. Navigation and excursion both differ in this comparison.
