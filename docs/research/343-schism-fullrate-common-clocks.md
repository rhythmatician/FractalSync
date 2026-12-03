# Full-rate CycleBank common-clock continuation on Schism (#343)

## Scope and provenance

This follow-up replaces the sparse-observation limitation of the preceding archived replay with actual native observations at every 1024-sample, 48 kHz analysis hop (46.875 Hz). The input is the same user-supplied 44.1 kHz stereo MP3 as #352. It was decoded to mono float32 PCM with the same FFmpeg downmix; both source and decoded PCM SHA-256 match the original replay. The installed Python binding is the compiled CycleBank v3 wheel from #352's successful [CI run](https://github.com/rhythmatician/FractalSync/actions/runs/47029202128), artifact 15681799645. No alternative Python implementation of CycleBank, feature extraction, or timebase is used. The full-rate capture records 18,988 ticks, 151,362 modes, and 165,508 relations, matching the original native observation counts. Onset and flux are numerically identical in this capture; onset and energy are used for the history predictor.

The numerical replay, forecasts, and tests operate offline in Python. No production Rust/WASM contract is changed, and neither the original recording nor decoded PCM is included in the repository. The compact measured matrix and provenance are in `formal/checks/fullrate-clock-replay-results.json`; the full local telemetry and forecast records are reproducible via the commands below. Their hashes are recorded in the compact results.

## Hypothesis model

For constituent orders p and q with gcd(p,q)=1, a hypothesis is keyed by both original native mode identities and their integer orders. A Bezout combination initializes the phase gauge; constituent phase offsets are fixed at initialization. In the native relation convention, m*f_i=n*f_j, so the constituent orders are p=n and q=m. Multiple competing current nominations for the same constituent pair are ambiguous, not affirmative evidence.

The two-dimensional conditional state is phase in turns and rate in Hz. Between ticks of duration d, phase advances by rate*d, and the covariance propagates with the transition matrix [[1,d],[0,1]] and a rate-random-walk process covariance with entries proportional to d^3/3, d^2/2 and d. The diffusion coefficient is max(0.04,0.12*rate)^2. For directly observed constituents, a common phase innovation is estimated from the order-weighted wrapped constituent residuals. Both individual residuals and generalized phase disagreement are checked so that the wrapped generalized phase alone cannot authorize continuation. Scalar Kalman updates use separate phase and frequency measurement variances, inflated fourfold for accepted soft observations. This covariance is conditional on the assumed fixed relationship and noise model; it is not a calibrated probability that the relationship exists.

Acquisition requires 0.35 s of accepted pair observations, including 0.18 s of strict native support and at least 0.20 accepted turns. The tracker is capped at 64 active hypotheses, emits at most one acquired hypothesis per constituent pair, and resets on stream-epoch changes. An expired key receives a new lifetime ID if it reacquires. These are exploratory, explicitly chosen constants, not fitted parameters or production guarantees.

Four policies share the acquisition rules:

- **strict:** retire on loss of an accepted native nomination;
- **coast:** predict without new measurements during a bounded gap, with a 0.35 s expiry;
- **persistent:** additionally update from both original directly observed modes when a soft ratio/phase/innovation test passes, even without a strict native nomination;
- **anchor:** additionally allow one surviving constituent to refine phase and rate for up to 0.75 s since paired evidence, subject to a local branch-uncertainty bound. One-mode observations do not contribute to pair acquisition.

Hard contradictions suppress output and cause retirement after three consecutive contradictory observations. Missing observations cannot themselves reduce covariance. The coast branch bound is 0.25 turns of constituent uncertainty, and projected common phase uncertainty above 0.12 turns blocks forecasting. In the forecast ablation, uncertain harmonic features can also be attenuated by the Gaussian moment factor exp(-0.5*(2*pi*k*sigma)^2). This is conditional on the Gaussian approximation. Correlated native phase and rate errors, phase-wrap ambiguity, and model misspecification are not resolved by the filter's covariance.

## Results

### Availability

| Policy | Ticks with an acquired hypothesis (18,988 total) | Longest uninterrupted emitted lifetime | 360–390 s window (1,407 ticks) |
|---|---:|---:|---:|
| strict | 276 (1.45%) | 2.368 s | 0 |
| coast | 2,681 (14.12%) | 7.701 s | 0 |
| persistent | 8,021 (42.24%) | 4.928 s | 23 |
| anchor | 8,154 (42.94%) | 4.928 s | 23 |

Native stability and acquired-clock availability have different denominators and definitions: 95.0% of native ticks have an eligible stable relation, but native stable relation lifetimes are often very short (median 42.7 ms; maximum 2.816 s). Persistence raises acquired-clock availability about 29 times relative to strict acquisition, but nearly half of persistent emitted clock observations are coasts. More available estimates are not necessarily more accurate clocks. Anchoring adds 133 available ticks relative to persistent and does not fix the outro.

### Causal forecasting

Each forecast is issued at its origin from data available at that instant. Training and validation scores mature only when their targets arrive. The first 15 s is burn-in. All methods score the same origins and use the history forecast when no clock model passes validation. The history selector chooses among trailing 1.5 s mean, persistence and a decayed ridge fit on onset lags and energy lags; the fit has a six-second half-life. Harmonic predictors use one or three harmonics, or predict the residual of the history forecast. A fit needs 0.60 s of training observations, effective observation time of at least 0.40 s, and sufficient phase-bin coverage. A separate matured validation score needs 0.60 s of scored predictions, effective time of at least 0.40 s, and paired squared-error ratio below 0.95 relative to the history baseline. Each adaptive selector chooses the lowest eligible historical ratio, not the best future result. Comparison is between selectors with matched model families; the combined selector is not simply a comparison against a single fixed harmonic model.

| Selector | 5 hops / 106.7 ms (18,280 origins) | 24 hops / 512 ms (18,261 origins) |
|---|---:|---:|
| Basic (mean/persistence) | 0.229205 | 0.237694 |
| Onset/energy history | 0.202052 | 0.211376 |
| Individual clocks, adaptive | **0.191099** | 0.214866 |
| Pair hypotheses, adaptive | 0.202270 | 0.211501 |
| Combined | 0.191440 | 0.215011 |
| Individual clocks, phase scrambled | 0.203687 | 0.214274 |
| Pair hypotheses, phase scrambled | 0.202198 | 0.211456 |
| Combined, uncertainty-attenuated | 0.191452 | 0.214993 |

RMSE is in onset-evidence units, not beat-position error. The five-hop individual-clock selector improves 5.42% relative to history; randomized phases eliminate the improvement. Pair hypotheses are selected at only 669 of 18,280 origins (3.66%) and slightly worsen aggregate RMSE; the combined selector is slightly worse than the matched individual selector. At 24 hops the history model is better than the tested adaptive selectors. Gaussian uncertainty attenuation does not materially change this result. Scrambling is one deterministic negative-control realization; the matrix is not a formal significance test.

In the 360–390 s window, at five hops, history scores 0.133973 and individual clocks 0.134182. No pair predictor passes the selection protocol there. At 24 hops history scores 0.133532 and individual clocks 0.132154; again no pair predictor is selected. The final 390 s-to-end interval is tabulated separately. This is stronger evidence of a real limitation than the prior sparse replay, but not evidence that listeners perceive no shared meter: the target is a canonical scalar onset feature, not annotated rhythmic events or perceptual ground truth.

### Controls and uncertainty

Twelve deterministic synthetic telemetry fixtures isolate exact-ratio steady observations, lost nominations, missing constituents, smooth drift, tempo step, phase warp, near-ratio mismatch, hard contradiction, replaced mode ID, ambiguous nominations, and stream epoch. Three further synthetic scalar-evidence fixtures are processed by the real compiled native CycleBank (steady 3:4, smoothly drifting 3:4, and a waveform shape change). Known phase and rate are used only for scoring; the phase gauge is fixed once per lifetime at birth. For native control accuracy, the relevant subset is order 3:4 or 4:3 with estimated common rate within 10% of known truth, reported separately from any-hypothesis coverage. This is conditional accuracy, not a blind classification accuracy measure.

- Nomination gaps: strict emits on 376/750 ticks, persistent 734/750, and the longest persistent lifetime is 15.66 s rather than 0.619 s.
- One missing constituent: persistent 677/750, anchor 734/750. Both missing past expiry is rejected. Contradiction and ambiguous-nomination assertions pass, as do epoch identity and exact tracker/forecast causal-prefix invariance (375 tracker ticks, 370 matched forecast records).
- Clean drift: persistent phase RMSE at 512 ms is 0.01042 turns. A true abrupt 25% step raises persistent error to 0.02412 turns versus strict 0.01135; preserving a clock can delay reacquisition.
- Phase-warp fixture: all policies reject the relationship, despite the constructed underlying 3:4 clock.
- Near-ratio mismatch (one constituent 1% faster than the prescribed exact 3:4 relation): strict emits on 615/750 ticks; persistent on 632/750, with maximum emitted lifetime 2.091 s. Repeated local reacquisition is not equivalent to establishing an exact shared clock.
- Native steady 3:4: strict supports 966/1,125 relevant ticks and persistent 1,041/1,125. At 512 ms, the conditional persistent phase RMSE is 0.003959 turns and all scored errors are within its nominal two-sigma scale.
- Native drift: strict supports 113/1,125 relevant ticks and persistent 190/1,125. Persistent 512 ms conditional phase RMSE is 0.052225 turns; only 126/171 (73.68%) of scored phase errors are within the nominal two-sigma scale. Anchor gives 69.0% on its 187 scored observations. This is materially overconfident relative to a nominal Gaussian interpretation. Phase uncertainty cannot be advertised as a calibrated confidence interval.

All deterministic assertions passed locally, including the exact prefix test. The committed scripts reproduce the comparison; all 60 policy/fixture combinations and six full-recording forecast runs were executed. There is no independent human meter annotation, real-time latency benchmark, Rust implementation of the experimental continuation, or calibrated relationship-model posterior in this increment. The relevant subset and the nominal uncertainty scale must not be treated as guarantees. GitHub CI status is separate from these local experimental checks.

## Reproduction

Use a local copy of the original user-supplied MP3 and the verified compiled v3 wheel (the wheel is not re-committed). Python 3.13.5, NumPy 2.3.5 and FFmpeg 7.1.5 were used.

```bash
python -m pip install /path/to/runtime_core.whl numpy
python formal/checks/capture_fullrate_cycle_clock.py /path/to/Schism.mp3 schism-fullrate.jsonl.gz --wheel /path/to/runtime_core.whl
python formal/checks/test_persistent_common_clock.py clock-controls.json --native
for h in 5 24; do
  for variant in raw scrambled attenuated; do
    python formal/checks/check_fullrate_clock_forecasts.py schism-fullrate.jsonl.gz "replay-${h}-${variant}.json" --horizon "$h" --variant "$variant"
  done
done
```

For raw runs, add `--records replay-5-raw-records.json.gz` or `--records replay-24-raw-records.json.gz` to preserve each matched origin, prediction and selection. The published compact summary rounds floating-point values to eight decimal places; full JSON contains the detailed per-section conditional metrics and support labels. Gzip metadata and numerical/library versions can affect hashes across machines, so compare decoded content and numerical tolerance as appropriate.

## Next research decision

Do not promote a persistence policy into production on these results. The bottleneck is now hypothesis validity, not simply continuity. Separate uncertainty in phase/rate conditional on a relationship from uncertainty that the relationship itself exists. A competing-model filter should compare a shared-clock state with independent constituent clocks and alternate orders, accumulate phase-innovation evidence over multiple turns rather than repeatedly reset on near-ratio agreement, and explicitly penalize unsupported identity/ratio changes. Test it first on near-ratio and waveform-shape counterexamples and then on annotated rhythmic structure. The 360–390 s window is a useful hard case, but avoid tuning to this one recording or treating scalar onset prediction as the sole musical objective.
