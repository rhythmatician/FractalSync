# Competing shared and independent clock hypotheses (#343)

## Decision

Keep the persistent clock estimator experimental. A competing-model gate rejects the sustained near-ratio counterexample, but is too conservative or poorly calibrated on the native drifting-clock observations. The more promising follow-up is to compare shared and independent phase trajectories against evidence channels themselves, rather than treat the estimated mode phases as sufficient observations of their relationship. The supplied-role waveform experiments establish a useful controlled result, not general meter discovery or readiness for production.

This is an extension of the full-rate replay in #357 and uses the exact archived CycleBank v3 trace produced from the user-supplied Schism recording. No PCM or audio is committed, and no production Rust, Python-binding, or WASM behavior changes.

## Phase-contrast model

Use phase in turns. For positive coprime orders p,q, a true shared clock with fixed constituent phase offsets has unwrapped phases

    phi_a = p*theta + alpha_a,
    phi_b = q*theta + alpha_b.

The normalized contrast d=(q*phi_a-p*phi_b)/sqrt(p^2+q^2) is constant, regardless of the smoothness or variation of theta. The normalization is the unit projection orthogonal to the hypothesized order vector in oscillator-phase space. If constituent normalized rates differ, the derivative of d is (p*q/sqrt(p^2+q^2))*(f_a/p-f_b/q). This tests a coherent integer relation, not causal coupling: two independent, exactly tuned oscillators with fixed relative phase are observationally indistinguishable from a shared clock at this level.

Independently unwrap each native phase using a trapezoidal increment from reported frequencies and a local wrapped innovation threshold (0.22 turns). Reset on long gaps (>0.35 s), incompatible local innovations, or stream epoch change. This is a branch-selection heuristic, not a proof that integer cycle slips cannot occur. Candidate discovery uses actual reduced native ratio nominations (through order 8), including unstable nominations. Evidence remains keyed to pair identities, ratio, and both unwrapping segments, rather than the earlier persistent tracker's short-lived hypothesis ID. Thus a lost nomination or reacquisition does not erase evidence of relative drift. No observations are manufactured during gaps. The tracker is capped at 256 active candidates and abstains if multiple orders for the same pair meet the support test.

Compare three local observation models over the same trailing data:
- H_lock: a constant contrast with unknown intercept.
- H_linear: intercept plus a constant relative rate (linear contrast).
- H_quadratic: intercept, relative rate, and relative rate slope.

Given fixed covariance, whiten all columns (including the common intercept), project out the nuisance intercept, and express alternative slopes in units of their normal prior standard deviations. If X is the resulting scaled, whitened design, y is the whitened contrast residual and sigma is the noise scale, define B=I+X'X/sigma^2 and z=X'y/sigma^2. The log marginal likelihood ratio of the alternative against H_lock is (z'B^-1 z - log det B)/2. The common flat intercept factor cancels. Compare H_lock to an equal-weight mixture of the two drift alternatives. Tests reproduce these integrals directly in the contrast subspace using full Gaussian covariance matrices, verify irregular-time OU whitening against the covariance inverse, and verify invariance to a constant phase-origin shift.

The reference assumes independent errors of 0.035 turns in the normalized contrast, subsamples every eight canonical hops, uses at most eight seconds of history, and requires at least 2.5 s, two nominal common turns, 12 samples, and 80% sampling coverage. Slope and acceleration prior SDs are 0.12 Hz and 0.04 Hz/s. Require log evidence >1.5 in favor of lock over the mixture, limited absolute contrast scatter, and the linear model's conditional central 90% normal interval for differential rate to lie inside a declared 0.5% practical equivalence band. The relative bound uses the geometry factor p*q/sqrt(p^2+q^2) times the mean common rate. This is **evidence for practical equivalence within the model**, not a proof of exact frequency equality. Neither the noise scale, the priors, nor this posterior interval has been calibrated for real native modes. The model comparisons overlap in time, and candidate discovery is data dependent; do not interpret the score as an unconditional probability of rhythmic structure.

The colored-noise sensitivity variant uses exponential correlation exp(-|t_i-t_j|/0.30 s) and marginal scale 0.08 turns. Other variants drop the equivalence condition, shorten the observation window, or loosen the practical tolerance. These are explicit sensitivity controls, not policies selected by optimizing Schism. The linear and locked forward mean-prediction errors are also recorded as a diagnostic; the colored model's diagnostic mean forecast does not condition on the most recent OU residual.

## Validation of the relationship gate

Twenty-six fixtures (22 direct telemetry and four through the actual compiled native bank), each with six gate variants; 156 policy/fixture comparisons. The reference math assertions, detuning/steady-control assertions, and exact prefix-invariance checks (near ratio, nomination gap, epoch, identity replacement) passed. Native accuracy rows additionally report relevant orders 3:4 or 4:3 with estimated common rate within 10% of constructed truth; this is a scoring filter only, not an estimator input.

| Fixture | Native/persistent baseline ticks | Reference gated ticks |
|---|---:|---:|
| Steady (750 ticks) | 734 | 558 |
| Clean shared drift (750) | 734 | 566 |
| Nomination gaps (750) | 734 | 558 |
| Sustained 1% detuning (750) | 632 | 0 |
| Noisy shared steady (1125) | 1106 | 748 |
| Noisy 1% detuning (1125) | 942 | 0 |
| Native steady (1125) | 1041 | 742 |
| Native shared drift (1125), any / relevant | 410 / 190 | 0 / 0 |
| Native 1% detuning (1125), relevant | 905 | 0 |

The reference also rejects 1% detuning of either sign and 2% detuning, but accepts 787/1125 ticks of a 0.25% detuning fixture. This is intentional practical tolerance, not exact-lock identification. At the 0.5% boundary it abstains. There is a temporal tradeoff: the reference admits 117/563 post-transition ticks when lock changes to 1% detuning at 12 s, and first emits the newly coherent ratio at 17.259 s when the reverse transition occurs. A shorter history reduces stale acceptance but sacrifices precision. Long dropouts/identity changes require renewed evidence.

The colored likelihood-only ablation allows 87/750 near-ratio ticks and 352/1125 noisy-detuned ticks; it accepts 55/1125 relevant native-detuned ticks. With the equivalence requirement, the colored variant cannot even establish the tested exact steady clocks within the given window. These are decisive limitations: relaxing the noise assumption does not resolve identifiability or provide a calibrated clock probability.

For the dominant native 4:3 mode pair in the shared drifting fixture, the median fitted relative-phase scatter over eligible windows was approximately 0.412 normalized turns (versus roughly 0.00076 in the native steady fixture). The synthetic underlying rates are exactly related, but the estimated phases do not exhibit that relation consistently. This is a diagnostic, not proof of the cause; ridge association, estimator lag and phase slips can all contribute.

## Full-rate Schism comparison

The input is the existing full-rate CycleBank v3 replay (18,988 ticks) from #357, with trace SHA-256 fd4a1779f34ec07e620325212586d9c73d1dd3b0db68172a435d80fa3ec075c5. No new source audio is needed. Apply each model gate to the **same** earlier persistent phase/rate tracks, without modifying their conditional-state estimator.

| Model gate | Ticks with supported ratio | Intersection with persistent clock |
|---|---:|---:|
| No gate (persistent tracker) | not applicable | 8,021 |
| Reference | 120 | 34 |
| White likelihood only | 2,069 | 663 |
| Colored + equivalence | 0 | 0 |
| Colored likelihood only | 8,048 | 3,050 |
| Shorter history | 39 | 10 |
| 1% equivalence tolerance | 1,390 | 399 |

All gated variants emit zero clocks in the fixed 360–390 s diagnostic window. Among the 13,772 persistent clock observations in the whole track, the reference reports 3,209 warming, 6,090 phase-scatter, 266 missing evidence, 378 inconclusive model, 687 inconclusive equivalence, 3,108 drift preferred, and 34 supported observations. These are observation counts, not distinct tick counts.

Use the preceding prequential onset/energy-history evaluator. For each tested pair policy separately, hold the individual-clock family and adaptive selector fixed, with identical matched origins and fallback. These are different candidate pools from the previous all-policies experiment, so compare to the persistent-only ablation here.

| Pair policy | 106.7 ms pair RMSE | 106.7 ms combined RMSE | 512 ms pair RMSE | 512 ms combined RMSE |
|---|---:|---:|---:|---:|
| Persistent only | 0.202195 | 0.191371 | 0.211573 | 0.215082 |
| Reference | 0.202052 | 0.191099 | 0.211375 | 0.214866 |
| White likelihood only | 0.202052 | 0.191099 | 0.211375 | 0.214866 |
| Colored likelihood only | 0.202004 | 0.191079 | 0.211455 | 0.214965 |

History baseline RMSE 0.202052/0.211375, individual-clock adaptive RMSE 0.191099/0.214866, 18,280/18,261 matched origins. The reference and white likelihood-only gates select no pair forecasts, so their results equal fallback. The colored likelihood-only model selects 105 and 135 pair forecasts respectively; its apparent short-horizon gain over the individual-clock model is only about 0.01% and it regresses at the longer horizon. No statistically or musically established incremental advantage. Low support is not evidence that listeners hear no common rhythm: the observed channels, the estimator, the contrast model and the onset-amplitude target all restrict this experiment.

## Alternative: fit the observed waveform, then validate the relationship

Use two actual synthetic evidence channels with supplied roles 3:4 and a declared common rate range 0.5–1.10 Hz. For each causal three-second window, fit

    x_j(t) = c_j + sum_{k=1}^3 [A_jk cos(2*pi*k*r_j*theta_j(t)) + B_jk sin(2*pi*k*r_j*theta_j(t))].

For the shared model impose a single trajectory for both roles. The independent model fits two separate trajectories. Use a quadratic phase (rate plus rate slope), then test a cubic phase (rate plus slope and curvature). Each waveform coefficient vector is solved by least squares conditional on the nonlinear rate parameters (variable projection); bounded coarse search and local refinement do not guarantee global optimization. No true rate or phase is supplied. Per-channel variance normalization is used in the joint objective.

Estimate conditional rate covariance from the profiled Jacobian after removing the waveform-coefficient nuisance directions, with a residual floor and fourfold variance inflation. This is a local curvature approximation, not a calibrated confidence interval, and nonlinear aliases remain a risk. Compare either the two endpoint rates or the two mean rates integrated across the training window, with a 0.5% practical equivalence requirement on the conditional normal interval for their difference. Require detectable fundamentals and matured predictive evidence (last six disjoint 256 ms forecast blocks, at least three; shared loss must not be materially worse than independent and must improve a mean baseline). Fits are issued every 512 ms, all decisions precede their future scores.

For phase trajectory theta(t)=f*t+a*t^2/2+b*t^3/6, average rate on [t0,0] is f+a*t0/2+b*t0^2/6. Its uncertainty uses the same linear functional of the fitted covariance. This estimates agreement of accumulated phase over the observed window, which is more precise than comparing instantaneous derivatives at one endpoint. It can mask a transient mismatch, so require held-out waveform evidence and retain switch controls.

| Fixture (41 decisions) | Quadratic / endpoint | Quadratic / average | Cubic / average |
|---|---:|---:|---:|
| Steady | 38 | 38 | 38 |
| Shared drift | 8 | 35 | 38 |
| Noisy steady | 0 | 38 | 38 |
| Clean 1% detuning | 0 | 0 | 0 |
| Noisy 1% detuning | 0 | 0 | 0 |
| Changing shape and shared drift | 6 | 29 | 33 |
| Genuine rate step | 32 | 33 | 32 |

The cubic phase reduces shared-drift held-out waveform RMSE from 0.214586 to 0.049424, versus independent cubic 0.050815. It worsens stationary-noise RMSE (0.034876 to 0.036591), and is not universally superior. In the noisy-detuned fixture, the shared quadratic RMSE is 0.085901 versus independent 0.035188. Quadratic variants abstain on weak fundamentals and noise; cubic variants were not run on those two controls. When lock changes to detuning at 12 s, cubic average accepts 2/23 post-transition decisions; transition detection is not instantaneous. After detuning returns to lock it accepts 15/23 post-transition decisions. The exact shared-clock phase is not identifiable for unrestricted waveforms.

All 33 primary waveform configuration/fixture comparisons are preserved. Three further noise seeds on independent 16 s fixtures yield 66/75 accepted genuine noisy steady decisions and 0/75 noisy-detuned decisions under quadratic mean-rate validation. Exact prefix invariance passed on six forecast records. The final implementation's default endpoint rerun reproduced all 12 original fixture records exactly. This strengthens the controlled result but does not demonstrate robustness across real musical evidence, unknown channel roles or arbitrary pulse shapes.

## Reproduction and limitations

Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0. The compact result matrix in `formal/checks/competing-clock-model-summary.json` includes source Git blob hashes, input and result hashes, configuration constants, and all comparison rows. Full-resolution evidence, forecast records, and synthetic outputs were retained as local numerical artifacts. No audio is needed to rerun the phase-contrast experiment with the existing trace. From the repository root:

```sh
# The input trace is generated by capture_fullrate_cycle_clock.py as documented
# in 343-schism-fullrate-common-clocks.md; use the exact same native v3 wheel.
export OPENBLAS_NUM_THREADS=1
python formal/checks/run_model_sweeps.py schism-fullrate.jsonl.gz output --forecast --keep-trace
python formal/checks/test_competing_clock_models.py output/controls.json
python formal/checks/compare_waveform_clock_models.py output/waveform-endpoint-final.json
python formal/checks/compare_waveform_clock_models.py output/waveform-avg.json --average-rate
python formal/checks/compare_waveform_clock_models.py output/waveform-cubic.json --cubic --average-rate \
  --fixture steady --fixture drift --fixture noisy_steady --fixture noisy_detune \
  --fixture shape_drift --fixture detune --fixture step --fixture lock_to_detune --fixture detune_to_lock
python formal/checks/validate_waveform_clock_models.py output/waveform-validation.json
```

Run native controls with the compiled wheel from #352; `--no-native` permits the direct telemetry checks without it. The two approaches are isolated offline research implementations. No processing-deadline benchmark, native/Rust reimplementation, or new Lean result is claimed. The priors, tolerances, rate search bounds, and fit/gate parameters are exploratory research decisions. Real music is not annotated here, the gate scores and conditional covariance are not calibrated model probabilities, and one should not tune on Schism and report that same recording as independent validation.

## Next step

The canonical CycleBank observation function on this v3 wheel emits onset, flux and energy, with onset and flux identical throughout this replay. This is not enough to assume distinct 3:4 channel roles on real music. The native analysis tick also exposes band envelopes. The next increment should retain those or appropriate canonical multiband/transient evidence and compare mixed-channel shared versus independent oscillator models, requiring separately supported constituent families and explicit alternate ratio hypotheses, rather than assigning arbitrary channel roles. Use controlled mixtures, ambiguous harmonics, rate/shape changes and independent musical annotations. Keep simple individual clocks as the benchmark. A few timestamped human-counted passages of Schism, especially the active outro, or a known-timing multi-track rhythmic recording would be useful for evaluating beat/meter meaning independently of scalar onset prediction; neither is required to preserve or reproduce this research increment.
