# Waveform changes, clock continuity, and validated acquisition

Continuation of [the CycleBank diagnosis](343-cycle-clock-diagnosis.md) for
[#343](https://github.com/rhythmatician/FractalSync/issues/343), following merged
[PR #345](https://github.com/rhythmatician/FractalSync/pull/345).

## Findings and disposition

Two different failure mechanisms now have useful, independently tested remedies.
A clock model that permits higher harmonics to change while retaining a shared
fundamental substantially reduces the original waveform-change disturbance.
A bounded acquisition search with a subsequent predictive check escapes the
wrong rectangular-pulse seed that defeated the earlier local search.

Neither change is a uniformly superior replacement. Flexible shape fitting
increases error on some stationary pulse trains; it can still interpret a
fundamental phase change as clock motion. The original global waveform model
is the better continuation model for the recovered rectangular fixture.
Cross-harmonic consensus was also tested and rejected as a general fix: it
helps some fundamental changes but follows changing higher harmonics in another
control. These are research implementations and results, with no production
CycleBank, binding, configuration-default, or version change.

![Recorded clock robustness comparisons](cycle-clock/clock-robustness.png)

## Reproduction and evidence

The new artifacts supplement every previous record:

| Record | Contents |
| --- | --- |
| [Robustness matrix](../../formal/checks/cycle-clock-robustness-results.json) | 22 fixtures, seven methods, pairwise forecasts at the same origins, event windows, acquisition attempts, and 154 decimated traces |
| [Acquisition controls](../../formal/checks/cycle-clock-acquisition-results.json) | 18 fixtures including pulse widths, rates, offsets, noise, missing validation samples, and competing harmonic explanations |
| [Block-count ablation](../../formal/checks/cycle-clock-shape-ablation-results.json) | 35 records comparing the global model with one, three, four, and six shape blocks |
| [Rejected consensus ablation](../../formal/checks/cycle-clock-consensus-results.json) | 18 records comparing global, stable-fundamental, and cross-harmonic consensus models |

Each envelope records its base commit, tested source SHA-256 hashes,
compiler, host, exact command, log digest, and compressed trace digest.
The base commit is the starting point; the source hashes identify the tested
extension. `trace_record` is a zero-based line index in the adjacent gzip JSONL
file. Empty trace companions for scalar-only experiments are intentional.
The prior numerical files retain their original provenance and were not rewritten.

```bash
cargo test -p runtime_core --release --test test_cycle_clock_robustness -- --nocapture
cargo test -p runtime_core --release --test test_clock_acquisition -- --nocapture
cargo test -p runtime_core --release --test test_shape_clock -- --include-ignored --nocapture
python formal/checks/plot_clock_robustness_results.py
```

The first two records are collected from the full native test run. The shape
records come from the explicit command that includes the two exploratory tests.
`collect_cycle_clock_results.py` supports `robustness`, `acquisition`,
`shape_ablation`, and `shape_consensus` in addition to its previous modes.
It performs collection and provenance checks; all estimation and evaluation
remain in Rust.

## 1. Give waveform variation its own coefficients

The previous profile used one fixed waveform for the whole historical window.
When a harmonic changed phase, adjusting clock rate could partially reduce the
resulting residual. The new model gives the changing harmonics their own local
coefficients, retaining a common timing component across the window:

$$
\begin{aligned}
\psi(t)&=2\pi\left[f_m(t-t_m)+\tfrac12 a(t-t_m)^2\right],\\
x_j(t)&=A_{j1}\cos(r_j\psi(t))+B_{j1}\sin(r_j\psi(t))
 +\mu_{j,b(t)}\\
&\quad+\sum_{k=2}^{4}\left[A_{jk,b(t)}\cos(kr_j\psi(t))
                       +B_{jk,b(t)}\sin(kr_j\psi(t))\right],
\qquad(r_1,r_2)=(3,4).
\end{aligned}
$$

The four blocks are equal elapsed-time subintervals of the historical window
of length $2/f_{\rm seed}$. Their boundaries do not depend on the candidate
frequency, phase, fixture transition, or target. There is no change-point
oracle. The fundamental quadratures are constant across the window; DC and
harmonics 2 through 4 have separate coefficients in each block. This gives
30 linear coefficients per channel versus nine in the global model, while
the nonlinear search still has only rate and rate slope.

Block elimination solves the exact unregularized least-squares problem using
small systems. A one-block ablation agrees with the original global estimator,
including a contract test under genuine chirp. This checks the nontrivial
linear-algebra implementation independently of its claimed robustness benefit.

The estimator requires a fundamental that contributes at least 8% of each
channel's centered weighted variation after projecting out the local nuisance
columns. If $Z$ contains the two global fundamental columns and $U$ the block
columns, the numerator is

$$
\beta^T Z^T W(I-P_U)Z\beta.
$$

This is incremental explained energy in the actual fit, not the amplitude of
a sinusoid whose contribution might be canceled by nuisance columns. The
recorded fixed-slope rate curvature is a diagnostic only. It is neither a
joint rate/slope information certificate nor a statistical confidence bound.

Rate bounds 0.45 to 0.85 Hz, slope bound 0.06 Hz/s, fixed-hop validation,
per-channel residual limit 0.15, window occupancy, refit cadence, and the
0.7-second support hold remain as in the earlier clock. Phase is continuously
integrated from the reported endpoint rates. Fitted coefficient phases never
reset the trajectory or remove accumulated evaluation error.

This is an explicit stable-fundamental convention. Related wave-shape work
also separates a fundamental phase from changing relative harmonic phases;
see [Ruiz et al., *Fully Adaptive Time-Varying Wave-Shape Model*](https://sinc.unl.edu.ar/sinc-publications/2024/RSVC24/sinc_RSVC24.pdf).
Our causal block profile is a specific research implementation, not a claim
to have invented that distinction or reproduced that paper's method.

## 2. Test acquisition before entrusting it with the clock

The earlier continuation search could move only locally around its seed.
The strongest eligible CycleBank nomination for the original rectangle was
approximately 0.475719 Hz although its generating common rate was 0.64 Hz.
Both continuation models remain unsupported when given that seed.

The new acquisition stage receives timestamps and the two anchor channels,
with the same supplied 3:4 roles and frequency/slope bounds. It does not receive
CycleBank's winning frequency, a target, a generating phase, or a transition time.
It fits a fixed four-second historical window, searches frequency at 0.01-Hz
spacing across the declared interval and slope at 0.01-Hz/s spacing, then refines
the sampled local minima. Four harmonics and a DC coefficient remain available
in each channel.

A candidate must meet the numerical rank, variance, endpoint, sampling, and
per-channel training residual requirements. Acquisition's residual limit is
0.20. A competing explanation satisfying the per-channel training residual
bounds, at least 0.04 Hz away,
with total normalized residual within 0.04 of the best, causes abstention.
These settings are declared heuristics. The finite search is not a proof that
every alternative has been found or that the accepted clock is unique.

The chosen coefficients are then frozen. The model must predict a subsequent
0.75-second block as those samples arrive, with at least 90% occupancy and
per-channel MSE below 0.30 times the training variance. Validation observations
cannot improve that candidate's training fit. The first possible accepted seed
at the canonical cadence is at 4.778667 seconds. Acquisition latches its first
accepted seed; ongoing support and reacquisition remain separate responsibilities.

The rectangle now receives **0.6403515625 Hz at 4.778667 s**. Training residual
fractions are 0.119472 and 0.122632; held-out residual fractions are 0.171123 and
0.128378. In the focused 20-second acquisition experiment, passing only this
frequency to the unchanged global continuation gives 375/375 supported ticks
after 12 seconds and frequency RMSE 0.004594 Hz. The acquired slope is recorded
but deliberately not injected in that focused experiment.

The 52-second robustness matrix initializes both continuation models with the
same acquired frequency **and slope**. Its global continuation produces all
1,863 target forecasts on the recovered rectangle, with amplitude RMSE 0.011360.
Its shape continuation also produces all forecasts but has larger error,
0.018255. The recovery of coverage is an acquisition result; applying the more
flexible shape model does not improve this stationary pulse train.

## 3. Matched continuation results

The 52-second matrix retains the canonical 1024/48000-second hop, 12-second
evaluation start, and 12-hop forecast horizon of 0.256 seconds. Every record
has 1,863 possible forecast origins. Clock-frequency and unwrapped-phase
diagnostics include unsupported initialized ticks; support and initialization
time are reported separately. A single phase gauge is fixed at the first
available evaluation tick and never reset. Late bank acquisition can therefore
have fewer than 1,875 diagnostic samples, explicitly counted in each metric.

The independent synthetic accent enters only its separate phase-regression
forecast fit. It never enters acquisition or clock estimation. A prediction
is committed before its future scored observation arrives. Every pairwise
forecast comparison uses exactly the intersection of that pair's available
origins, with equal horizon. Event metrics distinguish pre-event, the next
four seconds, the following four seconds, and the remainder. There is no
generating-clock or synthetic-accent score for silence, wrong-role, or exact
alias controls.

The following rows isolate shape handling by using the same original bank seed
for both models. All listed rows have 1,863 forecasts from each model.

| Fixture | Global rate RMSE, Hz | Shape rate RMSE, Hz | Global target RMSE | Shape target RMSE |
| --- | ---: | ---: | ---: | ---: |
| Steady cosines | 0.0000101 | 0.0000101 | 0.000164 | 0.000164 |
| Genuine slow drift | 0.002483 | 0.002505 | 0.027736 | 0.027968 |
| Genuine tempo step | 0.011064 | 0.011076 | 0.038243 | 0.038240 |
| Original higher-harmonic shape change | 0.002094 | 0.000286 | 0.008773 | 0.001735 |
| Continuous shape morph | 0.003908 | 0.001534 | 0.033419 | 0.013158 |
| Shape change plus sample noise | 0.002820 | 0.001729 | 0.012470 | 0.005275 |
| Stationary smooth pulses | 0.000214 | 0.000442 | 0.000766 | 0.001292 |

On the original shape event, the maximum false frequency excursion decreases
from 0.016899 to 0.002866 Hz. Unwrapped phase RMSE decreases from 0.035805 to
0.010102 rad; final phase offset changes from +0.043598 to -0.012213 rad.
These are substantial reductions, not elimination of waveform-induced motion.
The simpler smoothed-bank-rate baseline still has slightly better target RMSE,
0.001416, on this one fixture. It remains substantially worse under real drift.

Simultaneous changes are not uniformly improved. With the same validated seed,
the shape-plus-drift case improves rate RMSE from 0.003080 to 0.002467 Hz,
but worsens phase RMSE from 0.062686 to 0.083006 rad and target RMSE from
0.025208 to 0.026303. Rate-error cancellation and accumulated phase matter;
smaller instantaneous frequency RMSE alone is not sufficient evidence of a
better musical clock. The shape-plus-step control also slightly worsens target
RMSE, from 0.039846 to 0.041376. Both models retain complete forecast coverage
on these validated-seed comparisons.

At the higher-rate shape-plus-drift control, the validated-seed shape method
improves rate RMSE from 0.003072 to 0.001735 Hz and target RMSE from 0.014283
to 0.010808. At the lower-rate control, rate improves while target error is
nearly unchanged. Settings are shared across the matrix; no per-fixture model
selection is performed.

## 4. Failure boundaries and rejected alternatives

**Fundamental changes.** The stable-fundamental model can still follow a
fundamental phase change. With a validated seed, frequency RMSE rises from
0.007121 for the global model to 0.012175 Hz for the shape model. Support also
differs, so their aggregate target errors should not be compared as if the
forecast origins matched; the record includes the proper paired comparison.
A change in amplitude/DC likewise does not have a uniform winner across
initialization schedules. More flexible nuisance fitting is not universally
safer.

**Weak or absent fundamentals.** The shape model intentionally abstains when
its incremental fundamental evidence is below the declared threshold. The
global waveform model with validated acquisition succeeds on the constructed
weak/absent-fundamental examples, whose retained second and third harmonics
still constrain frequency in its finite model. Shape-model refusal is the cost
of its chosen reference convention, not proof that those observations contain
no timing information.

**Pulse approximation.** The off-grid 0.673-Hz, duty-0.21 pulse acquires a
0.675802-Hz seed and supports the unchanged continuation throughout its
375 evaluated ticks. The 0.53-Hz, duty-0.13 case acquires only at 11.797 s and
then has zero continuation support: its approximately 0.18 truncation residual
passes acquisition's 0.20 gate but exceeds continuation's 0.15 gate. Duty-0.04
pulses never acquire. Increasing acquisition coverage does not remove finite
waveform-model error.

**Validation is evidence, not immunity.** A shape change during the predictive
holdout rejects the first candidate, but the next attempt accepts a seed near
0.650389 Hz, about 10.4 mHz above the construction. Continuation later corrects
it. The initial drift seed also has about 8 mHz error from local-model
extrapolation. Missing validation samples delay acquisition. Pure noise,
constant anchors, one silent channel, split evidence, and the tested wrong
channel assignments all abstain in the focused acquisition experiment.

**Harmonic ambiguity.** Observed channels at 4.5 and 6 Hz admit common rate
0.5 Hz using third harmonics, and 0.75 Hz using second harmonics, under the
supplied 3:4 roles. Both are inside the prior and four-harmonic model. The
acquisition stage sees both minima and abstains on every measured attempt;
its contract test checks this behavior. A strong spectral pair is insufficient
to choose a unique clock in this case.

**More blocks and harmonic voting.** The block-count sweep preserves all
results. Six blocks reduce the isolated shape disturbance further than four,
but do not dominate simultaneous shape/tempo changes or fundamental changes.
Four blocks remain the fixed policy in the full matrix. A separate consensus
experiment preserves different carrier harmonics in different profile fits
and chooses a medoid of their supported rate/slope trajectories. It helps
the fundamental-only shift but fails when multiple higher harmonics move in
the same direction. This experiment is retained as a rejected alternative,
not deployed as the main method.

## 5. What can and cannot be identified

An unrestricted waveform change can exactly imitate a clock change. For any
smooth common phase deviation $\delta(t)$,

$$
x_j(t)=F_j(r_j[\theta(t)+\delta(t)])
      =G_j(t,r_j\theta(t)),\qquad
G_j(t,u)=F_j(u+r_j\delta(t)).
$$

The same samples describe either a changed clock with fixed waveforms or an
unchanged clock with coherently translated waveforms. Small derivatives of
$\delta$ can keep both descriptions inside slow-rate assumptions. This
ordinary mathematical identity is not a new Lean theorem. It explains why
neither a longer observation history nor more unrestricted channels can
guarantee the desired distinction.

The present implementation makes a useful restricted choice: stable
fundamental quadratures define the timing reference, while higher harmonic
variation is allowed locally. The fundamental-change controls test the cost
of that choice. Related change-point literature also states shape/rate
regularity assumptions explicitly, for example
[Colominas and Wu, *An iterative warping and clustering algorithm to estimate multiple wave-shape functions*](https://arxiv.org/abs/2208.06500).
No general meter, uniquely physical clock, perceptual beat, or real-recording
robustness claim follows from these synthetic results.

## Validation and next decision

After applying the extension to main with merged PRs #345 and #346,
the native `cargo test -p runtime_core --release` run passed **337 tests with
zero failures** across 34 suites. Its three ignored tests comprise one existing
unrelated test and the two exploratory shape sweeps. The explicit
`--include-ignored` shape command passed all six tests, including both sweeps.
Hosted verification is tracked separately on the accompanying PR. No new Lean theorem or
Lean source change is included in this increment.

The first hosted Rust build exposed an intentional-unused-helper warning:
the main matrix imports the shared shape module, while its rejected consensus
helper is exercised in the separate shape test binary. A local annotation on
that test-module import documents the intended sharing without changing any
estimation code. The complete native suite was then rerun with CI's
`RUSTFLAGS='-D warnings'`; its numerical results and traces were unchanged.

The meaningful new contracts cover fixed-hop/nonfinite input rejection, causal prefixes,
support expiry, one-block/global agreement to $10^{-10}$ under the chirp fixture, weak-carrier
refusal, divergent held-out observations after an identical training prefix,
and explicit harmonic-alias abstention. The numerical sweeps retain both gains
and regressions; their assertions do not require each candidate method to win.

Validated acquisition is a concrete improvement to the conditional pipeline.
Stable-fundamental shape fitting is a useful candidate for changing upper
harmonics, with measured costs elsewhere. Production integration still needs
an evidence-based policy for choosing or retaining a waveform model, explicit
handling of changed timing references and reacquisition, validation on
recorded music, and processing-deadline benchmarks. Aggregate host runtimes
are recorded, but no real-time computational budget has been established.
The rejected consensus experiment rules out one tempting
shortcut: a majority of harmonic estimates need not represent a stable clock.
