# CycleBank phase distortion and a conditional waveform clock

Follow-up to [the common-cycle regression experiment](343-causal-phase-structure.md)
for [#343](https://github.com/rhythmatician/FractalSync/issues/343) and
[PR #345](https://github.com/rhythmatician/FractalSync/pull/345).

## Findings

The steady-input interruption now has a measured cause in the fixture:
the selected modes remain present and directly observed, but their generalized
phase repeatedly fails the research nomination's stability gate. Instrumenting
the actual Rust filter also shows that its transfer-phase compensation greatly
amplifies a small recurring instantaneous-frequency error.

A conditional estimator that learns waveform shape while estimating a local
rate and rate slope produces continuous forecasts on the steady and drifting
fixtures. Its failures are also material: waveform changes can favor a simpler
integrated-rate baseline; a bad pulse-train seed prevents acquisition entirely;
and fast within-cycle modulation exposes model-dependent ambiguity. These
results do not justify replacing production CycleBank.

![CycleBank measurement and conditional clock diagnostics](cycle-clock/cycle-clock-diagnostics.png)

## Evidence and provenance

The [measurement record](../../formal/checks/cycle-measurement-probe-results.json)
contains 24 records: six full-bank gate/identity probes and eighteen isolated
scale cases. The [joint-clock record](../../formal/checks/joint-cycle-clock-results.json)
contains nine fixtures with seven methods each. Neither replaces the earlier
negative or follow-up records.

Each envelope identifies base commit
`c1930085419b7826e94cb1f7a7304b292195372c`, the SHA-256 of every relevant tested
source file, compiler/host, command, and source-log digest. The base commit
alone does not identify the later research code; the source hashes do. Large
traces are in the adjacent gzip JSONL files named by each envelope's
`trace_file`, with digest `trace_sha256`. A record's `trace_record` is the
zero-based JSONL line index. Measurement records also retain 24-hop scale
traces; joint-clock traces sample every eighth hop.

The code is the
[measurement probe](../../runtime-core/tests/support/cycle_measurement_probe.rs),
[joint-clock harness](../../runtime-core/tests/test_joint_cycle_clock.rs), and
[profile-clock implementation](../../runtime-core/tests/support/joint_cycle_clock.rs).
The measurement probe is a test-only child of the actual CycleBank module,
allowing direct inspection of its private filter and tracking state without
reimplementing that pipeline. Production behavior is unchanged. There is no
new Lean extension in this investigation.

Reproduce with:

```bash
cargo test -p runtime_core --release --lib cycle_measurement_probe -- --nocapture
cargo test -p runtime_core --release --test test_joint_cycle_clock -- --nocapture
```

The measured worktree used Rust 1.100.1 on Linux x86_64. The final native
`cargo test -p runtime_core --release` run passed 330 tests, with no failures
and one existing ignored test. The two records were collected from that full
run; the focused commands above reproduce their respective experiments.
The tested implementation and records are committed in
[`793ed2022bf85d04c34c2b8137bf6ca980d22783`](https://github.com/rhythmatician/FractalSync/commit/793ed2022bf85d04c34c2b8137bf6ca980d22783).
Performance and floating-point results can vary by host. Hosted CI status is
tracked on the PR separately; native success does not assert completed CI.

## 1. The steady clock fails the phase-stability gate

With raw offset cosine anchors, `q_cycles = 4`, and the default phase correction
gain 0.65, the probe examines 1,875 post-warmup hops. It accepts 612 and rejects
1,263 at the **phase-variance gate**. No hop in this case first fails the ratio,
common-frequency range, direct-observation, or confidence gates.

To avoid diagnosing only accepted samples, the probe follows the first
accepted identity pair, IDs `[4, 1]`, through every subsequent hop. From its
first acceptance at 12.7147 s, both modes are directly observed and their
rational relationship exists on all 1,842 remaining hops. The relationship
history always contains 32 observations. Its circular phase variance exceeds
0.15 on 1,230 of those hops. Thus losing the selected identities or deleting
their relationship history is unnecessary to explain this steady-case
interruption. The selected pair persists while the stability assessment
oscillates with the input cycle.

The following ablations use the existing configuration rather than modifying
production semantics:

| Evidence and phase gain | Steady accepted hops / 1,875 | Drift accepted hops / 1,875 | Distinct accepted pairs during drift |
| --- | ---: | ---: | ---: |
| Raw, gain 0.65 | 612 | 477 | 7 |
| Raw, gain 0 | 1,875 | 1,290 | 18 |
| Causally centered, gain 0.65 | 1,875 | 1,483 | 9 |

Suppressing measured-phase correction removes this steady-case gate failure.
Under drift, substantial identity and nomination problems remain. These
accepted-hop counts do not assert that one persistent accurate clock survives
throughout the drifting record. Gain zero can permit accumulated phase drift
and loss of the original identities; a constant reference offset alone would
not explain those failures.

For the intended 3:4 phases, measurement errors enter the relation as

$$
4\widehat\phi_3-3\widehat\phi_4
=4\alpha-3\beta+4\epsilon_3-3\epsilon_4.
$$

The underlying common motion cancels, but component-dependent errors need not.
No subdivision of either clock is required for this failure.

## 2. Transfer-phase compensation amplifies the ripple

The single-scale probe uses the real `step_grid` and `scale_measurement`
functions. A long settling interval excludes acquisition. The final 2,400 hops
cover 100 cycles for an input and scale center of 1.953125 Hz, or 24 hops per
cycle at the canonical 1024/48000-second cadence.

For the stationary input $0.5+0.4\cos(2\pi ft)$ at `q_cycles = 4`:

| Quantity | Measured value |
| --- | ---: |
| Frequency-error RMS | 0.005588 Hz |
| Remodulated phase-error standard deviation before compensation | 0.002825 rad |
| Canonically compensated phase-error standard deviation | 0.143064 rad |
| Phase-error standard deviation using one-cycle-smoothed detuning | 0.025001 rad |

The two-stage transfer function at detuning
$\delta=2\pi(\widehat f-f_c)\Delta t$ is

$$
H(\delta)=\left(\frac{1-\rho}{1-\rho e^{-i\delta}}\right)^2,
\qquad \rho=e^{-\Delta t f_c/q}.
$$

Its phase derivative at zero detuning is

$$
\left.\frac{d\arg H}{d\widehat f}\right|_{f_c}
=-\frac{4\pi\rho\Delta t}{1-\rho}
\approx -25.6\ \mathrm{rad/Hz}.
$$

Subtracting this transfer phase converts a small oscillating detuning estimate
into a much larger oscillating phase correction. The formula is an ordinary
derivation from the implemented filter, not a new Lean theorem. The probe
checks the compensation formula against the actual implementation numerically.

This does not imply that all phase compensation should be removed: an
off-center sinusoid has a genuine filter phase lag. Standard deviation also
omits constant bias. The problem is applying a steady single-frequency
transfer correction using an instantaneous detuning contaminated by other
components of the evidence.

Two controls prevent an overly broad remedy:

- For a stationary rectangular pulse at `q_cycles = 4`, causal mean removal increases
  compensated phase-error standard deviation from 0.012210 to 0.053507 rad.
  For a smooth pulse it increases from 0.030017 to 0.044994 rad. Centering
  changes component interference and is not universally beneficial.
- With genuine sinusoidal frequency modulation of amplitude 0.12 Hz and
  period 16 s, one-cycle smoothing of the detuning increases phase-error RMS
  from 0.615555 to 0.830490 rad on the raw offset-cosine case. Smoothing
  reduces stationary ripple at the cost of lag under actual rate change.

## 3. Conditional estimation of waveform and clock

The prototype uses established separable nonlinear least squares, commonly
called variable projection: optimize a small set of nonlinear clock parameters
while solving the linear waveform coefficients for every candidate. See
[O'Leary and Rust, *Variable Projection for Nonlinear Least Squares Problems*](https://www.nist.gov/publications/variable-projection-nonlinear-least-squares-problems).
The distinction between instantaneous frequency and wave shape also has
established analysis; see [Wu, *Instantaneous frequency and wave shape functions (I)*](https://www.math.ucdavis.edu/~saito/data/synchrosqueezing/wu_instfreq-wavshapefcn.pdf).
No novelty or necessity of Ramanujan coordinates is claimed.

After 6 s, the actual uncentered CycleBank supplies the first eligible common
frequency seed. The prototype then uses a declared channel-role prior:
channel one is generated by the 3-fold cycle and channel two by the 4-fold
cycle. It does not discover that assignment or continually recover new
identities. The fitted local model is

$$
\psi(\tau)=2\pi(f_m\tau+\tfrac12 a\tau^2),\qquad
x_j=\mu_j+\sum_{k=1}^{K}
  \left[A_{jk}\cos(kr_j\psi)+B_{jk}\sin(kr_j\psi)\right],
\quad(r_1,r_2)=(3,4).
$$

The window duration is fixed at $2/f_{\rm seed}$ seconds. Candidate rates do
not alter which samples enter a fit. Samples have exponential weights within
that window. Every 16 hops, a deterministic local search profiles frequency
and optionally slope, solving each channel's ordinary weighted Gram system.
The objective sums residual fractions normalized by each channel's centered
weighted variance.

Declared priors and gates are frequency 0.45 to 0.85 Hz, slope at most 0.06 Hz/s
in magnitude, at least 90% window span and 75% sample occupancy, current
evidence, sufficient numerical rank, and residual fraction below 0.15 in each
channel. Candidate frequency and sampling limits are checked at both window
endpoints. Fixed-hop cadence violations and nonfinite inputs are rejected
without changing state. Missing evidence is represented by `None` at its
normal timestamp. Supported continuation expires 0.7 s after the last accepted
fit; a bounded unsupported trajectory remains for diagnostics.
The historical window can remain acceptable for a while after a relationship
changes, so 0.7 s is not a bound on detecting that change.

The phase is integrated from endpoint rate estimates. Refitting a waveform
never resets this accumulated phase. Waveform coefficients absorb an arbitrary
constant phase origin. Future forecasts use only the fitted local rate/slope
and previously learned coefficients. The search is local and finite; neither
global optimality nor correct initial acquisition is guaranteed.

Seven methods are retained: constant-rate K4 profile; rate-plus-slope K4 and K1
profiles; integrated rate of the originally nominated bank pair; a one-cycle
smoothed version of that rate; frozen observed seed; and an ideal-current-clock
baseline. All use the same downstream eight-harmonic target fitter. The target
never enters clock estimation. Predictions mature before the current target
is assimilated. The ideal control knows current true phase and rate, but still
forecasts at constant current rate; it has no future oracle.

## 4. Positive results and failures

Each fixture lasts 52 s, with scoring after 12 s and a 256 ms horizon. The
following table gives the K4 rate-plus-slope profile. Phase error is unwrapped
and uses **one fixed offset at the start of evaluation**, never a new alignment
per window or epoch.
Target RMSE is in the constructed scalar evidence's amplitude units, not
seconds or beat-timing error. These are deterministic exploratory fixtures,
not held-out recordings or statistical population estimates.

| Fixture | Supported ticks / 1,875 | Target forecasts / 1,863 | Target RMSE | Rate RMSE, Hz, all ticks | Phase RMSE, rad, all ticks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Steady offset cosines | 1,875 | 1,863 | 0.000164 | 0.0000101 | 0.001461 |
| Slow tempo drift | 1,875 | 1,863 | 0.027736 | 0.002483 | 0.089474 |
| Tempo step | 1,875 | 1,863 | 0.038243 | 0.011064 | 0.055321 |
| Waveform change | 1,875 | 1,863 | 0.008773 | 0.002094 | 0.035805 |
| Smooth pulses | 1,875 | 1,863 | 0.000766 | 0.000214 | 0.003283 |
| Rectangular pulses | 0 | 0 | unavailable | 0.164281 | 23.828347 |
| Missing anchors | 1,620 | 1,576 | 0.047981 | 0.007477 | 0.495677 |
| Split relationship | 738 | 738 | 0.058932 | 0.162252 | 12.019338 |
| Fast within-cycle modulation | 1,875 | 1,863 | 0.013067 | 0.071671 | 0.189683 |

The last two columns include unsupported frozen or clipped diagnostic
continuations. In particular, the large rectangular-pulse and split-case phase
errors are not errors of 1,875 supported outputs. Forecast RMSE instead covers
only issued forecasts. Coverage and error must be read together.

Comparisons below use exactly the same forecast origins within each row:

| Fixture | Paired count | K4 rate+slope RMSE | Integrated bank-rate RMSE |
| --- | ---: | ---: | ---: |
| Steady | 1,863 | 0.000164 | 0.002003 |
| Drift | 1,819 | 0.027984 | 0.230864 |
| Tempo step | 1,851 | 0.038080 | 0.099574 |
| Waveform change | 1,863 | 0.008773 | 0.003115 |
| Smooth pulses | 1,863 | 0.000766 | 0.001663 |
| Missing anchors | 664 | 0.029164 | 0.229688 |
| Split relationship | 722 | 0.059540 | 0.229856 |

There is no paired comparison with the integrated-rate baseline for rectangular
pulses or fast within-cycle modulation because that baseline has zero forecast
coverage. The missing-anchor comparison also has an explicit interface
asymmetry: the prototype receives `None`, whereas the existing bank receives
zero channel samples because its observation interface has no mask.

The adverse controls are part of the result:

- **Waveform change:** the higher-harmonic phases change at 26 s while the
  true rate remains fixed. Integrated rate beats the K4 chirp profile, and
  smoothed bank rate does better still: RMSE 0.001416 versus 0.008773 on all
  1,863 origins. The joint estimator can still misread shape change as rate
  change. K1 rejects throughout this fixture, including before the change,
  because the omitted harmonics exceed its residual gate.
- **Rectangular pulses:** the bank nominates a 0.475719 Hz seed for a true
  0.64 Hz construction. All three profile methods accept zero fits. A local
  continuation model has not solved acquisition or octave/subharmonic errors.
- **Model complexity:** K1 and K4 chirp profiles perform almost identically
  on cosine anchors; K4 adds no demonstrated benefit there. For smooth pulses,
  K1 never passes its residual gate, while constant-rate K4 gives RMSE
  0.000233 and chirp K4 gives 0.000766. Additional rate flexibility can hurt
  a stationary case.
- **Missing and split evidence:** support declines and all-tick integrated
  phase can drift substantially. A good RMSE on the surviving origins does
  not certify continuous operation or successful reacquisition. The preserved
  time traces and before/after segments must accompany any stronger claim.

The first target forecasts occur around 10 s, after the explicit seed wait
and subsequent learning. This acquisition delay and the local-search cost
require separate production evaluation. Aggregate elapsed test time is not
a real-time deadline benchmark.

## 5. What the data cannot identify

For the unrestricted common-phase model $x_j(t)=F_j(\theta(t))$, let $g$ be a
smooth strictly increasing lift of a circle diffeomorphism:

$$
g(u+2\pi)=g(u)+2\pi,\qquad g'(u)>0.
$$

Then

$$
\widetilde\theta=g\circ\theta,\quad
\widetilde F_j=F_j\circ g^{-1},\quad
\dot{\widetilde\theta}=g'(\theta)\dot\theta
$$

produce exactly the same observations in every channel. A steady clock with
warped periodic waveforms and a periodically varying clock with different
waveforms can be observationally equivalent. More repetitions or channels
sharing that same unrestricted reparameterization do not eliminate it.
Temporal smoothness and waveform restrictions select a convention or a
model class; they are additional assumptions.

The prototype's finite K and known per-channel multiples restrict that class.
A generic common-phase warp creates sidebands that these particular 3-fold
and 4-fold bases cannot all represent. Accordingly, the numerical fixture
`within_cycle_fm_ambiguity`, with
$\theta=2\pi(0.64)t+0.12\sin(2\pi(0.64)t)$, is a fast-modulation/model-mismatch
stress test. It is not a demonstration of two exact representations inside
the implemented truncated model.
Its rate slope reaches approximately 0.309 Hz/s, exceeding the prototype's
declared 0.06 Hz/s limit. Failure to follow that modulation is therefore also
an explicit model restriction, not merely an optimization failure.

In that fixture the constant K4 profile predicts the target with RMSE 0.003794,
while chirp K4 gives 0.013067 and the ideal-current-clock baseline gives
0.029173. The last comparison does not outperform perfect future information:
the ideal baseline extrapolates current rate and therefore mispredicts rapid
future modulation. Low forecast error alone does not identify the physical
within-cycle rate.

## Disposition

The evidence supports a specific phase-compensation failure mechanism and a
useful conditional waveform/rate estimator. Production work still requires
robust acquisition, a principled response to waveform changes, support-aware
loss/reacquisition behavior, independent fixtures and real recordings, and
computational budgeting. No universal steady-clock interpretation, general
meter detector, perceptual conclusion, or unique physical phase has been
established. The earlier all-mode baseline comparison remains unresolved.
