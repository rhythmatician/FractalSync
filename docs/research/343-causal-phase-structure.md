# Causal common-cycle phase structure from CycleBank

Issue [#343](https://github.com/rhythmatician/FractalSync/issues/343),
PR [#345](https://github.com/rhythmatician/FractalSync/pull/345).
Related: #339/#340, #252, #123/#126, #100/#109, and #264.

## Result and scope

A causal harmonic regression can learn and predict the constructed accent
waveform when supplied a suitable clock. Transferring that method to a clock
nominated by the actual Rust CycleBank initially produced **zero usable
common-clock forecasts**. An exploratory ablation subsequently restored all
1,863 scored forecasts on the steady synthetic fixture by removing a causally
estimated running mean from the bank's input evidence. Tempo drift, missing
anchors, and broken relationships remain substantially less reliable.

These are synthetic numerical results. They support investigating the upstream
clock measurements and their continuity. They do not establish a production
fix, general meter discovery, human rhythmic perception, or an advantage over
a successful regression using all CycleBank modes. This PR adds no Lean
theorem and does not change the production CycleBank or Player contract.

## Evidence and reproduction

The executable method is the Rust integration-test
[harness](../../runtime-core/tests/test_phase_structure.rs) and its
[regression support module](../../runtime-core/tests/support/phase_structure.rs).
The bank under test is the actual
[CycleBank implementation](../../runtime-core/src/cycle_bank.rs), not a
Python or JavaScript reimplementation. The architectural boundary remains
[ADR 0003](../adr/0003-predictive-cycle-bank.md): several generic temporal modes
may coexist, with no foundational global tempo or beat/bar convention.

| Evidence | Code commit | Hosted run / Rust job | Contents |
| --- | --- | --- | --- |
| [Initial record](../../formal/checks/causal-phase-structure-initial.json), schema `phase-structure-probe/1` | `a9b096e834a19dc7f4a7166678cd7a2e61be97ef` | [47000850001](https://github.com/rhythmatician/FractalSync/actions/runs/47000850001), job `143892761550` | Seven fixture records and two cost records; original zero-coverage result retained |
| [Follow-up record](../../formal/checks/causal-phase-structure-followup.json), schema `phase-structure-probe/2` | `02791989b0774ff5a1208fde3b53b96ac6a93a44` | [47001310254](https://github.com/rhythmatician/FractalSync/actions/runs/47001310254), job `143894406647` | Sixteen fixture/policy records and two cost records |

Both files retain the code commit that generated their numbers. The follow-up
record was committed separately in `c1930085419b7826e94cb1f7a7304b292195372c`.
Its code was also executed locally with Rust 1.100.1 on
`x86_64-unknown-linux-gnu`; all three tests in this harness passed. This local
check is independent execution, not a bitwise-reproducibility claim about
floating-point results or timings across hosts.

From a checkout of the corresponding commit, run:

```bash
cargo test -p runtime_core --release --test test_phase_structure -- --nocapture
```

Lines beginning `PHASE_STRUCTURE_RESULT ` contain JSON records. The harness
writes these directly to stdout so successful results also appear in normal
CI test logs. Test output interleaving can change record order. Runtime cost
measurements are host-dependent.

## Fixture and declared priors

The hop is the canonical `HOP_LENGTH / SAMPLE_RATE = 1024 / 48000` seconds.
Each record lasts 52 seconds. Forecast origins begin at 12 seconds, with a
fixed 12-hop, 256 ms horizon. This gives 1,863 eligible origins per record.
The ideal common phase and frequency are

$$
\theta(t)=2\pi(0.64)t+28d\left(1-\cos(2\pi t/28)\right),
\qquad f(t)=0.64+d\sin(2\pi t/28).
$$

Here $d=0$ for the steady fixture and $d=0.08$ Hz for drift. Two evidence
channels provide the anchors

$$
a(t)=0.5+0.4\cos(3\theta(t)+0.2),\qquad
b(t)=0.5+0.4\cos(4\theta(t)-0.4).
$$

The target waveform is

$$
x(t)=0.8+0.24\cos(\theta(t)+s)+0.12\sin(2\theta(t)-s)
     +0.18\cos(3\theta(t)+0.2)+0.16\cos(4\theta(t)-0.4).
$$

Its first and second harmonics deliberately contain information absent from
the anchor pair alone. A better fit with all eight harmonics is therefore a
check that the estimator recovers that constructed information. It is not
evidence that these harmonics are useful on arbitrary music.

The bank is configured over 0.35 to 6 Hz. Common-clock nomination explicitly
looks for a **3:4 anchor relationship** and a common frequency in
**[0.45, 0.85] Hz**. These are fixture priors, not inferred musical meter.
Candidates must have both modes directly observed, minimum confidence 0.15,
generalized-phase circular variance at most 0.15, and frequency residual at
most 0.02. An eligible previous identity pair is preferred; otherwise the
harness chooses the highest configured quality score.

For the selected lower and higher modes, the clock uses

$$
\widehat f=\tfrac12(f_{\rm low}/3+f_{\rm high}/4),\qquad
\widehat\theta=\operatorname{wrap}(\phi_{\rm high}-\phi_{\rm low}).
$$

The phase difference uses $4-3=1$. Its constant phase offset is an arbitrary
gauge, not an identified downbeat. Successive observations of the same pair
receive a limited phase correction: 0.15 times the circular residual, clipped
to 20% of the positive predicted phase advance. A residual larger than
$\pi/2$ or a changed pair starts a new clock epoch and regression fit.

The additional fixtures alter one aspect of this construction:

| Fixture | Change |
| --- | --- |
| `phase_change` | At 26 s, set $s=\pi/2$ in the target's first and second harmonics. The anchor phases and common clock do not jump. This is a waveform/accent change. |
| `omissions_and_mask` | Set selected target accents to zero during 22 to 28 s; mark the target unavailable during 30 to 33 s. A zero observation and an absent observation have different meanings. |
| `anchor_loss` | Replace both oscillating anchor channels by their constant 0.5 offsets during 26 to 32 s. The target continues. |
| `split_relation` | After 26 s, add 0.31 Hz to the higher anchor. The target continues using the original common phase. |
| Target-visible control | Also pass the target to CycleBank as a third evidence channel. Only the unmasked steady and drift cases use this control. |

These are scalar evidence channels. There is no PCM ingestion, real recording,
human annotation, or perceptual test in this experiment.

## Causal regression and forecast ordering

For harmonic indices $H$, the real basis is

$$
v(\theta)=\left(1,\sqrt2\cos(k\theta),\sqrt2\sin(k\theta)\right)_{k\in H}.
$$

Both quadratures are retained. The basis is orthonormal under uniform phase,
but a causal, finite, exponentially weighted observation history is generally
not uniform. Consequently, simply treating weighted correlations as Fourier
coefficients is biased even when the waveform is exactly in the chosen basis.

The fitter maintains an exponentially weighted Gram matrix $G$, right-hand
side $b$, and observed mass $m$. For a positive phase increment $\Delta$,

$$
\alpha=\exp[-\Delta/(2\pi\cdot1.5)],\qquad w=1-\alpha.
$$

All sufficient statistics decay by $\alpha$. An observed value adds
$wvv^\mathsf T$, $wvx$, and $w$, respectively. A missing value adds nothing;
it is never treated as zero. This is endpoint quadrature with a memory of
1.5 **clock cycles**, not a fixed number of seconds. Alternative clock rates
therefore also change the memory measured in wall time.

Every eight updates, once the accumulated phase span reaches one turn and
observed mass reaches 0.35, the fitter solves

$$
(G/m+10^{-4}I)\beta=b/m.
$$

Before this solve, unregularized Cholesky pivots must each be at least 0.02.
This is a heuristic coverage/numerical gate, not a certified minimum
eigenvalue, statistical confidence bound, or universally phase-gauge-invariant
availability test. The ridge is isotropic, including DC. Conditional on a
well-defined accepted solve, a fixed phase-origin rotation preserves the
fitted function in exact arithmetic. The numerical test exercises one such
offset, 0.73 radians; it does not prove all offsets preserve gate decisions.

Inputs are rejected if nonfinite, dimensionally inconsistent, nonpositive in
phase advance, or under-sampled according to
$\max(H)\Delta\geq\pi$. The caller owns clock identity and discards a fit on
invalid clock continuation. The support object itself does not clear old
coefficients when `update` returns `false`, so that caller contract matters
for any future reuse.

At every hop, the harness first scores forecasts made 12 hops earlier. Only
then may the current target update a fit or enter the target-visible bank.
New forecasts can use all evidence through the current hop. Future phase,
future target values, and future tempo are unavailable to the estimator.

The `oracle_*` controls receive the current ideal phase and rate as explicit
experimental privileges. Even these controls extrapolate at the **current**
rate for 256 ms; they do not consult future drift. They are ideal-clock
baselines, not mathematical bounds on every possible forecast method. The
bank paths use the ideal phase only to compute post-hoc error metrics.

## Comparisons and exact-denominator grouping

| Record name | Representation and clock |
| --- | --- |
| `oracle_full` | Harmonics 1 through 8 of the current ideal common clock |
| `oracle_pair` | Harmonics 3 and 4 only, with the same ideal clock |
| `fixed_time` | Harmonics 1 through 8 of a fixed 0.64 Hz clock |
| `double_clock` | Harmonics 1 through 8 of $2\theta$ |
| `half_clock` | Harmonics 1 through 8 of $\theta/2$ |
| `oracle_naive` | Weighted correlations $b/m$ without the Gram correction; same accepted histories and availability as `oracle_full` |
| `persistence` | Repeat the currently observed target |
| `bank_full`, `bank_pair`, `bank_naive` | Corresponding fits using the nominated and continued CycleBank common clock |
| `bank_all_modes` | Independent regression on the current directly observed, confidence-qualified CycleBank modes, using each mode's own predicted phase |

The alternative clock rates are not symmetric negative controls. The half-rate
clock can represent the entire target using its even harmonics 2, 4, 6, and 8.
Its good fit demonstrates a subharmonic representation ambiguity. The
double-rate basis lacks the target's odd common-clock harmonics. Forecast
error alone therefore does not identify a unique fundamental or a musical
beat convention.

For a declared 60-point phase grid, the retained harmonic $k$ belongs to exact
denominator $q=60/\gcd(60,k)$. Its real-pair energy is
$\beta_{k,c}^2+\beta_{k,s}^2$. For example, harmonics 3 and 4 map to
denominators 20 and 15. The denominator is a period in **grid samples**, not a
count of musical cycles per turn or a Julia orbit period.

This grouping relabels the retained Fourier information. It does not add
information, complete omitted Fourier bins, or implement a new source of
predictive power. Only harmonics 1 through 8 are retained, so these energies
are not the complete 60-point exact-period decomposition. No denominator
energy enters the clock nomination or forecast computation.

## Initial result: no bank transfer

The initial run used `q_cycles = 2` and strict continuation. Every one of its
seven fixtures had zero `bank_full`, `bank_pair`, and `bank_naive` forecasts.
For the steady and drifting anchor-only cases, the bank nominated a clock on
140 and 315 post-warmup hops, respectively, but restarted it into 69 and 91
epochs over the full run. Nomination did not persist long enough to support
the gated regression.

The initial `bank_all_modes` baseline was nested beneath the common-clock
gate, so its zero coverage did not constitute an independent comparison. The
follow-up corrects that coupling, and also preserves other baselines' eligible
origins when a bank clock update is rejected. The original record is retained
as provenance; claims about the independent all-mode baseline use the
follow-up implementation.

The supplied-clock controls show that learning the constructed waveform was
not the immediate bottleneck:

| Control | Steady RMSE | Drifting RMSE |
| --- | ---: | ---: |
| Ideal clock, full harmonics | 0.0001047 | 0.001663 |
| Ideal clock, anchor pair only | 0.210059 | 0.209644 |
| Fixed 0.64 Hz clock | 0.0001047 | 0.258139 |
| Double-rate clock | 0.280672 | 0.278947 |
| Half-rate clock | 0.0001117 | 0.001663 |
| Ideal clock, uncorrected correlations | 0.166283 | 0.168500 |
| Persistence | 0.393295 | 0.389305 |

Every entry above has the same 1,863 scored origins. The fixed clock is
effectively exact for the intentionally steady fixture; there is no reason
to expect an estimated clock to outperform it there.

## Follow-up: centering and bounded continuation

These policies were selected after observing the initial failure. This is an
exploratory ablation, not a held-out evaluation or a pre-registered comparison.
`q_cycles` is the implementation's filter-memory parameter, not a claim about
a conventional resonator's quality-factor convention.

Causal centering subtracts a one-pole running mean with a 4-second e-folding
time, initialized from the first observed sample and updated using only the
current and past samples. It uses neither the true DC value nor a whole-record
mean. The regression target is unchanged; only evidence supplied to CycleBank
is centered.

The hold policy permits at most 32 hops, approximately 683 ms, of constant-rate
continuation while both previously selected identities still survive in
CycleBank. The target is not assimilated into the common-clock fit during
holds. Its sufficient statistics continue to decay, and a forecast can be
issued only while the fit remains available. Reacquisition with a large phase
residual, a changed identity pair, or exhausted support starts a new epoch.

| Policy | Fixture | Scored bank forecasts / eligible origins | Target RMSE | Clock epochs over full run |
| --- | --- | ---: | ---: | ---: |
| Raw, Q2, strict | Steady | 0 / 1,863 | unavailable | 69 |
| Raw, Q2, strict | Drift | 0 / 1,863 | unavailable | 91 |
| Raw, Q4, strict | Steady | 0 / 1,863 | unavailable | 48 |
| Raw, Q4, strict | Drift | 0 / 1,863 | unavailable | 54 |
| Centered, Q4, strict | Steady | 1,863 / 1,863 | 0.007048 | 12 |
| Centered, Q4, strict | Drift | 582 / 1,863 | 0.089907 | 34 |
| Raw, Q4, hold | Steady | 0 / 1,863 | unavailable | 37 |
| Raw, Q4, hold | Drift | 0 / 1,863 | unavailable | 32 |
| Centered, Q4, hold | Steady | 1,863 / 1,863 | 0.007066 | 2 |
| Centered, Q4, hold | Drift | 1,131 / 1,863 | 0.137194 | 13 |

At fixed Q4 and strict continuation, centering changes steady coverage from
zero to complete. Increasing filter memory or adding the bounded hold to raw
evidence does not restore forecasting. This supports investigating upstream
evidence and clock quality. It does not isolate phase compensation from ridge
strength, ridge competition, or identity changes: centering changes all of
those inputs to the later selection process.

Under drift, the hold policy increases coverage from 582 to 1,131 scored
forecasts. The RMSEs in those two rows are measured on different origin sets.
They show a coverage/error tradeoff; they do not prove that holding makes the
same forecasts better or worse. A matched-origin comparison between policies
would require retaining or rerunning their aligned per-origin errors.

The centered hold policy gives the following comparisons on the **same
origins within each row**:

| Fixture | Paired count | Full fit RMSE | Pair-only RMSE | Naive RMSE | Fixed-clock RMSE | Persistence RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady | 1,863 | 0.007066 | 0.210592 | 0.167481 | 0.000105 | 0.393295 |
| Drift | 1,131 | 0.137194 | 0.247330 | 0.245026 | 0.256136 | 0.393898 |
| Accent phase change | 1,131 | 0.158139 | 0.243470 | 0.251437 | 0.257305 | 0.393631 |
| Omissions and mask | 1,019 | 0.180437 | 0.263065 | 0.262682 | 0.265434 | 0.394089 |
| Anchor loss | 779 | 0.147854 | 0.257476 | 0.237327 | 0.249552 | 0.394100 |
| Split relationship | 397 | 0.154038 | 0.259843 | 0.250160 | 0.247123 | 0.396382 |

The masked record has 1,723 scorable future targets out of 1,863 eligible
origins; the other rows have 1,863. A model's missing prediction is an
abstention, not a zero error. The raw JSON preserves each model's availability
and every listed pair's common-support count. The table is a conditional
accuracy comparison, not a penalty-adjusted overall score.

Of the 1,131 drift forecasts, 895 originated with a directly nominated clock
and 236 during a hold. The underlying intended 3:4 anchor relationship is
broken at 26 seconds in the split fixture, but the centered hold policy still
records 63 direct nominations after 30 seconds. That prevents a claim of
reliable relationship-loss detection. These aggregate records do not retain
enough identity provenance to decide whether every later nomination is a
spurious version of the original relationship or a different detected pair.

Exposing the target as a third bank channel gives 1,863 steady forecasts with
RMSE 0.039154 and 954 drifting forecasts with RMSE 0.151114. Supplying more
evidence does not automatically improve this nomination policy.

## Baseline and metric limitations

The independent all-mode baseline uses a separate Gram fit. Its basis includes
the phases of all directly observed modes with confidence at least 0.15. It
resets whenever that active identity set changes, uses nominal-rate wall-time
forgetting, and must pass the same numerical gate. With raw Q2 evidence it
produces 1,363 steady forecasts and 1,183 drifting forecasts, with RMSEs
0.222319 and 0.224669. With centered Q4 evidence it produces **zero usable
forecasts** in every recorded case.

Changing active sets and correlated basis functions are possible obstacles in
that baseline, but this record does not attribute its failures individually.
Its failure is an unresolved comparator problem. The common-clock method has
not been shown superior to a successful all-mode predictor, and the results
do not establish an advantage of Ramanujan grouping over ordinary Fourier
coordinates.

Several metric details matter when interpreting the JSON:

- `clock_epochs` counts starts throughout the full 52 seconds. Nomination,
  hold, frequency, phase, and mode-count diagnostics begin at 12 seconds.
- `clock_relative_phase_error` removes a ground-truth-derived constant offset
  separately at each epoch. That offset is used only for evaluation. The
  metric measures within-epoch error and can hide discontinuities between
  epochs; it is not an absolute-phase or whole-run continuity certificate.
- `common_frequency_rmse_hz` includes only directly nominated hops. It omits
  absent and held clocks, so low RMSE with low coverage is not reliable
  whole-run tracking.
- Despite its field name, `mean_observed_modes_after_warmup` counts published
  `bank.modes()`, including surviving modes with missing observations. It is
  not a count restricted to current direct support.
- The last retained denominator-energy vector is a snapshot of the most
  recent available fit. It is not a trajectory, and it may outlive a later
  loss of fit availability in the aggregate record.

Mean removal is not a universal cure for phase ripple. It removes a particular
component of the evidence and changes interference between components. A
different pulse shape or spectrum can respond differently. No general
recommendation to high-pass every CycleBank input follows from the offset
sinusoidal anchors in this experiment.

## Measurement and joint-clock extension

The [CycleBank diagnosis and conditional waveform-clock follow-up](343-cycle-clock-diagnosis.md)
instruments the actual filter and tracking stages. It attributes the steady
fixture's interruptions to a recurring phase-variance rejection while the
selected identities remain directly observed, quantifies amplification by
transfer-phase compensation, and tests a locally fitted waveform/rate model.
The note retains negative pulse, shape-change, missing-evidence and
fast-modulation controls, and distinguishes model assumptions from physical
clock identifiability. The initial and follow-up records above remain unchanged
evidence for the earlier method.

## Cost and verification boundary

The cost probe measures one evidence channel and one clock hypothesis. It
includes basis construction, fit update, and forecast, with a dense solve
every eight updates. It excludes CycleBank processing, clock acquisition,
the renderer, bindings, and transport.

| Follow-up host measurement | 8 harmonics | 32 harmonics |
| --- | ---: | ---: |
| Mean update/forecast | 1.288 microseconds | 14.576 microseconds |
| Median | 0.902 microseconds | 3.446 microseconds |
| 95th percentile | 3.867 microseconds | 90.090 microseconds |
| 99th percentile | 3.928 microseconds | 98.475 microseconds |
| Maximum of 14,000 measurements | 38.863 microseconds | 148.390 microseconds |

The earlier host gave different timings, retained in the initial record.
Neither run establishes a real-time deadline, browser/WASM performance, or
musically acceptable acquisition latency. Dynamic allocation and the dense
solve remain features of this isolated prototype.

The Rust tests exercise finite-input rejection, positive/alias-safe phase
increments, minimum support, one fixed phase-origin rotation, prefix
invariance of the fitter, and eventual invalidation under missing evidence.
They also check ideal-clock behavior on these constructed targets. Zero bank
coverage is emitted as a research result rather than hidden behind a failing
performance assertion. The prefix check is not a formal proof of the entire
pipeline, and no Rust-to-Lean implementation correspondence is claimed.

## Research disposition

The evidence supports phase-domain harmonic regression as a usable conditional
representation for the constructed target, the need to correct a nonuniform
weighted Gram matrix, and the importance of upstream clock quality. It also
shows that finite-horizon forecast accuracy does not uniquely choose a
fundamental clock.

The follow-up linked above now attributes the steady-case interruptions to
measured phase instability and evaluates a conditional waveform/rate estimator.
Open work includes acquisition and reacquisition, robustness to waveform
changes, repairing or replacing the unsuccessful all-mode comparator,
and testing independent inputs and real recordings. Human judgments of beat,
syncopation, polyrhythm, and audiovisual correspondence remain separate
questions. No rhythmic perceptual hypothesis from #264 is settled by these
synthetic prediction results.
