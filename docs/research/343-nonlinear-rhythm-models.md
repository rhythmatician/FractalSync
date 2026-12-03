# Shared nonlinear timing, waveform variation, and representation cost (#343)

## Decision

The matched nonlinear comparison addresses the constructed cubic-timing failure.
On the fresh-seed finite-Fourier cubic control, shared quadratic/static forecast
NMSE is 0.611517 and shared cubic/static NMSE is 0.062702. Explicit waveform
variation also helps the changing-mixture controls. Separately evolving cubic
trajectories still favor separate predictors under the same forecasting protocol.
These results isolate useful predictive capacity; they do not identify causal
clock coupling or a unique metrical representation.

The full Schism replay still provides no aggregate forecast advantage. Primary
selected NMSE is 1.223983 versus 1.186914 for the exactly preserved legacy causal
mean/AR selector, a 3.12% excess. Every mature block remains unresolved under the
declared evidence rule. The structural preference changes model choices but does
not resolve alternate-ratio ambiguity. This result supports neither a persistence
increase nor a clock-validity claim.

This extends the [mixed-channel comparison](343-mixed-channel-rhythm-models.md).
The supplied MIDI and both PDF transcriptions remain fallible corroborating
references. No score position, supplied tempo, instrument assignment, or nominal
source rate enters inference. Constructed truth is used only by fixture
construction and independent adequacy/evaluation checks, never by estimator
fitting or selection. This remains offline research outside the runtime and
training import graphs.

## The distinction being tested

The preceding shared cubic control could favor separate quadratic phases. That
experiment did not isolate phase-order misspecification from waveform variation
or finite search. Fixed physical-time pulse decay changes waveform shape in
phase coordinates during tempo drift. The new experiment crosses those factors
and compares matched shared/separate representations.

There is a further overlap. For a single harmonic,

    A(t) cos(phi(t)) + B(t) sin(phi(t)) = R(t) cos(phi(t) - psi(t)),

where R=sqrt(A^2+B^2), psi=atan2(B,A), and, wherever R>0,

    psi'(t) = (A B' - B A') / (A^2 + B^2).

Changing Fourier coefficients therefore permits phase motion as well as amplitude
change. In particular,

    cos(phi + delta) = cos(phi) - delta sin(phi) + O(delta^2).

A small linear phase drift is represented to first order by affine sine/cosine
coefficients. For harmonic h, a common phase shift rotates the coefficients by
h*delta. Independent changes of harmonic coefficients can additionally alter
shape. At R=0 the harmonic phase is undefined. These are conventional algebraic
and Taylor statements, not new Lean proofs or a claim that every affine-waveform
signal is exactly equivalent to independently timed sources.

Consequently, even a successful shared model with variable coefficients does not
establish one physical clock. The question is which constrained representation
predicts the observations, and which restrictions explain a particular failure.

## Matched model families

Eight models cross three factors:

| Factor | Alternatives |
| --- | --- |
| Timing relation | One common phase with integer constituent orders; two separately evolving phases |
| Phase degree | Quadratic; cubic |
| Waveform coefficients | Constant; affine in physical time |

Each constituent has four Fourier harmonics and coefficients in every observed
channel. A shared p:q model has two blocks at orders p,2p,3p,4p and q,2q,3q,4q.
The separate model has the corresponding two blocks with independently fitted
phases. Shared harmonic columns remain duplicated, just as in the nested
separate representation, with the same coefficient penalty. Deduplicating only
the shared form would give the models different ridge objectives.

For example, 3:4 has overlapping order 12. Its static design has 17 columns and
rank 15 in the matched controls; its affine design has 34 columns and rank 30.
The generic separate affine design has rank 34. Coefficients are predictive
channel parameters, not an identified physical mixing matrix or isolated sources.

A ninth family is a dense cubic-phase periodic template, selecting 16, 36, or
52 harmonics. Its full dictionary receives a complexity cost. Temporal bandwidth
restrictions and ridge parameterization mean this is not a claim of unrestricted
nesting between every dense and sparse candidate.

### Positive bounded nonlinear timing

Rate is represented by Bernstein control values over the complete known
training-plus-forecast timestamp interval. Two controls give a linear rate and
quadratic phase; three give a quadratic rate and cubic phase. Integrating the
basis gives phase exactly in real arithmetic. Positive bounded controls ensure
positive rate and bounded harmonics continuously over that interval. The code
also evaluates actual continuous extrema, including an interior quadratic-rate
vertex.

The convex-hull control restriction is sufficient and can be conservative. It
does not characterize every positive bounded polynomial rate. Every represented
harmonic is capped at 20 Hz, below the 23.4375 Hz observation Nyquist rate. The
nominal source-control range is 0.5--6 Hz, further restricted by that harmonic
ceiling. Shared/dense base controls start at 0.125 Hz. These are declared search
restrictions, not musical or physiological laws.

The same timestamp frame is used for inner fitting, validation, and full refit.
Waveform slopes use the center and half-span of the available training interval.
The prior is therefore explicitly tied to that frame; no invariance of a diagonal
intercept/slope ridge under arbitrary recentering is claimed.

### A shared search pool without a quadratic gate

The catalogue contains every reduced p:q with 1<=p<q<=13. Four lack a
positive-width control interval under the declared source/bandwidth limits,
leaving 53; 1:10 has a degenerate interval with coincident bounds.
For each admissible ratio, the search preserves a quadratic prefit and up to two
direct cubic spectral proposals. Full harmonic-comb and nominated-fundamental
scores provide complementary proposals, with a declared harmonic-mate fallback.
All use only the inner training observations. Cubic inclusion does not depend
on quadratic fit loss.

A common pool is the union of the top five entries under each of the four
shared phase/waveform training objectives, at most twenty entries. Entries retain
both ratio and trajectory/alias. Every shared family receives that same pool and
refines its own objective. Quadratic-to-cubic degree elevation is exact;
cubic-to-quadratic initialization projects phase on inner timestamps with a free
constant, which is absorbed by waveform coefficients. Separate models receive
data-only spectral and nested shared seeds. Dense models also receive shared
cubic seeds and admissible lower-base aliases.

This is a bounded search, not global optimization. Initial proposals, prefit
lineage, shortlisted entries, competing validation aliases, optimizer flags, and
retained initial solutions are all recorded.

## Explicit complexity preference

For each fit define

    K = [2*C*df_ridge + k_phase*ln(N) + 2*ln(2)*L_structure] / (N*C).

Here C is the channel count, N the relevant training sample count, df_ridge the
linear ridge smoother's effective degrees of freedom per channel, and k_phase
the nonlinear control count. Structural bits encode a model/baseline prefix,
family, phase degree, waveform degree, and harmonic count. Shared representations
also encode the reduced integer pair. Positive integers use the gamma-code
length 2*floor(log2(n))+1. Thus 9:13 costs six more ratio bits than 3:4. Dense
templates pay for their larger effective coefficient capacity and harmonic count.

This is a declared structural preference. It is not a calibrated likelihood,
BIC, marginal likelihood, or posterior. Correlated observations and channels,
finite search, flexible waveform gauges, and ridge parameterization prevent
such an interpretation here.

Inner candidates are selected using validation NMSE + lambda*K_inner. The chosen
form is then refitted on the complete available history and gets a separately
recorded K_full. Causal family selection uses only matured past values of
forecast NMSE + lambda*K_full. The primary weight is fixed at lambda=1, with
predeclared sensitivities 0, 0.25, and 4. All raw errors and complexity components
remain available; no weight is selected after seeing evaluation results.

Mean, recursive ridge AR(12), and a regularized linear-trend baseline are included.
The trend uses the same affine-DC penalty as the waveform models, so a changing
channel mean alone cannot establish rhythmic gain. Each weight has a restricted
baseline selector using that same weight. The report also retains common
unpenalized mean/AR/trend and legacy mean/AR selectors to expose the actual
prediction cost of the structural preference.

## Frozen causal protocol and development access

The [protocol](../../formal/checks/nonlinear-rhythm-protocol.json) was frozen
before any new held-out or native forecast. The existing mixed-model results,
including Schism, were already known. Fresh held-out seeds are 401, 503, and 607;
seed 43 remains development data.

An initial development smoke exposed constant-rate screening bias. A complete
sixteen-fixture development version then used quadratic screening; that could
still exclude a cubic-adequate alias. The final search revision described above
was checked before the freeze. Six final-version development fixtures had
completed when the protocol was frozen; the remaining development run continued
unchanged. Its outputs are development evidence, not retroactively held-out data.
The protocol records this access and source hashes explicitly.

The observation cadence is 1024/48000 s. The unchanged duration quantization gives
563 training samples, 141 inner-validation samples, a 47-hop future block
(1.002667 s), and a 94-hop stride. Candidate construction and normalization use
the first 422 training samples. The chosen form is refitted on all 563 samples.
Model choice uses at most six matured forecast blocks after three warming blocks.
The current future observations never select their own forecast.

Loss is squared error normalized by each channel's available-training standard
deviation, averaged across channels/future samples and then equally across
forecast blocks. The separate descriptive evidence rule uses raw matured losses,
baseline gains, consistency, observed cycles, and conditional family ablations.
Its abstention and additional-phase states remain uncalibrated predictive labels.
It is separate from penalized model selection.

### Constructed controls

Sixteen 48-second fixtures share six unknown nonnegative channel mixtures and
paired noise streams. They include common quadratic/cubic timing crossed with
phase-stationary versus fixed-physical-time kernels; common cubic timing with
smooth shape or mixing changes in both coordinates; separate cubic trajectories
in both coordinates; stationary 1% and 8% detuning; noise; an exact-byte causal
narrative duplicate; and two positive finite-Fourier mechanics controls.

The event/kernel controls are not generated by the fitted Fourier model. Their
waveforms have harmonics beyond H4, and the raised-cosine nuisance transition is
not exactly affine in every window. An auxiliary constant-tempo check matches the
phase/physical kernel constructions within the declared truncation tolerance.
Changing tempo separates those constructions as intended.

The two Fourier controls are intentionally within model capacity. An independent
truth-only diagnostic converts their phase laws to bounded controls, fits
noiseless training rows, and verifies future reconstruction. It additionally
checks shared/separate cubic representations with affine coefficients. Truth is
never supplied to estimator fitting, candidate generation, or selection. These
checks separate representational adequacy from search and estimation performance.

## Held-out results

All 48 fresh-seed runs completed after the freeze: sixteen fixtures at each of
seeds 401, 503, and 607. Each fixture contributes 45 mature forecast origins across
the three seeds. Origins overlap in training history, and matched fixtures share
noise and mixing draws. These are descriptive aggregate errors, not independent
classification trials or confidence intervals. The exact narrative duplicate is
not a second independent control.

The following values are raw forecast NMSE at the primary lambda=1. A family
column fixes that family but still uses its causally selected inner candidate;
the final column uses the complete causal selector. Lower is better. All eight
crossed families, all baselines, ratio counts, and all four policies are retained
in the [aggregate summary](../../formal/checks/nonlinear-rhythm-summary.json).
The bundle's full summary additionally retains the per-origin alias records and
native forecast timeline.

| Constructed fixture | Shared quadratic, static | Shared cubic, static | Shared cubic, affine | Separate cubic, static | Complete selector |
| --- | ---: | ---: | ---: | ---: | ---: |
| Common quadratic, H4 Fourier | 0.062155 | 0.062382 | 0.068907 | 0.064375 | 0.062155 |
| Common cubic, H4 Fourier | 0.611517 | 0.062702 | 0.069723 | 0.064387 | 0.062702 |
| Common cubic, phase-coordinate kernels | 0.820069 | 0.311582 | 0.334396 | 0.318148 | 0.311049 |
| Common cubic, physical-time kernels | 0.836914 | 0.321992 | 0.325666 | 0.329703 | 0.323022 |
| Separate cubic, phase-coordinate kernels | 0.938709 | 0.815730 | 0.909125 | 0.383791 | 0.370398 |
| Separate cubic, physical-time kernels | 0.915223 | 0.810459 | 0.914697 | 0.360349 | 0.356538 |
| Stationary 1% detuning | 0.691783 | 0.705862 | 0.480785 | 0.312526 | 0.297551 |
| Stationary 8% detuning | 0.376419 | 0.420821 | 0.356285 | 0.328977 | 0.307855 |
| Colored noise | 1.309548 | 1.300804 | 2.108339 | 1.375692 | 1.073111 |

The H4 cubic control gives the clearest capacity comparison: cubic shared phase
reduces loss by 89.75% relative to quadratic shared phase, without giving each
constituent an independent trajectory. The quadratic H4 control remains near
0.062 under either phase order. Event kernels are harder because their waveform
is outside the exact H4 construction, but their common cubic controls show the
same direction of improvement.

Waveform variation has a separate measurable effect:

| Common cubic nuisance change | Shared static | Shared affine | Separate affine | Shared affine loss reduction |
| --- | ---: | ---: | ---: | ---: |
| Shape, phase-coordinate kernels | 0.334704 | 0.324705 | 0.326528 | 2.99% |
| Shape, physical-time kernels | 0.358789 | 0.317245 | 0.318997 | 11.58% |
| Mixing, phase-coordinate kernels | 0.368672 | 0.312736 | 0.312373 | 15.17% |
| Mixing, physical-time kernels | 0.382715 | 0.306514 | 0.305955 | 19.91% |

For the mixing changes, independently timed affine models improve on the matched
shared affine model by only 0.12% and 0.18%. Affine coefficients do not improve
every fixture; they increase error on both stationary-waveform H4 controls. The
algebraic phase/coefficient overlap therefore remains relevant, but it is not an
empirical claim that the 1% detuning control became indistinguishable: that control
still receives 45 additional-phase forecast-gain states.

All ten distinct common-source controls receive 45/45 one-phase forecast-gain
states at the primary weight. Separate cubic trajectories receive 45/45
additional-phase states with phase-coordinate kernels and 44/45 with physical-time
kernels. Colored noise receives 45/45 unresolved states. These are the declared
predictive labels, not calibrated causal classifications. They must not be
compared with the preceding experiment's state counts as a single-factor change:
the model dictionary, search, fresh seeds, and protocol changed together.

### Ratio ambiguity and complexity sensitivity

At 8% detuning, shared quadratic/static fitting chooses 9:13 at all 45 mature
origins for every declared weight. The evidence split stays at 12 additional-phase
and 33 one-phase states across the sensitivity grid. Increasing structural cost
changes dense-template capacity, but does not resolve this alternate-ratio
explanation. For this fixture, dense-template harmonic choices change from
H16/H36/H52 counts of 2/13/30 at lambda=0 to H16 in all 45 fits at lambda=4.

Even the common cubic phase-kernel fixture selects 3:4 in only 25/45 shared
cubic/static fits; 2:3 accounts for another 17. Good one-phase forecasting does
not uniquely recover the generating ratio. The exact H4 cubic control selects
3:4 in all 45 primary shared cubic/static fits, but lambda=4 changes eleven fits
to lower-order aliases and raises complete-selector loss from 0.062702 to 0.065400.

The cost can also suppress useful nuisance dynamics. On common cubic physical-time
mixing changes, complete-selector loss rises from 0.307033 at lambda=0 to 0.382715
at lambda=4, when all 45 choices become shared cubic/static. These sensitivities
are reported as fixed alternatives; none replaces the declared primary result.

## Full Schism replay

The same canonical six-band evidence is reused, with SHA-256
95dd63a9ebd608700bb619fae07d9fd8c9cff7a05b7526881229ae398fb57a48.
The full-recording scope was declared before the new forecasts. This is still a
reused known recording, not an independent held-out song. No score-based alignment
or instrument labels enter the fit.

All 196 scheduled forecast origins completed; 193 remain after warming. Every
weight produces 193 unresolved mature evidence states, with no one-phase or
additional-phase forecast-gain states. This says the present band-evidence models
do not establish the required predictive gain. It says nothing about whether the
recording has rhythm, meter, or perceptually meaningful beats.

The penalty is excluded from every reported NMSE:

| Fixed structural weight | Complete causal selector | Weight-matched mean/AR/trend selector |
| --- | ---: | ---: |
| 0 | 1.232249 | 1.200672 |
| 0.25 | 1.228542 | 1.203024 |
| **1, primary** | **1.223983** | **1.219647** |
| 4 | 1.261157 | 1.260083 |

For a stable reference, the unpenalized mean/AR/trend selector has NMSE 1.200672,
and the legacy unpenalized mean/AR selector has NMSE 1.186914. Primary excess is
therefore 0.355% against its own weight-matched baseline, 1.941% against the common
three-baseline selector, and 3.123% against the legacy selector. Comparing the new
0.355% with the old 3.18% would mostly compare different baselines.

The previous complete selector scored 1.224664 on the same origins. The new
primary score is only 0.05564% lower; this does not establish a meaningful or
generalizable improvement. Exact independent comparison confirms that all 196
mean/AR forecast blocks and losses and all 193 archived mature legacy choices
are unchanged, with maximum difference zero.

The observed primary error difference can be decomposed without changing data:
adding trend to the unpenalized baseline selector adds 0.013757 NMSE; applying
lambda=1 to baseline choice adds 0.018976; allowing waveform choices adds another
0.004335. Their sum is the complete selector's excess over the legacy reference.
This is a comparison of observed policies, not a causal or population-level
decomposition.

Primary mature selections are AR 100, mean 16, trend 64, shared quadratic/static
10, shared quadratic/affine 1, and separate cubic/static 2. Every fixed waveform
family also loses in aggregate to the causal baselines. Stronger regularization
mostly suppresses waveform choices, yet the lambda=4 complete loss is 6.26% above
the legacy reference because the penalty also changes baseline choice. The
reproducibility bundle contains the cumulative error plot and issued-family
timeline, with all three baseline conventions displayed together.

## Verification and reproducibility

The frozen verification suite passes all 40 checks: ten fixture checks, 26 model
and causal-invariance checks, and four runner/provenance checks. The independent
adequacy diagnostic performs 432 training-only noiseless coefficient
reconstructions across development and fresh seeds. Maximum future absolute error
is 5.59e-13; this verifies the declared mechanics constructions, not the ability
of finite search to recover their true controls from noisy observations.

A separate auditor imports neither the estimator nor fixture modules. Across
all 65 experiments it verifies 1,348 origins, independently reconstructs 14,027
waveform forecast blocks and 4,044 baseline blocks, checks 11,688 ablation blocks,
and re-solves linear coefficients/effective degrees of freedom at 75,844 saved
inner aliases. The nonlinear controls are held at their saved values; the audit
does not rerun nonlinear optimization or prove global optimality. Maximum absolute
waveform-NMSE discrepancy is 1.31e-13; baseline-NMSE discrepancy is 3.76e-13.
The maximum represented harmonic is 20 Hz. All audit checks pass without changing
tolerances or suppressing failures.

An independent input/provenance check verifies all 64 synthetic archives, exact
source/configuration hashes, the schedule, all four policies, finite serialization,
and unchanged input arrays. In all four seeds, the common cubic and commensurate
narrative-duplicate controls produce byte-identical observations and exactly equal
complete replay dictionaries. The native legacy comparator additionally passes
four constructed checks, including detection of one-ULP forecast/loss changes;
these are later diagnostic checks, separate from the frozen forty.

A reporting-only portability correction allows absent development source snapshots
to be verified against `--source-directory`. Present snapshots are still checked
and cannot be overridden by fallback sources. Six focused reporting checks pass,
and strict summarization of a layout without the snapshots reproduces every
numerical result exactly. Regeneration changes only source-verification provenance
and PDF metadata/hashes; all PNG bytes remain identical. The previous reporting
outputs are retained separately from the final deliverable.

The frozen protocol SHA-256 is
`dc1c05e343355efd6d094bc05452277554cdebe8115a399da7bc07ed5579bdb9`.
The combined audit receipt SHA-256 is
`9c5d823c84ce46316d56e4095872fc91c9d43427ecbb006bc43bee2027ff73b8`.
The complete numerical summary in the bundle has SHA-256
`efa2c84efa42fa8cad34e0fe15662d4ca8e43d509923884f2b17362b7ca976ef`.

### Reproduction

The companion `nonlinear-clock-model-research.zip` contains final development,
held-out, and native input arrays, full fitted parameters/forecasts, run indexes,
frozen protocol, independent receipts, summary, and PNG/PDF figures. It excludes
the original audio, supplied transcriptions, and source-code copies. Its manifest
pins the repository commit containing the executable sources and this report.
Use that commit with Python 3.12, NumPy 2.3.5, SciPy 1.17.0, and Matplotlib 3.10.8.
Original JSON path strings are provenance; the archive README maps them to its
portable directory layout.

From the pinned repository root, after unpacking the archive as
`nonlinear-clock-model-research` alongside the repository:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m unittest discover -s formal/checks -p 'test_nonlinear_rhythm_*.py'
python formal/checks/verify_nonlinear_fixture_adequacy.py \
  --seed 43 --seed 401 --seed 503 --seed 607 \
  --output ../nonlinear-adequacy-recheck.json
python formal/checks/verify_nonlinear_rhythm_artifacts.py \
  --run-directory ../nonlinear-clock-model-research/development-v3 \
  --source-directory formal/checks \
  --output ../nonlinear-development-reaudit.json
python formal/checks/verify_nonlinear_rhythm_artifacts.py \
  --run-directory ../nonlinear-clock-model-research/heldout-401 \
  --run-directory ../nonlinear-clock-model-research/heldout-503 \
  --run-directory ../nonlinear-clock-model-research/heldout-607 \
  --run-directory ../nonlinear-clock-model-research/native-full \
  --protocol formal/checks/nonlinear-rhythm-protocol.json \
  --source-directory formal/checks \
  --output ../nonlinear-frozen-reaudit.json
python formal/checks/summarize_nonlinear_rhythm_research.py \
  ../nonlinear-clock-model-research ../nonlinear-resummary.json \
  --protocol formal/checks/nonlinear-rhythm-protocol.json \
  --source-directory formal/checks \
  --figures ../nonlinear-refigures
python formal/checks/compact_nonlinear_rhythm_summary.py \
  ../nonlinear-resummary.json ../nonlinear-aggregate-resummary.json
```

To rerun nonlinear fitting rather than audit saved fits, use new output
directories. For example:

```bash
python formal/checks/run_nonlinear_rhythm_research.py \
  --seed 401 --protocol formal/checks/nonlinear-rhythm-protocol.json \
  --output-directory ../nonlinear-refit/heldout-401
python formal/checks/run_nonlinear_rhythm_research.py \
  --native-evidence ../nonlinear-clock-model-research/native-input/schism-band-evidence.npz \
  --full-native --protocol formal/checks/nonlinear-rhythm-protocol.json \
  --output-directory ../nonlinear-refit/native-full
```

Repeat the synthetic command with seeds 503 and 607. Development seed 43 is run
without `--protocol`, retaining its development label. Refitting may vary at
floating-point optimizer boundaries across numerical-library builds; saved
outputs and the independent mathematical audit remain the exact recorded result.

No production persistence, canonical feature schema, Rust runtime behavior,
training input, or Lean theorem is changed. See the protocol, numerical summary,
saved forecasts and independent receipts for the exact tested boundary.

## Remaining boundary

Adequate shared nonlinear timing removes a specific source of false advantage
for separate timing, and matched waveform variation explains much of the gain
under changing mixtures. Neither observation resolves the phase/coefficient
gauge, finite-data ratio aliases, or the physical meaning of a recovered clock.
The supplied score and MIDI remain useful corroboration, with their uncertainty
preserved, rather than ground-truth annotations.

The next comparison should define the intended observable before adding more
persistence or polynomial order. Predicting a band-evidence waveform, predicting
future transient timing, and identifying a metrically meaningful latent clock
are different targets. A concrete research candidate is to hold the timing
dictionary and causal protocol fixed while comparing the present waveform loss
with transient-event prediction that explicitly permits missing and extraneous
events. Its benefit is a hypothesis to test, not a result of this increment.
Any eventual validity threshold also needs calibration on additional synthetic
observation failures and independent recordings, with equivalence/abstention
explicitly preserved. The current results justify no runtime persistence change.
