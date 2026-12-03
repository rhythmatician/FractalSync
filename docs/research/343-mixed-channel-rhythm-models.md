# Mixed-channel rhythmic representations and their limits (#343)

## Decision

Unknown channel roles are now exercised directly: competing waveform models fit
six mixed observation channels without receiving constituent rates, source labels,
or transcription timing. A frozen benchmark distinguishes some useful predictive
representations, but it does not establish a clock-validity classifier. On the
full Schism recording the adaptive selector's mature normalized squared error is
**1.224664**, versus **1.186914** for the equally causal mean/AR selector: **3.18%
worse**. Keep the implementation offline and leave production persistence unchanged.

The most informative controlled results are:

- At 1% detuning from the constructed 3:4 relation, separate trajectories earn
  additional-phase predictive support at all 45 mature held-out decisions.
- At 8% detuning, a dense periodic template instead finds a useful approximate
  9:13 description. Departing farther from one ratio need not weaken every
  allowed periodic explanation.
- A genuinely shared cubic phase produces six additional-phase support states
  out of 45. That state cannot identify causal independence; phase, waveform,
  and finite-search limitations remain competing explanations.
- Noise-only controls remain unresolved at all 45 mature decisions. The forecast
  selector is a separate mechanism and still sometimes incurs extra loss.

The [numerical summary](../../formal/checks/mixed-rhythm-summary.json) contains
the complete matrix. The [frozen protocol](../../formal/checks/mixed-rhythm-protocol.json)
records settings, seeds, source hashes, and the state of verification before
held-out and native modeling began. This extends the
[reference audit](343-schism-midi-reference-audit.md) and the
[supplied-role waveform experiment](343-competing-clock-models.md).

## Fallible references and constructed truth

The supplied MIDI and both PDFs are fallible transcriptions. Agreement among
them is useful corroboration, not ground truth. The earlier bridge-count result
remains conditional on its motif and structural correspondence. No disagreement
with a score is automatically labeled a clock-model error here.

The new synthetic generator uses positive causal event kernels with known
constructed timing. The unequal-accent control borrows the previously observed
12-slot pattern with accents at 0, 2, 5, 7, and 9; it does not assert that this
fully describes the recorded performance. No MIDI excerpt, PDF bar position,
performance tempo, or instrument assignment enters the estimator. Synthetic
truth is read only by post-replay diagnostics.

## An exact observational equivalence

For one-periodic waveforms g_j and integer orders r_j, suppose

    x_c(t) = sum_j a_cj g_j(r_j theta(t) + alpha_j).

Define G_c(u) = sum_j a_cj g_j(r_j u + alpha_j). Then G_c is one-periodic and
x_c(t) = G_c(theta(t)) exactly. This holds for nonlinear common tempo drift too.
An exactly commensurate pair of uncoupled constant oscillators produces the same
observations as the corresponding common-clock description. A flexible periodic
accent model and a shared rational-family model therefore overlap, rather than
being mutually exclusive causal classes.

The benchmark includes two causal labels with **identical observation bytes**.
Their complete replay outputs are exactly equal in all four seeds. Classifying
those labels differently would demonstrate leakage, not successful inference.

There are further gauges. Constant phase offsets are absorbed by waveform
coefficients. If active harmonic indices share a nontrivial greatest common
divisor, the nominal slower fundamental is not observable. Free per-channel
coefficients do not identify a physical source mixing matrix. Consequently this
work compares predictive representations, not source separation, causal coupling,
or unique musical meter.

Finite observations add approximate equivalents. Two complex sinusoids separated
by delta_f have normalized inner product sin(pi*delta_f*T)/(pi*delta_f*T) over a
centered interval of duration T. Their optimal-amplitude normalized residual is
one minus the square of that expression. Nearby rates can thus remain difficult
to distinguish. The scale 1/T is a spectral-width scale, not a hard statistical
resolution limit; signal strength, covariance, and model restrictions matter.
These are conventional algebraic statements, not new Lean proofs.

## Frozen inference and scoring protocol

The observation cadence is 1024/48000 s. Twelve nominal seconds correspond to
562.5 hops, so the implementation explicitly rounds nearest with halves upward
and a 1e-8-hop floating tie allowance. It uses **563 training samples**, the last
**141** for internal validation, a **47-hop** future block (1.002667 s), and a
**94-hop** stride. Cadence comes from a fixed initial prefix; appended future
timestamps cannot change an issued fit.

Candidate spectral peaks, normalization, and starting aliases use the first
approximately nine seconds only. The following three seconds select a candidate
within each model family. That form is then refit on the complete available
history. All future predictions and the selected family exist before the future
observations are scored. Complete coefficients, means, scales, baseline forecasts,
candidate losses, and convergence flags are retained.

| Family | Representation |
| --- | --- |
| Mean | Per-channel training-window mean |
| AR | Per-channel ridge AR(12), recursively forecast without future actuals |
| Pulse | One quadratic phase, two Fourier harmonics per channel |
| Periodic | One quadratic phase, selected 14- or 36-harmonic waveform per channel |
| Shared pair | Two harmonics per constituent on one common quadratic phase; fourteen fixed coprime order alternatives through seven |
| Two phase | Two separately fitted quadratic phases, two harmonics each, mixed into every channel |

Phase in turns is f*t + f*d*t^2/2, with relative chirp d bounded by 0.025/s.
Nonlinear parameters are fitted by bounded local refinement after a finite
spectral search. Linear coefficients are profiled with ridge 0.001 per sample.
The source midpoint-rate range is 0.5–6 Hz, and the periodic/common base range
starts at 0.25 Hz. Every instantaneous modeled harmonic over training and
forecast must remain below **20 Hz**, below the temporal Nyquist rate of
23.4375 Hz. These are declared model restrictions, not inferred physiological or
musical limits.

H14 contains the shared pair's harmonic index sets, but its dense high-order
columns impose a tighter base-frequency bound in some cases. Slower H36 aliases
can sometimes represent the same waveform; discovery is not guaranteed. The
template also has more waveform parameters than the sparse pair. Duplicate
columns in the independent model can split coefficients and reduce their ridge
penalty, unlike a deduplicated shared basis. Forecast comparisons include these
parameterization and search effects. They are not calibrated marginal likelihoods.

Loss is mean squared prediction error after dividing each channel by its own
training-window standard deviation. Report equal-block averages on the same
origins. After three matured blocks, the causal selector chooses the family
with lowest mean loss over at most six past blocks. An otherwise identical
selector restricted to mean and AR is the baseline. The current future block
never chooses its own forecast.

### Explicit predictive evidence, with abstention

A separate descriptive rule requires at least 20% gain over the better historical
mean/AR average, and 20% gain against the smaller baseline loss separately in at
least two thirds of recent blocks. It also requires at least three observed base
cycles in the current complete fit. Additional-phase
support also requires at least 10% gain over the best one-phase family and
conditional contributions from both families. Each family's deletion must raise
forecast loss by at least 5% of baseline in the declared fraction of prior blocks.
The weaker contribution is taken **within each block before aggregation** and
its average must also exceed 5% of the aggregate baseline. Swapping arbitrary
family labels between fits therefore cannot manufacture support.

Exact/near-zero baseline error returns unresolved. Shared harmonic columns are
retained when deleting a family; separate phase blocks use conditional rank after
the other block is retained. Crossing chirps can remain distinct even when their
midpoint frequencies agree.

The states are warming, unresolved, one-phase forecast gain, and additional-phase
forecast gain. They do not label a clock valid. A history-based gain is not a
promise about the next block, and the model selector is not constrained to follow
the stricter evidence state.

## Controlled mixtures

There are 16 fixtures, each 48 seconds long with six unknown nonnegative mixtures
of causal two-decay pulse sources. Per-channel correlated noise has a 0.12 s
time constant. Controls include unequal accents and a dense subdivision grid,
exact commensurability, detuning, smooth and cubic common drift, changing shape
and channel mixtures, missing fundamentals, rank-one mixing, source absence,
and noise alone. They are not generated by the fitted Fourier model.

Seed 43 is development data. Seeds 101, 211, and 307 were run after freezing
the settings and mechanics tests. Each fixture/seed has 18 origins, including
15 mature origins. The following rows average the **45 mature held-out origins**
per fixture. Overlapping histories and related fixtures are not independent
statistical trials; no confidence intervals or accuracy probabilities are claimed.

| Fixture | Mean/AR selector | Periodic | Shared pair | Two phase | Complete selector |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact 3:4 | 0.909366 | 0.294682 | 0.380726 | 0.383178 | 0.294682 |
| 1% detuning | 0.914582 | 0.677034 | 0.648433 | 0.374082 | 0.374082 |
| 8% detuning | 0.924571 | 0.411718 | 0.619165 | 0.394414 | 0.401603 |
| Different changing trajectories | 0.967744 | 1.146606 | 0.851260 | 1.001153 | 0.840784 |
| Common smooth drift | 0.905603 | 0.474470 | 0.493221 | 0.472832 | 0.481682 |
| Common cubic phase | 0.931270 | 0.790675 | 0.786729 | 0.739758 | 0.742812 |
| Twelve-slot unequal accents | 0.956911 | 0.345156 | 0.604635 | 0.562552 | 0.345156 |
| Unequal accents plus dense grid | 0.926357 | 0.439628 | 0.772813 | 0.771146 | 0.439628 |
| Colored noise | 0.968595 | 1.301100 | 1.109522 | 1.172468 | 0.972861 |

The unknown mixing and roles do not prevent useful short-horizon prediction in the stationary
controls. But the different-changing-trajectories fixture remains poorly modeled:
the two-phase model is worse than the history baseline on average. This is not a
general solution for arbitrary independent timing laws.

### Detuning can reveal a different approximate ratio

The 1% control's source rates are 2.4 and 3.232 Hz. It produces additional-phase
support at all 45 mature held-out origins. The 8% control uses 2.4 and 3.456 Hz,
but produces only one additional-phase state; 44 are one-phase gain states.

All mature H36 fits in that 8% control place their largest two harmonic energies
at indices **9 and 13**, with base near **0.2663 Hz**. Those harmonics approximate
the source rates closely enough to predict well over the available windows.
The rate ratio 13/9 differs from 3.456/2.4 by only about 0.309%. This is a
different approximate relation, not continued acceptance of 3:4. The example
shows why distance from a single nominated ratio is not a monotone measure of
support for all periodic representations.

### A shared cubic trajectory can favor separate quadratic fits

Both constituents in this fixture have the same constructed common phase.
Its third derivative is 0.0012 turns/s^3, outside the quadratic fitting family.
The additional-phase rule nevertheless fires at **6/45** mature held-out origins;
37 are unresolved and two have one-phase gain. In seeds 211 and 307 the causal
selector chooses two phase at every mature origin.

This counterexample establishes that extra-trajectory support is not a causal
label. It does not isolate phase-order misspecification from waveform or
finite-search effects: fixed-time pulse kernels also change waveform shape in
phase coordinates when tempo varies. A more adequate shared-dynamics comparison
remains to be tested. The tested shape-change and channel-mixture controls
produce one-phase gain at all 45 origins each.

Missing fundamentals, rank-one mixtures, and one absent source retain their
identifiability cautions even when a periodic predictor performs well. The two
additive fixtures have nominal source rates 0.32/3.84 Hz and 0.32/11.52 Hz,
respectively. Some are outside the pair model's source bounds; their advantage
for H36 is a hierarchy/representation result, not failed recovery within the
pair's declared domain.

## Canonical Schism evidence

Recover the exact previously used #352 wheel, not a build of current source.
Its SHA-256 is 5aaec961a0bbc08b789d35bd085b92555c18333221842192387424d3d49ef021.
The supplied MP3 and decoded PCM match the preceding capture. All **18,988**
sample identities, epochs, and onset/flux/energy triples reproduce the old trace
exactly. A 20-second source prefix also verifies native source-block-size and
prefix invariance, excluding the terminal flush boundary from the latter check.

Retain six raw canonical band envelopes over [60,180), [180,360), [360,720),
[720,1440), [1440,2880), and [2880,5760) Hz. They are native FFT magnitude RSS
divided by n_fft, not probabilities or isolated instruments. The artifact also
retains the complete native feature window and chroma. No score labels, supplied
tempos, centered filtering, or offline band differentiation enters these fits.

The four frozen native contexts are targeted parts of one known recording.
They overlap and contain only six forecast origins, three mature, apiece.

| Available context | Complete selector NMSE | Causal mean/AR selector NMSE | Relative gain |
| --- | ---: | ---: | ---: |
| 20–44 s | 0.962096 | 1.234640 | +22.07% |
| 352–376 s | 1.165233 | 1.078361 | -8.06% |
| 368–392 s | 1.836494 | 1.069825 | -71.66% |
| 380–404 s | 1.182749 | 1.412470 | +16.26% |

### Exploratory full-recording extension

After inspecting those context results, extend the unchanged frozen estimator
to the full recording to ask whether the positive contexts are representative.
This scope extension is explicitly exploratory, not held-out validation. It
carries history continuously and uses its own full-recording forecast schedule,
whereas each short context restarts history.

The result has **196 origins, 193 mature**, with the last forecast ending at
404.053 s. Fixed AR averages 1.175891; the causal mean/AR selector averages
1.186914; the complete selector averages **1.224664**. Its loss is **3.18% higher**.
Every fixed waveform family is worse on aggregate: pulse 1.351195, periodic
1.489305, shared pair 1.325213, and two phase 1.400141.

The complete selector chooses AR at 135 mature origins, mean at five, periodic
at 32, pulse at seven, shared pair at 13, and two phase at one. Evidence states
are three warming, **189 unresolved, four one-phase gain, and zero additional-phase
gain**. The four one-phase states occur around 40.09–46.10 s. The last then
forecasts worse than AR, illustrating the distinction between matured evidence
and a guarantee about a new block.

This is a negative forecasting result for this frozen model and selector on this
recording. It does not show that the music lacks common or independent rhythms.
The fits assume locally fixed waveforms and quadratic phase in nonlinear mixed
band envelopes; the synthetic cubic counterexample demonstrates one concrete
way such restrictions can mislead the interpretation.

## Verification and reproducibility

Nine fixture-construction tests and seventeen model mechanics/invariance tests
pass. They cover independent augmented least-squares and finite-difference
gradient comparisons, phase recentering, source-free estimator interfaces,
harmonic deduplication, crossing chirps, physical bandwidth, unit and channel
permutations, recursive AR, exact prefix invariance, matured-history boundaries,
zero-error abstention, and independent per-block family-label permutations.

An independent auditor imports no inference modules. It reconstructs all saved
waveform forecasts directly from the coefficients and checks baseline forecasts,
causal selections, aggregates, hashes, and source provenance. It verifies **880
waveform blocks and 440 baseline blocks** across the four contexts and full
recording. Maximum normalized-loss discrepancy is 1.07e-14. The largest modeled
frequency is 14.25875 Hz, within the declared ceiling.

Optimizer non-successes are retained, not discarded or silently retried. Held-out
seeds 101/211/307 have 3/7/10 final non-success flags, respectively, and the full
recording has one. A flag may mean unsuccessful local optimization or retention
of a better initial seed. Full rank does not prove a global optimum or identifiable
sources.

A later audit found an order-dependent tie in the frozen runner's optional
posthoc nominal-rate matching. A separate correction script uses a canonical
lexicographic tie-break and rescores saved fits without refitting anything. The
original nominal-rate fields are superseded by the correction artifact. Forecasts,
model choices, and evidence states are unaffected. This report and its primary
matrix do not use the defective nominal-rate statistic. Across 2,016 scored rows,
12 assignments and maximum-relative-error values change; no 2% or 5% pass flag
changes. Four additional focused correction tests pass, bringing the current
standalone check count to **30**. The initial 26 checks preceded the frozen runs;
the four correction checks were added afterward.

The environment is Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, and optional
Matplotlib 3.10.8. Use the project environment and
`formal/checks/requirements.txt`. Set `MIXED_RESULTS` to an output directory:

```sh
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python formal/checks/test_mixed_rhythm_fixtures.py
python formal/checks/test_mixed_rhythm_models.py
python formal/checks/test_mixed_rate_rescore.py
python formal/checks/run_mixed_rhythm_research.py --seed 43 \
  --output-directory "$MIXED_RESULTS/mixed-development"
python formal/checks/run_mixed_rhythm_research.py --seed 101 \
  --output-directory "$MIXED_RESULTS/mixed-heldout-101"
python formal/checks/run_mixed_rhythm_research.py --seed 211 \
  --output-directory "$MIXED_RESULTS/mixed-heldout-211"
python formal/checks/run_mixed_rhythm_research.py --seed 307 \
  --output-directory "$MIXED_RESULTS/mixed-heldout-307"
python formal/checks/run_mixed_rhythm_research.py --native-only \
  --native-evidence "$MIXED_RESULTS/schism-band-evidence.npz" \
  --output-directory "$MIXED_RESULTS/mixed-native"
python formal/checks/audit_mixed_rhythm_recording.py \
  --native-evidence "$MIXED_RESULTS/schism-band-evidence.npz" \
  --output-directory "$MIXED_RESULTS/mixed-native-full"
python formal/checks/rescore_mixed_rhythm_rates.py \
  --run-directory "$MIXED_RESULTS/mixed-development" \
  --run-directory "$MIXED_RESULTS/mixed-heldout-101" \
  --run-directory "$MIXED_RESULTS/mixed-heldout-211" \
  --run-directory "$MIXED_RESULTS/mixed-heldout-307" \
  --output "$MIXED_RESULTS/mixed-rate-score-corrections.json"
python formal/checks/verify_mixed_rhythm_native_artifacts.py \
  --protocol formal/checks/mixed-rhythm-protocol.json \
  --evidence "$MIXED_RESULTS/schism-band-evidence.npz" \
  --results "$MIXED_RESULTS/mixed-native" --source-directory formal/checks \
  --output "$MIXED_RESULTS/mixed-native-independent-audit.json"
python formal/checks/verify_mixed_rhythm_native_artifacts.py \
  --protocol formal/checks/mixed-rhythm-protocol.json \
  --evidence "$MIXED_RESULTS/schism-band-evidence.npz" \
  --results "$MIXED_RESULTS/mixed-native-full" --source-directory formal/checks \
  --output "$MIXED_RESULTS/mixed-native-full-independent-audit.json"
python formal/checks/summarize_mixed_rhythm_research.py "$MIXED_RESULTS" \
  "$MIXED_RESULTS/mixed-rhythm-summary.json" --figures "$MIXED_RESULTS/figures"
```

The full-recording extension and independent auditor have dedicated CLIs in
`audit_mixed_rhythm_recording.py` and `verify_mixed_rhythm_native_artifacts.py`.
Use the auditor's `--source-directory formal/checks` option with the pinned
repository, so the results archive need not duplicate committed source files.
Full numerical results, native evidence, final figures, audit receipts, and the
superseded development experiment are retained separately; original audio,
PDFs, and MIDI are not bundled. No runtime/training import graph, native schema,
production persistence, or Lean theorem is changed by this increment.

## Next model boundary

The new benchmark is useful precisely because it preserves multiple explanations
and exposes failures. Further work should compare adequate shared nonlinear phase
dynamics with separate trajectories before attributing gain to independence,
make waveform/mixture changes explicit, and test selection under transitions
against the same causal history baseline. Complexity and alternate metrical
scales need explicit treatment: a dense periodic template can explain an apparent
detuning through another ratio.

Any later clock-validity claim will need evidence beyond a scalar forecasting
win, including a defined phase/role convention and calibrated uncertainty under
model misspecification. No persistence increase or production adoption follows
from these results.
