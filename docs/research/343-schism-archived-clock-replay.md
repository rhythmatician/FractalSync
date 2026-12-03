# #343: Causal clock structure on the archived Schism replay

## Scope and provenance

PR #352 is merged. Its candidate replay is a canonical CycleBank v3 recording
of the supplied Schism MP3, with 18,988 canonical onset-evidence ticks and
2,374 mode snapshots. The candidate archive is
`formal/checks/cycle-clock-music-schism.candidate.json.gz` at main commit
`416a382979f02a5da303d41047a35f4fe72d2ce6`. The archived manifest gives the
compressed SHA-256
`d9cedaa2514e2bf2e45766efc9cd595205d4b23fecafeeaa29b6bf928d7f5fb9`.
The source blob ID fetched for this study is recorded in the results JSON;
the gzip CRC and decompressed byte count were checked on extraction. The
recovered source MP3's independently measured SHA-256 was
`8dd5e6c33a76654cfafca1fb277f8a8a0f4de64ac4171d647bd58009037e181e`,
matching the #352 manifest. No audio is added to this branch.

The interrupted session's subsequent unpublished branch could not be found on
GitHub. This is a new reconstruction, not a recovery of its full-rate
measurements or its reported 23% gain. The native replay records modes only
every 8 hops (170.667 ms); the onset target and history are available at each
1024/48000 s hop. Relation identities and generalized phases at intermediate
hops are absent. Native Rust/CI builds were not run in this environment.
The committed offline JavaScript analysis functions and their synthetic
assertions were executed against the actual archived input, not merely
written speculatively. No production runtime or observation contract changes.

## Forecast protocol

Forecast the nonnegative onset-evidence amplitude at exactly 5 or 24 hops
(106.667 or 512 ms) after each archived mode snapshot. The target is not a
manually annotated beat, an onset event label or a predicted next event time.
Use the first 15 s as burn-in. All methods issue forecasts on the same origins,
falling back when unsupported. No method learns from a target until that
target has arrived. The archive's mode phase and frequency are causal
outputs of the previously verified native pipeline; this study does not
recompute them.

Baselines:
- persistence of the current onset feature and its trailing 1.5 s mean;
- an exponentially weighted ridge regression of the target on an intercept,
  trailing mean, and onset lags 0, 1, 2, 4, 8, 16, 32 hops;
- causal selection by exponentially decayed, previously resolved squared
  errors, with and without the history regression (basic and history).

Clock models:
- Eligible original mode: observed (not missing), confidence >= 0.15,
  frequency 0.5–6 Hz, continuous observed identity across archived snapshots.
- Predict a target directly using intercept and sine/cosine terms through
  harmonic order 1 or 3 of phase extrapolated to the forecast horizon.
  A second variant predicts the residual of the history baseline instead.
- Exponentially weighted normal equations (6 s half-life), ridge 0.01 times
  accumulated weight on non-intercept coefficients, small intercept
  regularizer, Cholesky solve. Clamp final nonnegative amplitude.
- Train after 24 matured observations and effective weight >=12; require a
  further 24 scored predictions and effective score weight >=12 before
  choosing a clock. Require its paired squared error to be at least 5%
  below the contemporaneous history prediction. Pick the eligible model
  with minimum paired error ratio, or combine up to three distinct mode
  identities with the history baseline using their measured advantage.
- Reset state when a mode ceases to be eligible. All decisions use only
  matured scores. These settings are explicit exploratory design choices,
  not tuned or production-ready constants.
- Randomize phase deterministically by snapshot index and identity, retaining
  frequencies, eligibility and the selection protocol as a negative control.

Synthetic tests include a slowly drifting known-phase signal with first and
third harmonics, independent noise, a constant signal and prefix invariance.
The known-clock three-harmonic forecast gives RMSE 0.004432 vs 0.060442 for the
history baseline; the scrambled counterpart never selects a clock. The
constant signal selects no clocks. Noise does occasionally trigger a
one-harmonic selection (~0.6% of scored origins); it does not support a
claim of zero false positives. The issued predictions and choices agree
exactly over 287 matched prefix origins.

## Measured single-mode results

All-song score after burn-in, in native onset-feature amplitude units:

| Method | 106.667 ms (n=2285) | 512 ms (n=2283) |
|---|---:|---:|
| Mean/persistence selector | 0.231108 | 0.238422 |
| History selector | 0.209541 | 0.221268 |
| First harmonic with fallback | 0.206718 | 0.222148 |
| Three harmonics with fallback | 0.206834 | 0.222335 |
| Ensemble with history fallback | 0.207420 | 0.221102 |
| Residual first harmonic | 0.207944 | 0.221986 |
| Residual three harmonics | 0.209178 | 0.222508 |
| Residual ensemble | 0.207778 | 0.221210 |
| Phase-scrambled first harmonic | 0.209759 | 0.221324 |

The shorter-horizon first harmonic is 10.55% lower RMSE than the basic
baseline, but only 1.35% lower than the stronger history baseline. The
three-harmonic model is very similar; phase scrambling removes the small
incremental gain. At 512 ms, the tested models offer effectively no aggregate
advantage over history. This is one recording and one deterministic phase
control, with correlated forecast errors; do not interpret these differences
as a statistical significance test.

The three-harmonic RMSE improves from 0.211147 to 0.199194 at 60–120 s
and from 0.180407 to 0.174948 at 240–300 s. In the predeclared 360–390 s
late-song window, however, it chooses no clock at the 106.667 ms horizon.
The history score is 0.136144; the one-harmonic score is 0.138231, and
the three-harmonic score equals history exactly. The one- and three-harmonic
models are no better than history on their retrospectively matched support
for either of the two identities with at least 24 mature predictions in this
window (90 and 105). Fitting additive residuals narrows that gap but does not
recover useful advantage. The 390 s to end interval is scored separately
because the falling onset evidence can dominate the errors; its strongest
simple persistence benchmark is better than the adaptive selector. These
fixed intervals are diagnostic and are not asserted to be precisely
annotated musical sections.

## Common-cycle hypothesis

If two observed oscillators satisfy f_a approximately p f_0 and f_b
approximately q f_0 for coprime positive integers p,q, then the generalized
phase q phi_a - p phi_b is constant for a coherent relation with stationary
offsets. Choose integers u,v with u p + v q = 1 and define the candidate
common phase u phi_a + v phi_b (modulo 2pi). The candidate rate is the
average of f_a/p and f_b/q. Integer coefficients make this construction
independent of the chosen wraps of each input phase. An arbitrary constant
phase offset is absorbed into the fitted harmonic coefficients. Measurement
error and time-varying offsets can still distort the candidate; this is
not proof of a physical musical common cycle.

Search reduced orders 1–8, excluding equal-order pairs; abstain if more than
one ratio meets the specified frequency residual threshold. Original
eligible modes are unchanged for the combined comparison. Derived modes
may have rate down to 0.15 Hz. Keep a candidate tied to the two original
mode identities and ratio; require eight consecutive archived observations
and generalized-phase circular variance <= 0.10 over the trailing 8–16
observations. Reset pair history when nomination disappears. These are
offline reconstructed hypotheses, **not** the exact native relation
observations. Eight archived observations span about 1.19 s; the native
relation-history setting is 32 full-rate hops. A known synthetic 3:4 pair
with wrapped offset phases yields 579 supported snapshots out of 586 and
three-harmonic forecast RMSE 0.004430 vs history 0.060442. Its pair trace
is prefix-invariant over 200 snapshots.

### Availability and gate sensitivity

| Gate | Origins with a derived pair (of 2374) | Pair nominations meeting history | Phase rejects after history | Longest accepted pair run (snapshots) | Origins with pair, 360–390 s (of 176) |
|---|---:|---:|---:|---:|---:|
| 8 snapshots, 2% ratio, variance 0.10 | 5 | 46 | 41 | 5 | 0 |
| 4 snapshots, 2%, variance 0.10 | 30 | 214 | 178 | 12 | 0 |
| 4 snapshots, 2%, variance 0.25 | 61 | 214 | 129 | 14 | 0 |
| 4 snapshots, 5%, variance 0.25 | 371 | 919 | 480 | 29 | 0 |
| Nomination only, 2%, no phase gate | 2296 | 10451 | 0 | 25 | 162 |

For the strict gate, 10,451 unambiguous nominations occur across 2,296
snapshots, but only 46 candidate-observations attain the required continuity
and five pass the phase gate. There is only one accepted identity, and
its support occurs before the 15 s evaluation burn-in. The 5% ratio gate
also creates 8,000 ambiguous pair-observations (versus 311 at 2%); this is a
reason not to indiscriminately loosen ratio tolerance. The four-snapshot
variants are diagnostic sensitivity tests, not chosen operating points.

No pair model is selected in any of these experiments. **The pair waveform
predictor has not actually been fairly tested on real music under this
protocol:** even the most permissive gate has a maximum accepted run of
29 snapshots, which cannot meet the requirement of 24 training targets
plus 24 held-out scores in a contiguous run (approximately 8.2 seconds
at this sparse cadence). Its reported errors are the fallback errors.
They cannot demonstrate that common-cycle information is useless.
Changing these counts to a native full-rate implementation without
considering elapsed time and effective independent phase coverage would
also be misleading.

## Decision and next experiment

Do not integrate this offline predictor into production or treat it as a
Ramanujan decomposition yet. The sparse data support short-horizon
single-clock predictive information beyond recent onset history, but
not the broad claim of robust hierarchical rhythmic structure. Adding
harmonics or fitting residuals does not fix the late-song problem.

The next increment should capture full-rate canonical mode **and relation
identities**, rational residuals, generalized phases, phase stability,
confidence, and actual onset evidence, with no audio stored in the
repository. Compare:

1. Strict instantaneous relation nomination versus persistent latent
   ratio/clock hypotheses. Maintain separate accumulated clock phase,
   rate/slope, evidence age, and uncertainty. Bridge short gaps only when
   the predicted relationship remains within a declared uncertainty
   bound; reset or compete when contradictory evidence appears.
2. Explicit acquisition/validation in elapsed time and phase coverage,
   rather than an arbitrary count of sparse samples. Report candidate
   dropout attribution, false locks, re-acquisition time, and conditional
   prediction performance as well as coverage. Compare against the
   unchanged strict gate and history model.
3. Use multiple musical evidence channels (onset, low, mid, high or other
   canonical features) and independently annotated repeated accents,
   timing/meter boundaries, genuine tempo changes, and ambiguous/free
   rhythm. A fixed phase-conditioned onset-amplitude predictor is only
   one proxy; it cannot establish beat accuracy or intended meter.
4. Once a common phase is genuinely supported, compare primitive-period
   subspaces retaining phase against ordinary harmonic predictors,
   including rational-period ambiguity, alternate levels, held-out
   recordings and processing deadlines. Do not tune on Schism and report
   the same song as an independent validation set.

## Reproduction

From the repository root, with Node.js (offline; no extra dependencies):

```sh
node formal/checks/check_archived_clock_forecasts.mjs > /tmp/archived-clock.json
node formal/checks/check_archived_common_clocks.mjs > /tmp/archived-common.json
```

The scripts consume the committed gzip candidate trace and run their
synthetic assertions. The first emits full original-phase forecast records;
the archived summary omits those records, which are saved separately in
`archived-clock-forecast-5hop.trace.json` and
`archived-clock-forecast-24hop.trace.json` in column form. Compare numerical
values/columns rather than raw file bytes: the stored summaries add
provenance metadata and the JSON layouts differ. Minor floating-point
differences across JS engines are possible. The single-mode summary records
the original evaluator commit; the later optional residual arguments
preserve the default path. The common-clock summary records the final
ablation evaluator commit. No new Lean result or native test/CI pass
is claimed.
