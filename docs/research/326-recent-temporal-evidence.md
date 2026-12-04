# Recent temporal evidence: measured gains and limits

## Decision

`canonical.recent-temporal-modes` is implemented as an **explicit experimental
profile**. It improves the preserved rate-step, ramp and silence controls, but
fails a fixed weaker-component control that the legacy bank resolves. It is
therefore not the editor default. New and existing sources continue to use
`canonical.temporal-modes` unless the author deliberately selects recent
evidence. Both profiles remain available for comparison on representative
music and intended visual behavior.

The recent profile uses the existing CycleBank with `q_cycles = 1`, followed
by a finite input-support test. It does not replace the bank, select the
strongest mode, change the generic exactly-one-eligible selector, or invent a
phase during missing evidence. The canonical feature pipeline, legacy bank
defaults, authored legacy routes and legacy prepared recipe remain unchanged.
Implementation and persistence are described in the
[native source contract](326-native-rhythmic-source.md).

![Controlled comparison, including the shared-carrier failure](figures/326-recent-rhythm-comparison.png)

[SVG figure](figures/326-recent-rhythm-comparison.svg).

## Preserved protocol and captures

The original seven recordings and nine selectors remain the
[preserved baseline](326-rhythm-source-characterization.md). The expanded
runner emits `native-rhythm-evaluation/2`, identifies the actual provider,
records its effective recipe, and supports a separately declared diagnostic
`--analysis-q` override. Overrides have no native prepared-source recipe
identity. They cannot be mislabeled as an authored legacy or recent source.

The scoring protocol is unchanged. Frequency correctness means within 5% of
the unique active fixture component inside the authored range. Missing and
ambiguous observations stay in the opportunity denominator. Recovery is the
delivery time confirming at least 0.5 seconds of consecutive correct
observations. It is the first qualifying run, not a promise that later loss
cannot occur. Frozen phase conventions use only the fixed [6,12) second
prefix and are not refitted after a transition.

The [capture manifest](data/326-recent-provider-capture.json) records hashes
for all compact summaries and reproducible JSONL traces, implementation
hashes, workloads and capture timing. The legacy version-2 run's complete
case reports exactly equal the historical capture, including metrics,
calibration, recovery, prepared recipes and final inspection. All PCM hashes,
source counts, windows and case configurations are unchanged. The manifest
records the only source-description differences: wording clarifying the
absence of a periodic clock for the tone and silence controls.

| Capture | Contents |
| --- | --- |
| [Legacy baseline](data/326-recent-provider-legacy-baseline.json) | Original fixtures, legacy provider, version-2 provenance |
| [Recent baseline](data/326-recent-provider-recent-baseline.json) | Same fixtures and selectors, complete recent provider |
| [Legacy support controls](data/326-recent-provider-legacy-support.json) | Fixed weak, mixed, slow and isolated-event controls |
| [Recent support controls](data/326-recent-provider-recent-support.json) | Same controls with recent qualification |
| [Raw q=1 support diagnostic](data/326-recent-provider-q1-support.json) | Same shorter-memory bank without qualification, explicitly not a native recipe |

## Finite input support

The implementation is in
[`temporal_support.rs`](../../runtime-core/src/temporal_support.rs), with
adapter policy in
[`musical_observables.rs`](../../runtime-core/src/musical_observables.rs).
CycleBank still generates and tracks the candidates. Its two recursive poles
use a per-scale time constant proportional to `q_cycles`; `q = 1` does not
truncate their histories to one cycle.

For candidate `k` at current reported frequency `f_k`, the helper requests

\[
N_k=\left\lceil\frac{3}{f_k\Delta t}\right\rceil,
\qquad \Delta t=1024/48000\ \mathrm{s}.
\]

It requires a currently observed candidate and its actual observed phase at
every hop in that window, under the same mode identity. A newly created,
interrupted or coasting identity cannot fill its missing history by projecting
the current frequency backward. This is a finite observation window covering
three periods at the current frequency, not necessarily three cycles of the
candidate's varying historical phase.

The input is the unchanged six canonical directional-rise channels. The
canonical transform computes positive differences of linear band RMS before
applying the existing gain and compression. The helper neither reconstructs
linear envelopes nor reruns that transform. For each channel it models the
window as DC plus cosine/sine pairs of the observed candidate phases:

\[
x_c(j)=\beta_{0,c}+\sum_m
\left[a_{m,c}\cos\phi_m(j)+b_{m,c}\sin\phi_m(j)\right]
+\epsilon_c(j).
\]

For target `k`, nuisance components are all other currently observed
candidates with complete phase history over `k`'s requested window. They are
included regardless of whether their own eventual support decision passes.
The helper removes the nuisance span from both the input and target pair,
then solves the residualized two-column problem. Column-normalized pivoted
modified Gram-Schmidt with reorthogonalization handles dependent nuisance
columns. A target-specific singular-value guard rejects an unidentifiable
target without rejecting every mode because two unrelated nuisance columns
are nearly dependent.

At least one channel must independently satisfy both thresholds:

\[
\sqrt{a_{k,c}^2+b_{k,c}^2}\ge2\,\texttt{weak_threshold}=0.0002,
\qquad
R^2_{\mathrm{partial},k,c}
=\frac{RSS_{-k,c}-RSS_{\mathrm{full},c}}{RSS_{-k,c}}\ge0.25.
\]

The amplitude floor is in **compressed directional-rise units**, not raw
PCM or RMS amplitude. Partial fit measures improvement conditional on the
other components; it is not the target's fraction of total signal variance.
Independent helper tests retain correctly specified components at 10:1 and
100:1 amplitude ratios. Those tests supply candidate phases explicitly and
make no claim that CycleBank detects those mixtures.

The complete recipe records the history rule, conditioning floors, minimum
residual degrees of freedom, numerical energy floor, channel policy and
bounds. The current profile allows at most eight modes and six channels.
Its configured minimum frequency requires at most 2250 history hops,
equivalent to 48 seconds; the helper rejects configurations needing more
than 4096 hops. Resets and epoch changes clear the history.

The adapter separately vetoes temporal evidence when the current canonical
RMS window is exactly zero. A fitted trailing window may still contain older
input at that instant, so diagnostics retain its actual fit result while the
published mode becomes `Missing`. The qualifier does not alter phase,
frequency, strength or confidence of a mode it admits. Its fit is an input
consistency diagnostic, not a calibrated probability or a beat label.

## Original controls: improvements and costs

Counts below come from the two baseline captures. Stationary and dual-rate
windows are [12,36) seconds with 1125 observations; step and ramp windows have
844 observations each. Selected-only errors must be read alongside coverage.

| Measurement | Legacy | Recent |
| --- | ---: | ---: |
| Stationary 2 Hz: correct / 1125 | 1118 | 1125 |
| Stationary selected frequency RMSE, Hz | 0.001894 | 0.029899 |
| Stationary frozen phase RMSE, radians | 0.005079 | 0.024018 |
| Separate-carrier 2 Hz selector: correct / 1125 | 1125 | 1125 |
| Separate-carrier 3 Hz selector: correct / 1125 | 1125 | 1125 |
| Separate-carrier broad selector: ambiguous / 1125 | 1125 | 1125 |
| Post-step correct / 844 | 149 | 795 |
| Post-step selected / 844 | 368 | 844 |
| Step frequency recovery confirmation delay after change, seconds | 15.472 | 1.563 |
| Post-step selected frequency RMSE, Hz | 0.538907 | 0.136818 |
| Ramp correct / 844 | 337 | 838 |
| Ramp selected / 844 | 841 | 844 |
| Ramp selected frequency RMSE, Hz | 0.152553 | 0.067468 |
| Selected delivery occupancy in four-second zero-PCM gap, seconds | 4.000 | 0.085375 |
| Gap selected observations / 188 | 188 | 4 |
| Frequency recovery after PCM resumes, seconds | 0.523 | 4.384 |

Shorter memory trades lower transition lag for greater stationary frequency
ripple. The recent qualifier removes extra in-range ridges in the original
separate-carrier dual control, restoring full narrow-selector coverage while
preserving broad-selector ambiguity. The
[memory comparison](326-rhythm-memory-profile.md) records all five raw-IF and
five calibrated-frequency variants, including rejected variants. No variant
was accepted only because its selected-only error improved.

The residual 0.085375 seconds in the gap is consistent with the causal
4096-sample RMS window clearing, plus the declared two-sample reference
delivery allowance. It is not an instantaneous acoustic cutoff. The executed
source begins its existing C³ release at the first `Missing` delivery,
0.085375 seconds after the cut. The first 0.5-second consecutive `Missing`
run is confirmed later, at 0.597375 seconds after the cut. Evidence status,
executed value and persistence confirmation are distinct.

After the interruption, the recent source must recover an observed identity
and enough phase history. Its 4.384-second recovery is a material cost. The
legacy 0.523-second value follows a source that never stopped selecting
through the gap, so it is not evidence of successful absence detection.

The phase metrics still include the rate-dependent convention of the
directional-rise input. Frozen prefix calibration does not turn them into
onset alignment or a recovered acoustic-envelope phase. Neither profile is
validated as a musical beat tracker by these controls.

## Fixed support controls and the promotion blocker

These controls were specified before evaluating the final support policy.
They were not retuned to produce a pass. There are seven recordings and nine
selectors: weak 2 Hz AM at overall gain 0.001; shallow 2 Hz AM with depth
0.01; a shared 1500 Hz carrier with 10:1 modulation amplitudes; slow 0.25 Hz
AM followed by a fixed silent tail; one smooth envelope pulse; one carrier
onset; and an unmodulated tone. The slow control lasts 64 seconds, with AM
active until 40 seconds. Other controls last 36 seconds. The pulse and onset
carry empty periodic truth, not an invented clock derived from their length.

| Fixed measurement | Legacy | Recent |
| --- | ---: | ---: |
| Weak 2 Hz: correct / 1125 held-out observations | 1125 | 1125 |
| Shallow 2 Hz: correct / 1125 held-out observations | 1119 | 1125 |
| Shared-carrier weaker 3 Hz: correct / 1125 | 1125 | 0 |
| Shared-carrier broad selector: ambiguous / 1125 | 1125 | 0 |
| Shared-carrier broad selector: selected / 1125 | 0 | 1125 |
| Slow 0.25 Hz: selected / 1125 observations in [16,40) | 832 | 1125 |
| Selected occupancy in fixed 24-second slow silent tail, seconds | 12.586708 | 0.085375 |
| Selected observations after the isolated pulse / 1102 | 157 | 0 |
| Selected observations after the isolated onset / 1125 | 149 | 0 |

The slow recent source is frequency-correct at all 1125 active-window
observations. Its initial frequency recovery confirmation takes 15.147
seconds. It has no eligible samples in the unchanged early phase-calibration
prefix, so phase calibration is explicitly unavailable. The protocol does
not move that prefix later to obtain a number. For the isolated events, the
complete selected counts and occupancy matter more than the first confirmed
`Missing` run: the legacy onset control confirms an early missing run but
later selects retained activity.

The shared-carrier envelope is

\[
0.4+0.1\cos(2\pi\,2t)+0.01\cos(2\pi\,3t).
\]

Both physical modulation components remain present. Legacy exposes the
weaker 3 Hz component at all 1125 held-out observations and retains ambiguity
for the broad selector. Recent publishes only the stronger 2 Hz component,
so its broad selector reports a unique mode throughout. That violates the
competition-preservation acceptance condition for promoting this profile.

The [joined diagnostic](data/326-shared-carrier-diagnosis.json) locates the
failure before the new fit threshold. Raw `q = 1` produces no current
candidate within 5% of 3 Hz at any held-out observation. It has a candidate
inside the wider authored 2.5–3.5 Hz range at only 173 observations, with
frequencies 3.19830–3.49674 Hz. All 173 are frequency-wrong and lack the
41–44 same-identity phase samples needed for qualification; they have only
1–39. They fail before amplitude, partial-fit or identifiability is evaluated.
Lowering those thresholds cannot restore the absent correct-frequency
candidate. Legacy's weak-component frequency coverage also does not imply
clean phase recovery: its frozen phase RMSE is approximately 1.651 radians.

## Compatibility, verification and cost

`RhythmSourceConfig::default()` retains the legacy source ID. Its pinned
default prepared recipe hash remains
`2a8a683b6952490f3dd1417200958318ec62f3cf5b1cee74e2909c4081147bc8`.
`RhythmSourceConfig::recent()` and the editor's explicit Evidence profile
choice opt in. The recent recipe contains the effective bank configuration
and complete support policy. Changing profile invalidates preparation, and
cache installation rejects the other profile's identity. Native v7 already
persists `source_id`, so its wire shape does not change.

Eleven independent helper contracts cover weak components, replacement of an
old rate, zero/constant input, duplicate candidates, insufficient identity
history, reset/coasting, slow modes, frequency ripple, validation and integer
sample clocks above 2^53. Three actual-PCM adapter contracts check current-RMS
veto of a still-supported historical fit, unchanged admitted mode values,
atomic rejection, reset/epoch boundaries, chunking and future-prefix
independence. The native source suites pass 23 preparation, reconstruction,
cache and project contracts. The expanded runner passes 11 fixture,
argument/provenance and actual-PCM tests. The HTTP workflow exercises explicit
profile switching and saved preview/export replay; the existing browser CI
scenario additionally exercises the profile control and Save/Open.

The [independent numerical comparison](data/326-temporal-support-parity.json)
replays the helper against an SVD reference using identical recorded phases
and inputs. Its conditioning policy differs slightly from the reference's
global singular-value cutoff; the archive records the resulting two
decisions outside the authored ranges rather than claiming bitwise identity.
The helper is bounded, but this worker/reference path is not an allocation-free
audio callback. The five full capture runs took 41.315 seconds in total on the
shared task host, excluding builds and including PCM generation, hashing,
analysis, reconstruction, scoring and approximately 239 MB of JSONL output.
Those wall times do not establish a live deadline or device throughput limit.

CI runs the helper/adapter contracts and both provider profiles on both fixed
suites. Captures record behavior, including known failures; they impose no
unearned perceptual accuracy threshold.

## Reproduction

```bash
cargo test --locked --release -p runtime_core --test temporal_support_contract --test recent_temporal_observables --test project_musical_contract --test project_rhythm --example native_rhythm_evaluation
cargo run --locked --release -p runtime_core --example native_rhythm_evaluation -- --provider legacy --output target/native-rhythm-legacy-summary.json --trace target/native-rhythm-legacy-trace.jsonl
cargo run --locked --release -p runtime_core --example native_rhythm_evaluation -- --provider recent --output target/native-rhythm-recent-summary.json --trace target/native-rhythm-recent-trace.jsonl
cargo run --locked --release -p runtime_core --example native_rhythm_evaluation -- --provider legacy --suite support --output target/native-rhythm-support-legacy-summary.json --trace target/native-rhythm-support-legacy-trace.jsonl
cargo run --locked --release -p runtime_core --example native_rhythm_evaluation -- --provider recent --suite support --output target/native-rhythm-support-recent-summary.json --trace target/native-rhythm-support-recent-trace.jsonl
cargo run --locked --release -p runtime_core --example native_rhythm_evaluation -- --provider legacy --analysis-q 1 --suite support --output target/native-rhythm-support-raw-q1-summary.json --trace target/native-rhythm-support-raw-q1-trace.jsonl
.venv/bin/python scripts/plot_recent_rhythm_comparison.py target/native-rhythm-legacy-summary.json target/native-rhythm-legacy-trace.jsonl target/native-rhythm-recent-summary.json target/native-rhythm-recent-trace.jsonl docs/research/figures/326-recent-rhythm-comparison --support-legacy target/native-rhythm-support-legacy-summary.json --support-recent target/native-rhythm-support-recent-summary.json
```

The existing overview plotter accepts both historical version-1 and current
version-2 baseline-suite reports. Plotting consumes Rust measurements and
does not run another estimator or refit phase.

## Next acceptance boundary

Choose representative passages with declared intended behavior: which
audible layer should drive motion, whether competing layers should remain
separate, what should happen across silence and tempo changes, and how much
delay is acceptable for that action. Reuse those passages to compare the
two explicit profiles. External PCM has unknown phase/frequency truth unless
we supply independent annotations; visual preference should not be relabeled
as detector accuracy.

Further detector work must resolve or explicitly expose the responsiveness
versus weak-component-resolution tradeoff and reduce reacquisition delay
without admitting retained activity. The fixed shared-carrier control stays
in that evaluation. These changes do not implement harmonic consonance,
forecasting, score following or a learned musical interpretation.
