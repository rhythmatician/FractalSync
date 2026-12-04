# Native rhythmic-source characterization

This experiment evaluates the existing `project-rhythm/1` source against
controlled PCM, following the native source integration in #326. It measures
selection and timing behavior without retuning the detector, changing its
confidence threshold after seeing results, or introducing a beat label.

The baseline tracks steady controlled rates well after startup, but it retains
normalized modulation throughout a four-second zero-PCM gap and adapts poorly
to changing rates. These are measured limitations of the current source, not
failures of the benchmark's scoring tests. The next production increment should
address evidence freshness and rate transitions against this preserved capture.

The [complete summary](data/326-native-rhythm-summary.json) records every case,
window, selector, recovery event, source hash and PCM hash. The
[Rust runner](../../runtime-core/examples/native_rhythm_evaluation.rs) owns
stimulus generation and execution; its
[scoring helper](../../runtime-core/examples/support/native_rhythm_metrics.rs)
owns the diagnostic metrics.

![Native rhythmic-source baseline](figures/326-native-rhythm-baseline.png)

[Vector figure](figures/326-native-rhythm-baseline.svg). Panel A includes startup
and uses the entire 36-second source. The tables below name their own scoring
intervals. Frequency lines contain gaps wherever the selector abstains.

## Frozen protocol

The source is the actual canonical `AnalysisTimebase` →
`CanonicalAnalysisObservables` → `CausalRhythmSource` pipeline. CycleBank uses
its default configuration. Every full canonical hop is consumed. Persistent
selectors and reconstruction settings are recorded with each scenario, along
with implementation versions and the generated PCM identity.

The synthetic suite contains stationary amplitude modulation, two simultaneous
rates with narrow and broad selectors, an interruption and return, a
phase-continuous rate step, a smooth chirp, an unmodulated carrier and silence.
These signals provide known component frequencies and envelope phases; they
are diagnostic controls, not a sample of musical performances.

The fixture runner receives every produced canonical hop. Coverage counts those
observation opportunities in each declared segment; the scoring helper does not
manufacture missing records to estimate host packet loss.
Selected, missing, ambiguous and invalid outcomes remain separate. Frequency
error is scored only when exactly one active known component lies in the
persisted selector. Bad selected estimates remain in that error calculation.
When two truth components are eligible, the report retains the ambiguity and
does not nominate whichever component happens to make the estimate look best.

## Phase convention and calibration

Canonical temporal evidence uses compressed positive rises of six disjoint-band
RMS amplitudes: positive differencing precedes compression. Its mode phase has a different
convention from the input AM-envelope phase. The existing
[evidence-fidelity investigation](348-cycle-evidence-fidelity.md) documents
frequency-dependent phase offsets from the front end and the signed hop
difference. A phase lead in this representation is not evidence of prediction.

The report retains the raw wrapped difference to AM phase as a descriptive
measurement. A separate prefix-referenced score fits one circular offset from
observations in [6,12) seconds that have also arrived before 12 seconds. All
eligible observations have equal weight. The calibration count, circular
resultant and number of contributing identities are retained. Degenerate
calibration is unavailable rather than an invented zero correction.

That offset is then frozen. Held-out step, chirp and recovery intervals never
refit it, and tracker identity changes do not receive fresh offsets. The
resulting score includes any frequency-dependent change in the front end's
phase convention. It must not be interpreted as isolated CycleBank estimator
error, beat-onset accuracy, or total delivery latency.

## Delivery, interruption and recovery

The main suite uses the prepared source's explicit reference availability
schedule. Observation time and availability time are both retained. A
separate host may deliver the same observations later, in which case execution
can only respond after that later delivery.

Recovery requires consecutive canonical observations with selected frequency
within 5% of the unique active truth for at least 0.5 seconds. The report records
the run start and the availability of the confirming observation separately.
Pre-change observations delivered after a change do not count as recovery.
Missing or ambiguous selections interrupt the run. An unfinished run is
censored, not assigned the end of the recording as a successful recovery.
Incorrect frequencies and skipped canonical hops also interrupt the run;
identity changes alone do not. Identity changes are counted separately. A
confirmation establishes the first qualifying half-second run, not permanent
recovery for the remainder of a source.

During the known zero-PCM interval, selected occupancy is measured over
delivery-held intervals. This measures residual-history persistence: a causal
estimator can still have a supported filter response after its physical input
stops. The evidence state and the C³ execution release must be interpreted
separately.

## Measured baseline

All seven inputs contain 1,728,000 mono float32 samples at 48 kHz. Analysis uses
4,096 FFT samples and 1,024-sample hops, yielding 1,687 complete observations per
36-second input. The three dual-rate selectors consume identical canonical
frames. The low/narrow interval is 1.5–2.5 Hz, high is 2.5–3.5 Hz, and broad is
1.5–3.5 Hz; all retain the default minimum confidence of 0.2. The native source
uses its default four-pole reconstruction, with each pole's time constant equal
to one quarter hop. Exact settings and the default CycleBank configuration are
in the [capture](data/326-native-rhythm-summary.json).

### Steady intervals and held-out scores

The following table uses `[12,36)` seconds, after the frozen calibration prefix.
Frequency and phase errors include every selected estimate with unique eligible
fixture truth, including inaccurate selections. They are conditional errors;
coverage reports the abstentions separately. The interruption's error rows omit
its gap because that interval has no active modulation truth.

| Case | Selected / 1,125 observations | Frequency RMSE, Hz | Frozen-prefix phase RMSE, rad |
|---|---:|---:|---:|
| Stationary 2 Hz | 1,118 | 0.001894 | 0.005079 |
| Simultaneous rates, 2 Hz selector | 1,125 | 0.001897 | 0.005689 |
| Simultaneous rates, 3 Hz selector | 1,125 | 0.002337 | 0.005692 |
| Simultaneous rates, broad selector | 0, all ambiguous | Unavailable | Unavailable |
| Interrupted 2 Hz | 1,093 | 0.005200 | 0.166412 |
| 2→2.7 Hz step | 646 | 0.406746 | 1.129839 |
| 2→3 Hz smooth ramp | 1,087 | 0.134341 | 0.792915 |
| Unmodulated carrier | 0 | No active modulation truth | Unavailable |
| Silence | 0 | No active modulation truth | Unavailable |

The stationary 2 Hz raw AM-phase RMSE is 0.904293 rad. Its small frozen-prefix
residual is therefore a statement about consistency after the declared
convention calibration, not absolute alignment to envelope maxima or beats.
The fitted offset is 0.908086 rad. The 3 Hz component in the dual-rate fixture
has a fitted offset of 0.573116 rad, a difference of approximately −0.335 rad.
Both target components use the 1,500 Hz carrier, but the dual fixture also
contains the 220 Hz component. This cross-fixture difference is not an isolated
frequency-response measurement. The front end's known frequency-dependent
convention matters when interpreting the ramp's phase error; it does not
explain away its measured frequency lag.

The broad dual-rate case deliberately has no chosen truth component. Its
1,125 held-out ambiguous outcomes agree with the selector's requirement for
exactly one eligible observed mode. Promoting the strongest of these two modes
would change the persisted selection policy.

### Four-second interruption

PCM is exactly zero on `[16,20)` seconds. The selected state occupies the full
four seconds in delivery time and remains Tracking on all 188 gap observations.
All six canonical directional-rise inputs are exactly zero on 185 of those
observations, starting at 16.064 seconds. Nevertheless, the retained mode ends
the gap with confidence approximately 0.838, and the executed normalized scalar
spans approximately 0.006–0.994 within the gap.

This is continuing modulation driven by retained filter/ridge response. It is
not merely a release tail of the four-pole reconstruction after evidence loss:
the selector never reports loss during the gap. The separate half-second
Missing-state criterion is therefore unconfirmed. The post-resumption frequency
run confirms at 20.522708 seconds, but calling that a fresh reacquisition would
misdescribe the uninterrupted selection.

### Abrupt and gradual rate changes

| Scoring interval | Selected | Within 5% of unique true frequency | Selected-only frequency error |
|---|---:|---:|---|
| Step, `[18,36)` s | 368 / 844 | 149 / 844, 17.65% | RMSE 0.538907 Hz; mean −0.415798 Hz |
| Ramp, `[12,30)` s | 841 / 844 | 337 / 844, 39.93% | RMSE 0.152553 Hz; mean −0.137211 Hz |
| Final 3 Hz, `[30,36)` s | 246 / 281 | 246 / 281, 87.54% | RMSE 0.013608 Hz; mean −0.009188 Hz |

After the step at 18 seconds, a currently observed candidate within 5% of
2.7 Hz first appears at observation time 23.189333 seconds. Such a candidate
remains present for all subsequent 601 ticks. Yet 452 of those ticks are
ambiguous because another mode remains eligible; only 149 are selected.
At 24 seconds, for example, the new mode is approximately 2.695 Hz with strength
0.259 and confidence 0.944, while the old mode is approximately 1.985 Hz with
strength 0.050 and confidence 0.816. These diagnostic strengths have no existing
role in the persisted selector and are not calibrated acoustic probabilities.

The first confirmed half-second run of correct selections ends at reference
delivery time 33.472042 seconds, **15.472042 seconds after the rate step**. Its
observation run begins at 32.960 seconds. Ambiguity returns later, so this is
neither permanent recovery nor a measure of detector acquisition alone. It
combines the time needed to reveal the new rate with the selector's continuing
inability to distinguish residual old evidence from a second current rhythm.

The ramp maintains 99.64% selected coverage during its changing-frequency
interval, but only 39.93% of all observations meet the 5% frequency criterion.
High coverage does not establish faithful rate tracking. The final phase
residual also includes a changed directional-rise phase convention: its circular
mean is about −0.388 rad, while the difference between the stationary 2 Hz fixture
and the 3 Hz component in the dual-rate fixture is about −0.335 rad. This is a
diagnostic comparison, not an estimated correction for the ramp. No post-hoc
refit is applied to the frozen score.

### Controls and startup

The unmodulated carrier produces 104 selected observations between approximately
3.307 and 5.504 seconds, despite having no AM truth. Over those selected hops,
the median sum of squared rise-channel values is 1.28 × 10⁻²⁶ and the maximum
is 1.07 × 10⁻²⁴. It produces no selections after 6 seconds. Full silence
produces no selected observations at any time. Reporting only held-out coverage
would conceal the unmodulated tone's startup behavior, which is why the overview
also includes full-duration coverage.

These controlled absence results identify unsupported selections under specified
inputs. They do not estimate a false-positive probability for arbitrary music.

## Reproduction and verification

The Rust example writes a compact summary and optional per-hop traces. The
plotter only presents those Rust-emitted measurements; it does not reconstruct
phase, select a mode or fit a calibration independently. Full traces are
regenerable outputs rather than a second checked-in evidence authority.

From the repository root:

```sh
cargo test --locked --release -p runtime_core --test native_rhythm_metrics --example native_rhythm_evaluation
cargo run --locked --release -p runtime_core --example native_rhythm_evaluation -- --output target/native-rhythm-summary.json --trace target/native-rhythm-trace.jsonl
.venv/bin/python scripts/plot_native_rhythm_evaluation.py target/native-rhythm-summary.json target/native-rhythm-trace.jsonl docs/research/figures/326-native-rhythm-baseline
```

The plot command requires Matplotlib in the project's virtual environment. The
compact checked-in summary preserves the native JSON values; the roughly 32.6 MB
trace is regenerated on demand. The report embeds generator definitions, PCM
SHA-256 identities, source hashes, `Cargo.lock` hash, analysis settings and all
selectors. Small floating-point changes across toolchains are possible; the
numeric capture is evidence, not a cross-platform bitwise golden.

The scoring contracts check circular phase wrapping, frozen equal-weight
calibration, delivery deadlines, explicit abstention accounting, unknown versus
absent truth, delivery occupancy and sustained recovery. Fixture contracts
check phase continuity and instantaneous frequency. CI executes the benchmark
and uploads its compact summary, but does not treat the current tracking
weaknesses as passed musical-performance acceptance criteria.

File-input mode accepts decoded native-rate mono float32 PCM and reports
diagnostics without fabricating ground truth. The repository's short generated
tone fixtures do not supply meaningful real-music evidence. A representative
recording and a declared evaluation target are still needed for that stage.

For an already decoded mono little-endian float32 input, preserve its native
sample rate explicitly:

```sh
cargo run --locked --release -p runtime_core --example native_rhythm_evaluation -- --pcm-f32le recording.f32 --rate 44100 --min-hz 1.5 --max-hz 2.5 --output target/recording-rhythm-summary.json --trace target/recording-rhythm-trace.jsonl
```

File mode leaves truth null, supplies no recovery markers and reports no
invented accuracy or phase calibration. Silence in a known fixture instead
uses an empty truth array. Frequency truth outside the selector also remains
distinct from known absence of modulation.

## Next implementation boundary

1. Define causal evidence support/freshness separately from ridge confidence
   and reconstruction state. Evaluate how it responds to silence, weak but
   genuine modulation and numerical residuals; this capture must remain the
   baseline. Changing the displayed scalar alone cannot repair evidence status.
2. Compare rate-transition policies against both changing-rate cases and the
   simultaneous-rhythm control. Residual old modes should not obstruct a new
   rate indefinitely, while two supported concurrent rhythms must retain
   ambiguity under a broad selector. A strongest-mode fallback would require
   an explicit new semantic policy and its own evaluation.
3. Characterize phase convention over frequency before treating a ramp's
   prefix-referenced phase error as isolated estimator error. Retain frequency,
   phase, selected coverage and delivery timing as separate measurements.
4. After controlled improvements, evaluate representative musical passages
   against a declared task, such as useful modulation or annotated event timing.
   Live capture and a bounded callback consumer remain separate host work.

The [nonlinear-alias experiment](109-nonlinear-alias-characterization.md) supplies
a parallel acceptance boundary for the future auditory bank. It does not change
the canonical evidence used by this rhythmic-source baseline.
