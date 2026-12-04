# Musical perception implementation sequence

This records the first implementation increments from the eight-part perception
roadmap. It distinguishes implemented experimental mechanisms from remaining
auditory, authoring and learned-model evidence. Broad issues remain open.

| Roadmap item | Current increment | Next acceptance boundary |
| --- | --- | --- |
| 1. Generalized ERB-spaced multirate bank, #109 | Parallel modulation children in analytic-bank/2; explicit bounded ERB center layout | Measured kernels, envelope/nonlinear alias budget, expanded-bank cost and real-audio diagnostics |
| 2. Provider-independent observables, #299 | Typed records, canonical RMS/CycleBank adapter, semantic temporal selector, prepared rhythmic source and native consumer | Additional host bindings and useful source families, with preserved provenance and actual delivery clocks |
| 3. Modulation and phase-harmonic relationships, #109/#252 | Carrier restoration and bounded causal normalized complex moments | Support/calibration, broader controlled spectra and empirical perceptual/downstream value |
| 4. Rhythmic sources in native choreography, #326 | Native v7 source, persistent selector/projection, causal C³ reconstruction, source/route diagnostics and editor controls; save/reopen and seek/export parity | Real-music selection usefulness and live capture; prepared/streamed equivalence currently uses identical declared availability |
| 5. Forecasting with improved evidence, #343 | Existing baseline untouched | Repeat with canonical v4 evidence and controlled analytic-bank alternatives; measure event prediction and abstention |
| 6. Adaptive Ramanujan decomposition, #339 | No new decomposition in this increment | Compare phase-preserving primitive-period features against ordinary complex Fourier alternatives on identical support |
| 7. Multi-performance composition corpus, #301 | No corpus assembled by these code changes | Record provenance and performance-level splits; multiple performances of one composition before a broader setlist |
| 8. Causal learned score following, #301/#300 | No follower trained or promoted | Causal alignment baseline, held-out performance evaluation, uncertainty and recovery, then shadow execution |

## Immediate next implementation

Exercise the native rhythmic source on controlled mixtures and representative
musical passages. Measure selected coverage, ambiguity, phase continuity within
observed identities, loss/recovery and the effect of the declared reconstruction
delay. Its first implementation preserves semantic criteria, confidence and
loss/reacquisition evidence; prepared and streamed evaluation agree under the
same declared delivery clock. Existing `project-rms/2` behavior and historical
v1–v6 meanings are retained. Live microphone capture and a bounded callback
consumer are separate host work.

In parallel, evaluate a useful ERB layout with actual FIR/SOS choices. Record
measured bandwidth, image/alias rejection before each decimation, phase support,
startup, latency, and allocation/CPU cost. Compare modulus and squared-envelope
choices only as explicit experimental variants. The current layout helper does
not choose these policies.

## Research decisions that still need evidence

Phase moments are measurements of the supplied sampled representation.
Harmonicity and consonance need more than low-order carrier ratios: investigate
within-band interference and cross-band partial organization separately, then
test the resulting representation on controlled and real audio. Do not erase
diffuse texture merely by keeping a sparse set of modes.

For forecasting, keep observation time, actual delivery, and forecast target
distinct. Compare improved auditory evidence using the same causal protocol
and frozen baselines. Waveform error, transient-event timing and inferred
metrical clocks are different targets. Missing and extraneous events, coverage,
and uncertainty need explicit scoring; a stable phase fit is not evidence that
the model anticipates an unseen performance.

Ramanujan coordinates are an optional representation comparison. Exact finite
subspace identities do not establish musical utility or add information beyond
an equivalent full complex Fourier representation. Preserve phase and compare
the same grid, support, degrees of freedom and held-out task.

Corpus collection can proceed while the front end develops. Split by distinct
performance, not adjacent excerpts from one recording. Include repeated,
extended, skipped and restarted passages. A causal follower should recover or
abstain under ambiguity before any show execution uses it. Armed arrangement
metadata belongs to the authored follower, never to the autonomous Player's
ambient AudioActivation tensor.

## Implementation references

- [Parallel modulation bank and migration](109-parallel-modulation-bank.md)
- [ERB center layout](109-erb-layout.md)
- [Canonical musical observables](299-musical-observables.md)
- [Carrier-aware phase-harmonic experiment](252-causal-phase-harmonic.md)
- [Native rhythmic source and causal reconstruction](326-native-rhythmic-source.md)

All deterministic behavior in these increments remains in `runtime-core` under
ADR 0001. They do not create another DSP engine, require a repository split,
freeze AudioActivation packing, or introduce a default perceptual label.
