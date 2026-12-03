# CycleBank evidence fidelity (#348)

Status: PR #356 implements the directional positive-rise correction described below. Final native execution passed the unchanged #352 controls, transfer tests and Rust suite; Python/WASM suites also passed. A serialization-sensitive golden-comparison failure is addressed in the subsequent native-fixture capture; CI on that commit remains the merge gate. The accepted #352 phase calibration is unchanged. The first two sections preserve the rejected envelope-only checkpoint for provenance.

## Original envelope-only candidate (historical)

The legacy canonical timing observation contains three compressed features: onset, flux, and broadband RMS. Onset is an exact copy of flux, and the flux feature is a mean squared spectral difference. For sinusoidal amplitude modulation, squaring the signed difference introduces a DC term and a doubled modulation frequency. Log compression can introduce further harmonics. Novelty is a useful feature, but it is not an independent copy of an amplitude clock.

The candidate preserves the legacy feature window, six patch-bay band cues, chroma, and the existing analysis/1 sample-clock contract. It constructs eight linear one-sided RMS envelopes from the same newest causal FFT, partitions every bin once (including DC and Nyquist with correct endpoint weights), folds the outer two tails into their adjacent bands in power units, and uses the existing fixed logarithmic amplitude compression. Canonical timing evidence is:

- 0–180 Hz
- 180–360 Hz
- 360–720 Hz
- 720–1440 Hz
- 1440–2880 Hz
- 2880 Hz–Nyquist

The eight intermediate amplitudes travel in cycleEnvelopes; only the six disjoint compressed groups enter CycleBank. Legacy novelty and broadband RMS are available separately. The producer and adapter are Rust-owned, with PyO3 and WASM transport updates. Older tick records without these envelopes are rejected; the timing contract advances to cycle-bank/4. Direct observe() and the #352 phase estimator are unchanged. The new bands partition FFT bin powers, not statistically independent musical sources; leakage and correlated sources remain possible. channelSupport is a heuristic fraction of contributing channels, not calibrated independent corroboration.

## Native reproduction and selection

Run the diagnostic from runtime-core:

    cargo test --release --test test_cycle_evidence_fidelity -- --nocapture

The test generates actual PCM at 48 kHz and ingests it through AnalysisTimebase. It nominates a known-frequency mode during 6–8 s (evaluation only), calibrates a phase offset over 8–12 s, then scores its fixed ID over 12–20 s (375 observations). It does not replace a lost identity. These errors are relative to a calibrated phase convention, not a measurement of zero absolute envelope delay.

The baseline native job is [144023948326](https://github.com/rhythmatician/FractalSync/actions/runs/47039497309/job/144023948326). The expanded comparison is [144030511947](https://github.com/rhythmatician/FractalSync/actions/runs/47041449981/job/144030511947), commit 67e9dcbb522c777b72685345aa961469078069fd. Its complete measured comparison is in formal/checks/cycle-evidence-fidelity-results.json. The canonical rows at that checkpoint are the rejected eight-band candidate, not the selected six-band adapter.

For 2 Hz AM, the native legacy flux amplitude at 4 Hz was 0.36446953 versus 0.00446147 at 2 Hz (81.69x). RMS's 2 Hz amplitude was 0.10101389 with phase -0.53643 rad. For 5 Hz AM, flux's 10 Hz amplitude was 0.39217142 versus 0.03041729 at 5 Hz. The 10 Hz component exceeds the existing 8 Hz timing range. Deduplicating onset and flux alone leaves the stronger false 4 Hz mode on all 375 scored ticks of the 2 Hz AM fixture.

| Fixture | Legacy 200 ms forecast RMSE (rad) | Six full-band candidate RMSE (rad) |
|---|---:|---:|
| AM 2 Hz | .039529 | .035444 |
| AM 5 Hz | .351873 | .052374 |
| Pulse 2 Hz | no retained ID | .003229 |
| Independent 2 Hz | .119333 | .034367 |
| Independent 3 Hz | no retained ID | .035902 |
| 40 Hz carrier AM | .040594 | .035335 |
| 9 kHz carrier AM | .039529 | .035441 |

All six-full candidate rows for known clocks have 375/375 direct observations. Silence produces no modes. No stronger doubled-rate ridge is present on the scored observations in the pure-AM controls; weaker extra modes remain. The existing six-band interior-only alternative misses the 9 kHz carrier; adding broadband RMS overlaps the bands and loses the 40 Hz carrier's fixed identity. The eight-band compressed alternative loses the pulse identity. All tested linear-amplitude partitions lose the fixed identity on the 2 Hz AM and tail-carrier controls; this is evidence about the existing thresholds and association, not proof that linear envelopes are intrinsically inferior. The three-full compressed partition also passes the new controls, but six groups preserve finer separation of the existing frequency bands.

The initial six-full mapping was implemented at 242c0292017817d20d2507a187b39fb0d4cd5c44. Candidate measurements above used the actual Rust bank with evaluation-only replacement observations; they are not a claim that this final production adapter has passed the full suite.

## Historical eight-band and six-band regression gates

The previous #352 known-clock PCM controls must remain intact. The rejected eight-band candidate passed coverage and five error bounds but failed the timbre/decay-change bound (phase RMSE .423976 rad vs .31 limit, forecast .425378 rad vs .32 limit); see formal/checks/cycle-evidence-fidelity-rejected-eight-pcm.json. An attack-phase convention and envelope-phase convention may differ when pulse shape changes. This is a real acceptance issue, not grounds to silently relax the test. The selected six-full candidate must be checked against the same controls.

Native chunk-boundary invariance and prefix/epoch isolation passed at the rejected-eight checkpoint. New adapter tests check power partition, legacy values, invalid envelopes and independence from legacy feature-slot mutations. The native regeneration job confirmed all unchanged golden-vector fields against generated values at the eight-band checkpoint. The new generator and Python/WASM tests are staged for actual PCM-to-timing snapshots, with different ingestion chunk sizes. The final six-band native fixture has not yet been captured into shared/golden_vectors.json; do not use the older eight-band bank output as the new golden. This is a merge blocker until the fixture and parity results are verified.

Latest selected-adapter run: https://github.com/rhythmatician/FractalSync/actions/runs/47041922882 (queued when this report was written).

Remaining evidence: complete final native and cross-runtime parity, including the unchanged #352 limits; measure absolute envelope gain and phase/delay versus ground truth, especially across changes in timbre/decay; characterize 44.1 kHz resampling and downsampling alias rejection before full acoustic-band use. No real-music trial is claimed. This does not implement the proposed full-rate multirate analytic front end, harmonic relationships, patch-bay modulation sources, spectral lock, or training objectives. No merge or issue closure until acceptance evidence is complete.


## Positive-rise correction

The actual six-envelope-only native checkpoint (242c029) passed all new #348
controls but failed two unchanged #352 controls. The rate-step identity was
direct for only 798/1501 scored ticks, with forecast RMSE 1.25566 rad;
the timbre/decay forecast RMSE was .416807 rad against the .32 bound.
Complete native records: formal/checks/cycle-evidence-fidelity-selected-six.json.
A fixed calibration of amplitude-envelope phase cannot remove a change in
the phase of the waveform caused by changing its decay. For an ideal
periodic exponentially decaying pulse with instantaneous attack and decay
time tau, the fundamental has phase -atan(omega*tau). Changing the decay
changes that phase even when attack spacing is unchanged.

Compare directional positive rise before or after compression, different
disjoint partitions, linear, root, and lead alternatives using
the same known-clock nomination, calibration and held-out scoring:
 
    cargo run --release --example cycle_clock_pcm_probe -- --evidence-ablation
    cargo test --release --test test_cycle_evidence_fidelity native_attack_and_envelope_ablation -- --ignored --nocapture

The compiled wheel from native CI run 47041922882, artifact 15688983069
(runtime_core-0.1.0-cp38-abi3-manylinux_2_35_x86_64.whl, cycle-bank/4
at 242c029), was executed locally. PCM generation and candidate observation
orchestration used NumPy/Python; all envelope extraction, ridge tracking,
mode/phase/forecast calculations used the actual Rust extension. These
are diagnostic candidate measurements via observe(), not execution of the
new canonical adapter. The envelope-only comparison reproduced the prior
native checkpoint's reported failures. Three compressed directional rise
candidates passed both original suites (six/three log-rise and six raw-rise).
The six raw-rise variant additionally retained all tested slow weak-AM
fixed identities. Selected implementation (fe6e43a):

    A_j[n] = RMS amplitude of the disjoint full-range group
    x_j[n] = L(4 max(0, A_j[n] - A_j[n-1]))
    L(a) = log(1+100a) / log(101)

One channel per group; no separate copied novelty, envelope, or broadband
votes. Preserve uncompressed envelopes for other consumers and future
texture analysis. Carry the preceding same-epoch hop in the tick; the
first tick uses its own envelope as the predecessor, hence emits zero
rather than an artificial attack. Missing previous-envelope fields and
invalid amplitudes are rejected. Gain 4 is an empirical fixed normalization
for the existing hop/estimator threshold, not a psychoacoustic constant.
No changes to direct observations, ridge tracking, or #352 calibration.

A small-signal sinusoidal rise has a first harmonic and a second harmonic.
For a half-wave rectified sinusoid before compression, the ratio of the
second harmonic to the fundamental is 4/(3*pi), versus the squared
unsigned difference having no fundamental in the ideal single-sinusoid
case. This is a useful structural distinction; the chosen nonlinear
compression and arbitrary waveforms can still create harmonics.

### Existing #352 gates, compiled-wheel candidate

All six fixed identities have 1501/1501 direct observations. Existing
phase and 200ms forecast bounds are unchanged.

| Fixture | Phase RMSE | Forecast RMSE | Forecast limit |
| --- | ---: | ---: | ---: |
| Steady | .00568744 | .00585006 | .012 |
| Frequency modulation | .78769451 | .84574689 | .90 |
| Rate step | .53928316 | .58023766 | .62 |
| Timbre/decay | .04009612 | .04022892 | .32 |
| Missing pulses | .00649237 | .00668136 | .035 |
| Accent pattern | .00894923 | .00917584 | .055 |

The FM/step results remain close to their bounds and should not be called
solved for arbitrary music. Harmonics on pulses remain real observed
structure, not necessarily false modes. In particular the pulse-only
#348 case has four scored ticks with a stronger doubled component; the
pure AM controls are the relevant false-doubling tests.

### New #348 controls, compiled-wheel candidate

| Fixture | Direct / opportunities | 200ms forecast RMSE |
| --- | ---: | ---: |
| AM 2 Hz | 375/375 | .00528342 |
| AM 5 Hz | 375/375 | .01910376 |
| Pulse 2 Hz | 375/375 | .00618465 |
| Independent 2 Hz | 375/375 | .00601378 |
| Independent 3 Hz | 375/375 | .00721461 |
| 40 Hz carrier AM | 375/375 | .00502105 |
| 9 kHz carrier AM | 375/375 | .00527143 |

Silence: zero active modes. All three pure 2 Hz AM controls have zero
scored ticks with stronger doubled-rate ridges. Weaker/spurious modes
remain; do not read the bank's mode count as a source count.

Additional weak AM (1500 Hz carrier, amplitude .2+.03*cos(2*pi*f*t),
48kHz PCM, duration max(24,10/f), score second half), first near identity
frozen for coverage, 10% frequency tolerance:

| Hz | Envelope-only fixed ID near | Six log-rise | Six raw-rise |
| ---: | ---: | ---: | ---: |
| .0625 | 193/3751 | 3678/3751 | 3751/3751 |
| .125 | 1607/1876 | 1840/1876 | 1876/1876 |
| .25 | 539/938 | 921/938 | 938/938 |
| .5 | 457/563 | 563/563 | 563/563 |
| 1 | 563/563 | 563/563 | 563/563 |
| 2 | 563/563 | 563/563 | 563/563 |

This is a weak-amplitude fixture, not a universal threshold guarantee.

## Gain, phase and resampling characterization

Native transfer test: cargo test --release --test test_cycle_evidence_transfer -- --nocapture.
The local compiled wheel was used to measure actual raw envelopes on 40
carrier/rate/sample-rate combinations, then the selected reference rise
transform was applied. For the 1500 Hz carrier, 48kHz PCM, modulation
amplitude .1 around .2, projection over 375 hops (8 seconds), the raw
broadband envelope gain is relative to .1/sqrt(2).

| Modulation Hz | Raw envelope gain | Raw phase (rad) | Raw apparent delay (ms) | Rise 2f/f magnitude |
| ---: | ---: | ---: | ---: | ---: |
| 1 | .99692167 | -.26808257 | 42.66667 | .317335 |
| 2 | .98773441 | -.53616515 | 42.66667 | .281436 |
| 5 | .92543242 | -1.34041287 | 42.66667 | .237698 |
| 8 | .81894476 | -2.14466058 | 42.66667 | .222487 |

The end-anchored RMS-normalized periodic Hann has a squared-window
centroid N/2 samples before the tick. For small AM its linearized gain is
the normalized Fourier transform of that squared window, giving the
42.667 ms delay. The finite-depth RMS calculation is nonlinear. The
directional rise has its own frequency-dependent phase convention:
relative to the original AM cosine it is +1.236742, +.904151, -.086715
and -1.083814 radians at 1, 2, 5 and 8 Hz respectively. Positive
phase is not acausal prediction or negative transport latency. No
universal phase offset turns the rise phase into the envelope phase.

Independent calculation of the inspected current linear interpolation
formula, one second integer-Hz cosine input, clamp final tap, project
output at folded frequency. This is a mathematical reference, not a
native resampler execution:

| Source rate | Tone Hz | Output line Hz | Fundamental gain | Residual RMS |
| ---: | ---: | ---: | ---: | ---: |
| 44100 | 1000 | 1000 | .998310 | .000535 |
| 44100 | 5000 | 5000 | .958420 | .013605 |
| 44100 | 10000 | 10000 | .841884 | .056633 |
| 44100 | 15000 | 15000 | .673049 | .132733 |
| 44100 | 20000 | 20000 | .482213 | .239748 |
| 96000 | 30000 | 18000 | 1.000000 | 0 |
| 96000 | 36000 | 12000 | 1.000000 | 0 |
| 96000 | 47000 | 1000 | 1.000000 | 0 |

At integer 2:1 decimation the existing interpolation samples integer
positions and provides no antialias filtering. The compiled Rust
PCM envelope measurement confirms severe high-carrier loss: the 20kHz
carrier at 2 Hz AM gives raw gain .987734 at 48kHz input, .582241 at
44.1kHz input (total broadband RMS, including interpolation image
energy, so not the same as the desired spectral-line gain). Existing
analysis/1 rate conversion is not approved for acoustic fine-structure
phase/relationships. Fix/calibrate it or analyze native-rate PCM with
bandlimited multirate processing under #109. Keep the current rhythmic
repair separately versioned; no silent resampler substitution.

## Golden and cross-runtime verification boundary

The final expected PCM fixture was obtained with the same square-wave
recipe in the Rust generator, using the compiled 242c029 Rust
extractor and direct bank, applying the exact selected rise transform
to consecutive emitted raw envelopes. All five snapshots were
transferred losslessly into shared/golden_vectors.json at f21bb1f;
unrelated golden fields are preserved. The raw compact fixture has
SHA256 ebad51037f1ed2b2b4c20728a50f4ab2a8b404cc99ca71084ef57f41b2866656.
Independent compiled wasm artifact 15689292988 from the same CI run
replayed the full 562 ticks with distinct PCM chunk boundaries
(PyO3 4096, wasm 1537). It used its own actual envelope extraction,
the same explicit diagnostic candidate formula, and actual Rust/WASM
bank. Max absolute raw envelope difference 5.56e-17, candidate input
difference 4.80e-15, mode record difference 1.40e-13, relation difference
1.11e-12. All snapshot counts/keys and IDs matched. This validates the
candidate across existing compiled bindings; it does not exercise the
new previousCycleEnvelopes wire field or final canonical adapter.

The generator and committed Python/WASM tests now exercise that wire
field, full canonical tick mapping and output snapshots directly.
Require the actual final native regeneration to match every committed
field, including cycle_tick_case, before merge; no bypass by updating
expected values after failures without investigation. Full final native
suite and binding parity still require a new build of the changed source.
No real-music or full-band phase accuracy claim.

## Native confirmation and golden regeneration follow-up

The actual canonical positive-rise implementation at 1bf10d675d347137d75e175b745648e9c1c5e62c ran in [native Rust job 144056165226](https://github.com/rhythmatician/FractalSync/actions/runs/47049093700/job/144056165226). All six unchanged #352 PCM controls passed with 1501/1501 direct observations each, including .040228923 rad 200 ms forecast RMSE on the timbre/decay control. The complete Rust test suite and the native transfer characterization passed; the Python and compiled WASM test jobs also passed. Full CI was red only at the regeneration comparison. Complete native PCM-control and transfer rows are preserved in [cycle-evidence-fidelity-final-native.json](../../formal/checks/cycle-evidence-fidelity-final-native.json).

Compared every field of the generated tick fixture with the committed reference. All 1115 numeric fields matched within the existing rel=1e-8 / abs=1e-10 tolerance; maximum absolute discrepancy 4.1147640850169864e-15. The sole serialization-sensitive failure was a relation phaseStability stored as JSON integer 0 instead of a float, compared with native 1.1102230246251565e-16. The comparator used tolerances only when the previous value had float type. The actual native generated tick fixture is now captured, preserving its numeric tokens and all unrelated golden data. The comparator applies the existing tolerance symmetrically when either operand is floating-point; integer/integer equality remains exact. No tolerance, model, estimator, or regression limit has been changed. Require final-head CI before merge.

The actual native resampler probes confirm the independent reference calculation, including 44.1 kHz to 48 kHz 20 kHz tone amplitude gain .48221284 and essentially unity-gain aliasing of 30/36/47 kHz input to 18/12/1 kHz at 96 kHz to 48 kHz conversion. This is characterization, not a repaired resampler. Also observed one extra output sample on these one-second 44.1 kHz probes; the projection uses exactly 48,000 samples. The analysis/1 resampler remains unchanged. Bandlimited rate conversion and explicit filter/phase calibration are required for #109's full-band work; do not treat the current timing repair as validation of acoustic fine-structure analysis.
