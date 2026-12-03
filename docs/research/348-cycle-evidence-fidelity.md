# CycleBank evidence fidelity (#348)

Status: draft production candidate in PR #356. The accepted phase-calibration correction from #352 is not modified by this work.

## Mechanism and implementation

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

The selected six-full mapping is implemented at 242c0292017817d20d2507a187b39fb0d4cd5c44. Candidate measurements above used the actual Rust bank with evaluation-only replacement observations; they are not a claim that this final production adapter has passed the full suite.

## Regression and acceptance gates

The previous #352 known-clock PCM controls must remain intact. The rejected eight-band candidate passed coverage and five error bounds but failed the timbre/decay-change bound (phase RMSE .423976 rad vs .31 limit, forecast .425378 rad vs .32 limit); see formal/checks/cycle-evidence-fidelity-rejected-eight-pcm.json. An attack-phase convention and envelope-phase convention may differ when pulse shape changes. This is a real acceptance issue, not grounds to silently relax the test. The selected six-full candidate must be checked against the same controls.

Native chunk-boundary invariance and prefix/epoch isolation passed at the rejected-eight checkpoint. New adapter tests check power partition, legacy values, invalid envelopes and independence from legacy feature-slot mutations. The native regeneration job confirmed all unchanged golden-vector fields against generated values at the eight-band checkpoint. The new generator and Python/WASM tests are staged for actual PCM-to-timing snapshots, with different ingestion chunk sizes. The final six-band native fixture has not yet been captured into shared/golden_vectors.json; do not use the older eight-band bank output as the new golden. This is a merge blocker until the fixture and parity results are verified.

Latest selected-adapter run: https://github.com/rhythmatician/FractalSync/actions/runs/47041922882 (queued when this report was written).

Remaining evidence: complete final native and cross-runtime parity, including the unchanged #352 limits; measure absolute envelope gain and phase/delay versus ground truth, especially across changes in timbre/decay; characterize 44.1 kHz resampling and downsampling alias rejection before full acoustic-band use. No real-music trial is claimed. This does not implement the proposed full-rate multirate analytic front end, harmonic relationships, patch-bay modulation sources, spectral lock, or training objectives. No merge or issue closure until acceptance evidence is complete.
