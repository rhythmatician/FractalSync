# Retunable historical Lateralus crossover preview

This is connected to the local choreography editor preview, not the Player or training pipeline. The approved recorded score and its original RMS data remain unchanged.

## Fixed-cutoff parity

`runtime-core/src/historical_crossover.rs` reconstructs the three historical `scripts/lateralus/bands.py` third-order Butterworth bandpasses: 28–180 Hz, 180–1600 Hz, and 1600–5700 Hz (the final upper edge is limited to 0.48 × sample rate). It retains a separate six-pole, second-order-section state for each band, computes 45 ms causal moving RMS, and can implement the original 96th-percentile normalization and 1.5 cap. Its 60 Hz consumer must read `current_rms()` **before** processing the PCM sample at each rounded audio-frame index: that matches the historical cumulative-energy timing, including zero at the first frame.

Six Rust tests compare impulse and multitone samples/RMS with SciPy, test the historical percentile rule, reject invalid cutoffs without consuming state, verify that a moving crossover changes real audio-band energy, and exercise filter changes around pole-pair transitions. On the first 60 seconds of the supplied studio master at 48 kHz, `scripts/lateralus/check_historical_crossover.py` compared 3,600 60 Hz RMS frames to the original SciPy filter and found maximum absolute raw RMS errors below `3.6e-13` per band. A full-song comparison of all 33,856 frames found maximum raw RMS errors of `2.19e-6`, `4.46e-7`, and `1.80e-7`; normalized values differed from the saved five-decimal bands by at most `8.14e-6`, `5.69e-6`, and `5.81e-6`. These small long-run differences mean the reanalysis is not bit-identical to the saved bands. This is evidence for numerical proximity on that audio, not proof of parity for all inputs.

To repeat without committing audio:

```powershell
.venv\Scripts\python.exe scripts/lateralus/check_historical_crossover.py $audio --seconds 60
cargo test -p runtime_core --test historical_crossover
# Optional full-track comparison against the existing normalized evidence:
.venv\Scripts\python.exe scripts/lateralus/check_historical_crossover.py $audio --seconds 600 --bands $bands
```

## Automated crossover behavior

The processor accepts low/high Hz targets for **each PCM sample**. It smooths each target in logarithmic frequency over 50 ms and refreshes bandpass coefficients every 32 samples while retaining section and RMS state. It matches new pole pairs to existing sections to avoid exchanging live filter states at real/complex pole transitions. The filters are genuine third-order Butterworth at every coefficient refresh, but the time-varying procedure is new: no historical dynamic-crossover behavior exists to match. Finite tests cannot prove smooth, artifact-free behavior for every automation curve; test the actual rendered result.

The three bands are independently filtered historical bandpasses, not complementary bands that sum exactly to input. First-order complementary filters would produce different values and are not interchangeable with this historical processor.

## Preview contract and limitations

1. Bind a decoded, time-aligned mono PCM source and its sample rate/hash to the score and the RMS evidence. Derive mono exactly as the existing extractor does (`float32` audio, mean of channels); MP3 decoder priming and sample-count differences must be detected. Decode PCM locally; do not commit the track. Verify the generated default 60 Hz analysis against the referenced bands within a declared `1e-5` normalized tolerance (the observed full-song maximum was approximately `8.14e-6`) before using it as an alternate source.
2. Compute a **default-cutoff pass** over the whole source once. From its 60 Hz raw RMS frames calculate each 96th percentile and clamp each denominator to at least `1e-8`, exactly like `bands.py`. Retain these three fixed reference normalizers for the whole performance. This calibration is an offline, whole-track operation and is not a causal live-analysis claim.
3. Add two actual control lanes in Hz, with documented initial values 180 and 1600. Evaluate them on a common timebase, interpolate targets to the PCM sample clock, and enforce `28 < low < high < min(5700, 0.48 × sample_rate)` throughout. Evaluate the whole song from a known initial state after a seek, or cache checkpoints that include **all** filter, target-smoothing, and RMS-window state. Otherwise a seek can change the sound-derived values.
4. When thresholds are edited, run a **second pass** on the same PCM with the automated targets and fixed normalizers from step 2. At each original 60 Hz tick normalize `new_raw / baseline_normalizer` and clip to `[0, 1.5]`. The default pass must reproduce the supplied original RMS stream within the declared numerical tolerance before the edited stream is considered valid; continue to use the original saved bands for the reference branch.
5. Each editable historical recovered route needs **both** streams. Smooth each stream independently with the route's original 60 Hz smoothing, then replace only the verified original contribution:

   ```text
   adjustment = window * (new_gain * (new_smoothed - center)
                       - reference_gain * (original_smoothed - center))
   edited = recorded_reference + adjustment
   ```

   `(new_gain - reference_gain) * new_smoothed` is wrong: it produces no change when the crossover moves but the gain does not. Keep untouched scenes on their recorded reference. A recovered route's boundaries, smoothing, center, and baseline signal are part of its provenance.
6. Chorus 1 additionally derives zoom and camera rotation from the ten-iterate derivative product of the modified seed. To keep the mini-Julia tracked when editing the recovered seed route, regenerate that **coupled compensation** from its verified baseline and retiming, not just the seed. Other sections cannot honestly respond to a crossover change until their routing is recovered. Expose recorded-versus-reconstructed status per lane and time interval.
7. Add end-to-end tests for: unedited crossover and gains reproducing the reference exactly; a different cutoff changing a recovered audio-driven parameter while untouched recorded layers remain identical; return to defaults restoring reference output; malformed/crossed cutoff automation being rejected; seek/replay determinism; and audio-synced human review at transition boundaries. The separate offline deep-zoom insert remains an explicit special case.

The editor server freezes and hashes its audio, lazily decodes it and validates the original bands before applying changed crossovers. It caches the most recently analyzed curve. Unchanged crossover playback does not require decoding. Only recovered and explicitly added audio routes respond; opaque recorded motion and the offline deep-zoom insert do not. The original stored bands preserve the unchanged score exactly. Full-track edited preview took about six seconds on this machine with release binaries already built, including initial decode and calibration. Repeated gain edits reuse the retuned stream. This is not a real-time performance guarantee.
