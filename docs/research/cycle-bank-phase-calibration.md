# CycleBank phase calibration and full-recording validation

This is the production follow-up to [the clock diagnosis](343-cycle-clock-diagnosis.md)
and [the waveform/acquisition investigation](343-clock-shape-acquisition.md), following
#343 and PR #350. It changes the Rust-owned phase estimator to `cycle-bank/3` and
evaluates the supplied recording of Tool's *Schism*. The earlier research data remain
unchanged.

**Decision:** accept a narrow correction to transfer-phase calibration. It removes
most of the original false subdivision wobble, preserves the tested rate-change
behavior within a declared regression budget, and improves held-out event prediction
in several passages of the recording. It does not establish a reliable beat or meter
tracker, waveform-invariant physical time, or successful musical interpretation of
every passage.

## The correction

The canonical analytic field and continuous frequency estimate remain

\[
\widehat f_n=f_c+\frac{\arg(b_n\overline{b_{n-1}})}{2\pi\Delta t}.
\]

For a stationary sinusoid, the two-pole baseband filter has transfer

\[
H(\delta)=\left(\frac{1-\rho}{1-\rho e^{-i\delta}}\right)^2,
\qquad \delta=2\pi(f-f_c)\Delta t.
\]

The former implementation evaluated this phase correction at the one-hop frequency
estimate. Small DC, negative-image, and harmonic contamination in that estimate
therefore became large phase corrections. The original matched-center nonnegative
cosine had only 0.00559 Hz RMS frequency ripple, but 0.143 radians RMS corrected-phase
error. The [native measurement records](../../formal/checks/cycle-measurement-probe-results.json)
established that amplification in the actual production functions.

The new implementation uses a separate estimate **only inside the transfer-phase
formula**:

\[
f_{\mathrm{cal}}=(2M-M^2)\widehat f,
\qquad
\phi_n=\arg b_n+\theta_{c,n}-\arg H\bigl(2\pi(f_{\mathrm{cal}}-f_c)\Delta t\bigr).
\]

Here, \(M\) is a causal duration-weighted average over one numerical scale period,
\(1/f_c\). A fractional oldest interval handles periods that are not integer numbers
of hops. This does not snap the reported frequency to a scale or infer a global tempo.
The analytic field, filter memory parameter, ridge strengths, raw frequency
measurement, tracking gains, and public record layout are unchanged. Tracked
identities and frequencies can nevertheless differ because their phase-dependent
association decisions receive better measurements.

The trend correction matters. For a fixed-cadence normalized averaging kernel \(h\),
let its first temporal moment be \(\mu\). The combined kernel \(2h-h*h\) has sum
\(2-1=1\) and first moment \(2\mu-(\mu+\mu)=0\). Once both complete windows exist,
it preserves constants and linear frequency sequences. Ordinary smoothing does not
have this property. The previous one-cycle exponential average increased the
original FM phase RMS from 0.616 to 0.830 radians; this correction gives 0.596.

This finite-kernel argument is conventional algebra, supported by native constant
and ramp tests. It is not a new Lean theorem or a proof that Rust floating-point
outputs recover an arbitrary signal's physical phase. It also does not imply zero
delay for arbitrary signals: the signed kernel can overshoot a step by almost half
the step amplitude. The regression suite explicitly checks that overshoot.

Calibration needs two complete valid windows. Weak or invalid measurements and
changes in cadence clear both histories. Before those windows fill, or if the
extrapolated calibration frequency leaves the configured range, the implementation
uses the original raw-detuning correction. Each window retains at most 4,096
observations, with at most one extra observation during insertion before eviction.
Windows that cannot fit fall back instead of accumulating unbounded state. An exact
4,096-observation window, very small positive time increments, and weak/cadence reset
behavior have dedicated tests. Default settings fit this bound comfortably.

## Synthetic evidence

The [69-case native matrix](../../formal/checks/cycle-phase-calibration-results.json)
evaluates both phase formulas on the same causal scale state. It covers five center
frequencies, off-center signals, constant and changing waveforms, DC and amplitude
steps, rate steps, FM periods from 2 to 64 center cycles, FM amplitudes from 2% to 12%,
and nondefault filter-memory settings. Its diagnostic frequency range is 0.01–20 Hz
so upper-edge controls do not disappear merely by crossing the production default's
8 Hz limit. This is a single-scale diagnostic, distinct from the full-bank tests.

The [updated original measurement probe](../../formal/checks/cycle-measurement-v3-results.json)
provides the direct before/after comparison with the earlier diagnosis:

| Original control | `cycle-bank/2` | `cycle-bank/3` |
| --- | ---: | ---: |
| Steady offset-cosine phase RMS | 0.143064 rad | 0.002825 rad |
| Alternating half-turn intervals; ideal 256 ms | 224.256 / 287.744 ms | 255.784 / 256.216 ms |
| Accepted steady 3:4 ticks | 612 / 1,875 | 1,875 / 1,875 |
| Fixed-pair steady common-phase RMS | 0.19831 rad, 1,842 samples | 0.01325 rad, 1,875 samples |
| Longest continuous accepted steady run | 26 hops | 1,875 hops |
| Accepted drifting 3:4 ticks | 477 / 1,875 | 1,465 / 1,875 |

The original raw IF ripple remains approximately 0.00559 Hz RMS. The correction
prevents its transfer-phase amplification; it does not prove a perfectly constant
frequency estimate. The fixed-pair RMS samples begin when each version first accepts
its retained pair, so those two sample sets differ. Phase errors in these diagnostics
are wrapped comparisons and do not certify an absolute cycle count. Drifting mode
identities can still change.

The [known-clock PCM controls](../../formal/checks/cycle-clock-pcm-results.json)
also exercise the real production path: 44.1 kHz synthetic audio, Rust streaming
resampling and feature extraction, canonical ticks, and default CycleBank. Fixture
truth generates the audio and scores outputs; CycleBank never receives it. The
evaluation nominates one identity near the known fixture frequency during seconds
8–12, calibrates a phase convention during seconds 12–16, then freezes both. It
does not replace a lost identity. All six cases retain direct support at all
1,501 evaluated ticks. Their 200 ms phase-forecast RMS errors are:

| Audio control | Before, radians | After, radians |
| --- | ---: | ---: |
| Steady pulses | 0.07287 | 0.00506 |
| True frequency modulation | 0.86342 | 0.85869 |
| Rate step | 0.59804 | 0.59189 |
| Timbre and decay change | 0.33222 | 0.28148 |
| Missing pulses | 0.07828 | 0.01802 |
| Repeating accent pattern | 0.07004 | 0.03713 |

The substantial residual FM and step errors remain visible. For the timbre/decay
case, a stable note-onset clock does not imply that every feature's harmonic phase
stays fixed when the waveform changes. This is consistent with the identifiability
limit documented in the preceding investigation.

### Preserved counterexamples

The correction is not uniformly superior. The native matrix includes:

| Control | Original phase RMS | Corrected phase RMS |
| --- | ---: | ---: |
| Rectangular signal, 6 Hz | 0.092990 rad | 0.104454 rad |
| Rectangular signal, 8 Hz | 0.145762 rad | 0.156524 rad |
| Rectangle 10% above the tested scale center | 0.225275 rad | 0.247292 rad |
| 12% FM, modulation period four center cycles | 0.360955 rad | 0.373666 rad |

The last row is the worst relative FM RMS regression, approximately 3.52%; its peak
error improves from 0.704 to 0.534 radians. The regression gate permits up to 5% FM
RMS degradation across this declared matrix. High-rate rectangular signals have few
samples per cycle and retain shape/aliasing limitations. These cases are included
in the published data, not excluded from the comparison.

## Full recording: Schism

The [full numerical report](../../formal/checks/cycle-clock-music-schism.json) contains
input and decoded-PCM hashes, codec command/version, exact source and binary hashes,
protocol, all prediction-status counts, and deterministic compressed companions.
The supplied stereo MP3 decodes to **405.0953 seconds** at 44.1 kHz. Channels are
averaged before the Rust timebase performs canonical resampling. The entire decoded
recording yields **18,988 analysis ticks**. The recording and PCM are not included
in the repository.

The event oracle consists of local maxima above mean plus standard deviation in
the canonical onset feature. It produces 1,470 descriptive events. These are
hop-quantized feature events, not human beat, meter, or sub-hop acoustic annotations.

Each 60-second window uses its first 15 seconds to select a directly supported mode
between 0.5 and 6 Hz and calibrate an event phase. That calibration has its own
prefix-only threshold and never observes future evidence. The selected identity and
reference then remain fixed. The full-song threshold is used only to define
held-out scoring events. A future-onset mutation test verifies that changing later
audio evidence cannot change an earlier calibration.

For each held-out event, the estimator snapshot comes from at least the declared
20, 50, 100, 200, or 500 ms lead. Predictions use Rust's `phase_at` and `time_to_next`.
Missing or unsupported identities, origins before calibration, and leads spanning
at least one current period are recorded as unavailable/ambiguous, not scored as
successful forecasts. Comparison rows share exactly the same event and origin.
The two versions can select different frequencies or musical levels, so their
identity numbers are not paired and millisecond errors alone are insufficient.

At a **100 ms prediction horizon**, there are 1,106 opportunities. The old system
forecasts on 606 and the new system on 1,034. Their intersection contains 603:

| Metric on those same 603 opportunities | Before | After |
| --- | ---: | ---: |
| Median absolute timing error | 381.37 ms | 35.52 ms |
| RMS timing error | 641.57 ms | 200.74 ms |
| 90th percentile absolute error | 1,254.70 ms | 394.50 ms |
| Fraction within 40 ms | 12.27% | 53.23% |
| RMS error normalized by current cycle | 0.52940 cycles | 0.29519 cycles |

Normalization multiplies each timing error by that method's current origin
frequency. The same frequency also normalizes its control predictions. The new
system's half-turn-shifted reference gives **0.44199 cycles RMS**, and freezing its
calibration clock gives **0.47340 cycles RMS**, on the same 603 origins. Thus the
aggregate gain survives normalization for cycle speed and beats those controls.
It still has a long error tail, and those controls are not an exhaustive comparison
with dedicated onset/beat predictors.

![Schism prediction accuracy and coverage](cycle-clock/cycle-clock-schism.png)

### Passage and horizon limits

The gain is concentrated in the 60–120, 120–180, 180–240, and 300–360 second
windows, whose paired median errors are approximately 22–26 ms. The opening remains
poor: its new median error is 354 ms and normalized RMS is 0.490 cycles, versus
0.457 for the shifted-reference control. In the last window, 360–405 seconds,
the paired median worsens from **112 to 231 ms**, and the new normalized RMS is
0.470 cycles versus 0.401 for its phase control. The 240–300 second window has
only one shared scored opportunity, which cannot support a passage-level conclusion.
The reported windows include their calibration intervals; scoring begins 15 seconds
into each one.

At 500 ms the new system forecasts on only **210 / 1,106** opportunities, with
805 rejected because the lead spans at least one current cycle. Only 175 forecasts
are common to the versions. This is a clear long-horizon coverage limitation, not
evidence of successful whole-song timing. At 20 ms, the normalized aggregate gain
is much smaller than at 100 or 200 ms.

Internal continuity also improves: one-hop phase-innovation RMS falls from 0.422
to 0.188 radians, observed identity count from 145 to 129, and the longest stable
eligible relation run rises from 1.62 to 2.82 seconds. These are internal diagnostics,
not independent beat accuracy or proof of a musical polyrhythm. Relation stability
can also be deceptively high while a relation's history is short.

The recorded host run measures about **54 to 78 microseconds per analysis hop** for
CycleBank, including snapshot extraction. This is roughly 0.36% of the 21.33 ms hop
budget for the new version. Timing varies with host scheduling; these are single-run
measurements, not a portable latency guarantee. PCM extraction time is recorded
separately. Changing source chunk size from 4,096 to 997 frames reproduced the
baseline numerical report exactly, excluding timing and the declared block size.

## Validation, artifacts, and reproduction

Rust remains the estimator authority. The semantic version change is
`CYCLE_BANK_VERSION`; feature, analysis-pipeline, and controller contracts retain
their existing versions. The golden generator now records explicit CycleBank input
observations and expected mode/relation snapshots. Python and compiled WASM replay
the identical inputs and check the Rust-owned version and numerical outputs.
Regeneration changes older golden values only by floating-point roundoff, with a
maximum absolute difference of \(6.7\times10^{-16}\).

Native regressions cover the correction's kernel moments, overshoot, state bounds,
cadence/weak-input fallback, full-bank relation continuity, the 69-case matrix, and
six PCM controls. The music evaluator tests horizon ordering, frozen identities,
future-data independence, matched coverage, and normalization against different
cycle speeds. CI explicitly runs the two example test targets. The stream-reset
test now compares every new-epoch mode and relation against a fresh bank receiving
identical input; coincidental weak ridges near an old frequency no longer falsely
stand in for evidence of leaked state.

Run from the repository root unless a working directory is specified:

```sh
cargo test -p runtime_core --release
cargo test -p runtime_core --release --example cycle_clock_pcm_probe --example cycle_clock_music_replay
cargo test -p runtime_core --release --lib cycle_phase_calibration -- --nocapture > phase-matrix.log
python formal/checks/collect_cycle_clock_results.py phase_calibration phase-matrix.log \
  --command 'cargo test -p runtime_core --release --lib cycle_phase_calibration -- --nocapture'
cargo test -p runtime_core --release --lib cycle_measurement_probe -- --nocapture > measurement.log
python formal/checks/collect_cycle_clock_results.py measurement_v3 measurement.log \
  --command 'cargo test -p runtime_core --release --lib cycle_measurement_probe -- --nocapture'
cargo run -p runtime_core --release --example cycle_clock_pcm_probe > pcm-candidate.json
```

For a historical comparison, build the same PCM and music diagnostic examples in a
separate worktree at base commit `3a50d9e143445fc679d791354b0da11a1beecad8`, with that
revision's original `cycle_bank.rs`. Copy only the diagnostic example source into
that worktree. Use separate Cargo target directories and retain both binaries.
Run `scripts/compare_cycle_clock_pcm.py --help` for the paired PCM collector.

For the supplied recording, decode at native rate and run each binary on the same
file. Replace `INPUT` and `OUTPUT` with local paths; the pan filter must be quoted:

```sh
ffmpeg -i INPUT -map 0:a:0 -af 'pan=mono|c0=0.5*c0+0.5*c1' -c:a pcm_f32le -f f32le OUTPUT
target/release/examples/cycle_clock_music_replay OUTPUT 44100 song-candidate.json
python scripts/compare_cycle_clock_music.py --help
python scripts/plot_cycle_clock_music.py
```

The comparison command requires both reports, both source trees and binaries, and
the recording/PCM paths to record exact provenance. Compressed companions retain
every evaluation opportunity and downsampled mode traces. Baseline and candidate
source states are identified by base commit **and** content hashes; these include
uncommitted diagnostic additions present when the measurements ran.

The next engineering problem is now observable in a real recording: selecting and
retaining a useful clock through the opening and ending, and representing predictions
beyond one cycle without pretending the cycle index is known. Broader song coverage,
independent timing annotations, and the existing blinded audiovisual-fit protocol
remain necessary before using this evidence as a perceptual success or reward claim.
