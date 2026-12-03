# Native-rate filtering: CycleBank recurrence versus the FIR reference

Issue: [#109](https://github.com/rhythmatician/FractalSync/issues/109). This note describes the executable [comparison](../../formal/checks/compare_cycle_filter_bank.py) and its [captured results](../../formal/checks/cycle-filter-comparison-results.json), schema `cycle-filter-comparison/1`.

## Decision

**Do not substitute CycleBank's two identical one-pole sections for the broad analytic filter and decimator.** At matched measured bandwidth, the pair is fast and has much less center delay, but its passband droop, negative-frequency image leakage and rejection of frequencies that alias into the retained band fail the reference gates. Matching delay instead makes the useful bandwidth much narrower. The existing `q_cycles=4` configuration is a separate narrow resonator baseline; it does not match either FIR specification.

A ninth-order elliptic SOS candidate passes the magnitude and rejection gates in all seven measured profiles and costs less than the measured FIR kernels. It is a useful candidate for further Rust experiments, not an accepted runtime replacement. Its phase dispersion, approximately 21% step overshoot and longer 1% settling time in the representative case matter for live modulation. The FIR remains the reference for a known constant delay and waveform fidelity.

This work changes no production DSP, bindings, runtime contracts or model inputs. The Python code is an offline diagnostic; the Rust harness compiles the existing private primitive. There is no real-music, perceptual, browser or whole-bank performance acceptance here.

![Frequency response, group delay, step response and native kernel costs](figures/109-cycle-filter-comparison.svg)

## What was compared

The six acoustic profiles use native PCM at 44.1, 48 and 96 kHz, with `(center, nominal half-width)` equal to `(1000, 100)` or `(20000, 1000)` Hz. A seventh profile applies the same operation to a real modulation stream at 800 Hz, centered at 40 Hz with nominal half-width 10 Hz. Each profile compares five designs, for 35 frequency-response cases:

| Design | Specification |
|---|---|
| Kaiser FIR | The existing [native-rate reference](../../formal/checks/check_native_rate_bank.py): nominal pass edge `B`, stop edge `1.5 B`, `firwin` cutoff `1.25 B`, Kaiser design attenuation 80 dB. |
| CycleBank `q=4` | Existing two-section recurrence and its default cycle-memory parameter, evaluated at the profile's sample rate. |
| Pair, matched bandwidth | Two sections with exactly the FIR's measured −3 dB half-width. |
| Pair, matched delay | Two sections with exactly the FIR's DC group delay. |
| Elliptic SOS | Separate experimental design with 0.01 dB pass ripple and 80 dB stop attenuation at edges `B` and `1.5 B`; order nine in all seven profiles. |

All designs in a profile use the same integer decimation and retained source indices. The acoustic profiles use `D = floor(fs / (8 B))`. The narrow beating comparison requests at least 400 Hz output so that rejecting the 40 Hz interaction cannot be confused with insufficient envelope sampling.

The checks require passband amplitude within `[0.998, 1.002]` and stopband, alias-band and own-image gains below −65 dB. These extend the original 0.2% steady-tone error and 65 dB selected-alias tolerances to broader response sweeps. They are diagnostic gates, not perceptual thresholds or a complete product specification. The elliptic design matches these pass/stop requirements; it is not claimed to have the FIR's exact −3 dB width or linear phase.

## Matching and phase conventions

For fixed cadence, `runtime-core/src/cycle_bank.rs` uses

\[
\rho=\exp[-f_c/(q_{\rm cycles}f_s)],\qquad
H(\Omega)=\left(\frac{1-\rho}{1-\rho e^{-i\Omega}}\right)^2,
\qquad \Omega=2\pi f/f_s.
\]

Consequently,

\[
|H(\Omega)|=\frac{(1-\rho)^2}{(1-\rho)^2+4\rho\sin^2(\Omega/2)},
\]

\[
B_3=\frac{f_s}{\pi}\arcsin\left[
\frac{(1-\rho)\sqrt{\sqrt2-1}}{2\sqrt\rho}\right],
\qquad
T_g(0)=\frac{2\rho}{f_s(1-\rho)}.
\]

The matched-bandwidth coefficient is computed by the stable inverse

\[
\rho=\exp\left[-2\operatorname{asinh}\left(
\frac{\sin(\pi B_3/f_s)}{\sqrt{\sqrt2-1}}\right)\right].
\]

For a desired DC delay `T`, the matched-delay coefficient is `rho = T fs / (2 + T fs)`. A fixed two-section filter has one free shape parameter, so bandwidth and delay cannot be matched independently. The FIR's nominal edge `B` is not its −3 dB width; the latter is measured from its actual coefficients before matching.

The pair's group delay away from zero is

\[
T_g(\Omega)=\frac{2}{f_s}
\frac{\rho\cos\Omega-\rho^2}{1+\rho^2-2\rho\cos\Omega}.
\]

Its transfer-phase correction is exact for a stationary sinusoid with known detuning. It cannot reconstruct arbitrary current-time modulation from delayed, attenuated observations. The comparison does not treat CycleBank's estimated-frequency phase calibration as a general delay cancellation.

The common complex-coefficient convention is `2 x[n] exp(-i 2 pi fc n/fs)`. Actual `step_grid` advances its oscillator before the first sample and applies the factor of two only when reporting strength. Native raw coefficients are therefore normalized by `2 exp(+i 2 pi fc/fs)` before comparison. Retained index `n` means availability at source time `n/fs`; the FIR's phase reference is `(n - (L-1)/2)/fs`. IIR delay is frequency dependent.

## Selectivity and delay results

The following tables use the captured JSON, not nominal design formulas. Gains are amplitude dB. Alias gain is the largest sampled low-pass response above output Nyquist that folds into the desired baseband `[-B, B]`. Own-image gain is the maximum negative-branch response relative to the desired positive branch for input detunings across `[-B, B]`.

### 48 kHz PCM, 1 kHz center, nominal ±100 Hz, 800 Hz output

| Design | −3 dB half-width, Hz | DC delay, ms | Minimum pass gain | Worst stop gain, dB | Worst alias gain, dB | Worst own-image ratio, dB |
|---|---:|---:|---:|---:|---:|---:|
| FIR | 120.096 | 50.188 | 0.999933 | −79.45 | −102.21 | −111.08 |
| `q=4` | 25.608 | 7.979 | 0.136678 | −23.64 | −49.84 | −49.83 |
| Pair, matched bandwidth | 120.096 | 1.685 | 0.776887 | −4.33 | −23.56 | −38.16 |
| Pair, matched delay | 4.080 | 50.188 | 0.004003 | −54.98 | −81.72 | −51.07 |
| Elliptic | 105.509 | 8.223 | 0.998849 | −80.00 | −80.05 | −85.86 |

At 80 Hz detuning, the matched-bandwidth pair loses 1.466 dB, whereas the FIR loses about 0.000155 dB. The matched-delay pair loses 44.095 dB. These are substantially different measurements despite one equal summary parameter.

### 44.1 kHz PCM, 20 kHz center, nominal ±1 kHz, 8,820 Hz output

| Design | −3 dB half-width, Hz | DC delay, ms | Worst stop gain, dB | Worst alias gain, dB | Worst own-image ratio, dB |
|---|---:|---:|---:|---:|---:|
| FIR | 1201.114 | 5.034 | −79.15 | −103.92 | −95.40 |
| `q=4` | 512.544 | 0.378 | −13.13 | −38.88 | −15.82 |
| Pair, matched bandwidth | 1201.114 | 0.150 | −4.32 | −24.53 | −9.22 |
| Pair, matched delay | 40.514 | 5.034 | −55.07 | −82.86 | −19.50 |
| Elliptic | 1054.885 | 0.821 | −80.00 | −80.70 | −80.61 |

Near source Nyquist, the real input's negative-frequency image wraps closer to baseband. At 20.8 kHz the matched-bandwidth pair's image is only 10.740 dB below its desired component. Using native-rate PCM avoids the legacy resampler but does not itself establish an analytic, alias-safe output.

The earlier report's 102–108 dB rejection described selected test tones. Across the seven present profiles, the FIR's sampled worst **full stopband** gain is −79.46 to −79.15 dB. Its sampled alias-zone maxima are −103.92 to −102.18 dB. The nominal 80 dB Kaiser design parameter is therefore not an everywhere-achieved bound, although the measured cases pass the −65 dB gate.

The full response sweep contains 524,288 frequencies on `[0, fs/2]`, with explicit stop-edge evaluation; passband and own-image measurements use additional 2,049- and 1,025-point grids. These are finite numerical sweeps, not certified continuous-frequency suprema. All FIR and elliptic cases pass the combined magnitude/rejection gates. All three two-pole configurations fail them.

## Beating and recursive envelope analysis

The fixture sums 1,000 and 1,040 Hz cosines, each of amplitude 0.5. The ideal broad-band squared envelope has DC 0.5 and 40 Hz amplitude 0.5. After filtering, the positive-branch prediction for that amplitude is `0.5 |H(40) conj(H(0))|`. The actual measurements also include residual negative-frequency images.

| Design | 40 Hz amplitude, ±100 Hz band | Modulation depth, ±100 Hz | 40 Hz amplitude, ±10 Hz band | Modulation depth, ±10 Hz |
|---|---:|---:|---:|---:|
| FIR | 0.499996 | 1.000000 | 0.000000867 | 0.000003468 |
| `q=4` | 0.248676 | 0.797448 | 0.248640 | 0.797817 |
| Pair, matched bandwidth | 0.478065 | 0.998984 | 0.089393 | 0.346560 |
| Pair, matched delay | 0.012253 | 0.048981 | 0.000125723 | 0.000502892 |
| Elliptic | 0.500000 | 1.000000 | 0.000026693 | 0.000106770 |

The matched-bandwidth pair's broad-band depth looks nearly perfect while the absolute beat amplitude is approximately 4.4% low. The narrow pair retains about 35% modulation depth where the narrow FIR removes the second partial. Absolute coefficient, DC and residual error must accompany a depth statistic. The unchanged `q=4` acoustic pole does not respond to the nominal-width label; its small differences across these rows arise from the different output sampling.

Reapplying each design to its own broad-band squared envelope at 800 Hz, center 40 Hz and nominal half-width 10 Hz gives:

| Design | Sum of DC delays, ms | Mean complex-output magnitude | Complex ripple RMS | Phase-only oracle RMSE against 0.5 |
|---|---:|---:|---:|---:|
| FIR | 552.688 | 0.499997 | 0.00000525 | 0.00000704 |
| `q=4` | 206.732 | 0.248757 | 0.000994 | 0.251245 |
| Pair, matched bandwidth | 17.544 | 0.453299 | 0.172189 | 0.178519 |
| Pair, matched delay | 552.688 | 0.012252 | 0.000126 | 0.487748 |
| Elliptic | 90.407 | 0.500035 | 0.00005111 | 0.00006957 |

The matched-bandwidth pair admits predicted envelope-DC leakage of 0.172121 and negative modulation-image leakage of 0.025435. After demodulating the real 40 Hz modulation, its negative branch is at −80 Hz. The final output rate is 80 Hz, so that branch aliases to DC and biases the mean; averaging cannot remove it. The low 17.544 ms delay therefore does not describe an equivalent measurement.

The phase-only correction in this table uses the known fixture frequencies and the analytical positive branch. It is an offline oracle, not a runtime estimator. Common conservative warmup is 1.405 seconds for broad beating, 14.0495 seconds for narrow beating and 15.47125 seconds for recursion. These evaluation horizons eliminate candidate-dependent startup contamination; they are not asserted operational latencies.

## Time-varying modulation and step response

The AM fixture uses a 1 kHz carrier with envelope `0.6 + 0.2 cos(phi(t))`. It first warms every candidate with stationary 2 Hz AM, then sweeps the modulation rate continuously from 2 to 80 Hz over three seconds. Scoring starts at the sweep's beginning after the common 1.405-second warmup, covering 2.000 to 79.9675 Hz at the retained samples. No early portion of the changing-rate fixture is removed as startup.

| Design | Complex RMSE at availability time | RMSE after aligning by its DC delay |
|---|---:|---:|
| FIR | 0.202141 | 0.00000560 |
| `q=4` | 0.141351 | 0.093649 |
| Pair, matched bandwidth | 0.064323 | 0.011957 |
| Pair, matched delay | 0.146675 | 0.136702 |
| Elliptic | 0.215326 | 0.040496 |

The FIR closely preserves the delayed envelope. The elliptic design's smaller center delay does not imply a smaller changing-envelope error: its passband group delay spans 8.223–33.577 ms, compared with the FIR's constant 50.188 ms. A single delay alignment cannot remove that dispersion. Errors here are absolute amplitudes for this particular fixture, not perceptual scores.

The representative low-pass step response adds a separate transient constraint:

| Design | First 50%, ms | Overshoot | Settling within ±1%, ms |
|---|---:|---:|---:|
| FIR | 50.188 | 8.715% | 70.708 |
| `q=4` | 6.688 | 0% | 26.542 |
| Pair, matched bandwidth | 1.417 | 0% | 5.646 |
| Pair, matched delay | 42.104 | 0% | 166.625 |
| Elliptic | 9.063 | 20.639% | 83.750 |

The elliptic filter responds earlier but settles later than the FIR. The FIR also rings and undershoots by about 8.715%; it is not a monotonic envelope smoother. Its first full-history retained output is at 101.25 ms, distinct from both its 50.188 ms group delay and its 70.708 ms step-settling time. Infinite-support IIRs have no analogous exact full-history timestamp and need an explicit validity criterion.

## Native validation and computational cost

The [wrapper](../../formal/checks/run_native_cycle_filter_probe.py) builds a temporary crate containing a byte-preserved copy of [the canonical Rust source](../../runtime-core/src/cycle_bank.rs) with appended [instrumentation](../../formal/checks/native_cycle_filter_probe.rs). It invokes actual private `step_grid`. It also extracts the filter prefix and two-pole loop from uniquely checked source markers; a changed source structure fails closed. The filter arithmetic is not manually reconstructed for native benchmarking.

All 28 native replay cases pass, including the three pole choices in seven profiles and seven shortened-prefix replays. Inputs contain AM, detuning, deterministic noise, initial silence and a silent interval. Maximum native/SciPy complex difference is `3.399e-12` for the pair and `3.361e-12` for the experimental SOS. Actual `step_grid`, the extracted filter prefix and the cached recurrence agree exactly in their raw outputs. Native prefix discrepancy is zero. These replay checks do not exercise `AnalysisTimebase` epochs, source gaps or sample-rate changes.

The saved FIR is also reproduced: maximum difference in the six earlier carrier gains is `1.222e-15`; full-rate versus retained-output filtering differs by at most `1.205e-16` on the random fixture, with chunk discrepancy `4.178e-17`. The native FIR benchmark checksums agree with SciPy within `4.962e-9` across all profiles; direct and symmetry-aware FIR sums differ by at most `9.166e-13`.

Native median costs below are nanoseconds per input sample, measured on a shared **AMD EPYC 9V74 80-Core Processor**, Linux x86-64, `rustc 1.100.1`, release `opt-level=3`. There is no core affinity, frequency locking, target-CPU override or fast-math override. Seven timed repetitions of four passes follow an untimed warmup; the JSON retains every repetition.

| Measured path | 48 kHz / 1 kHz center | 44.1 kHz / 20 kHz center |
|---|---:|---:|
| Cached two-pole recurrence only | 1.973 | 1.872 |
| Experimental five-section elliptic SOS only | 9.130 | 8.314 |
| Symmetry-aware FIR, retained outputs only | 34.734 | 37.160 |
| Direct FIR, retained outputs only | 71.938 | 74.612 |
| Canonical filter prefix, including demodulation | 24.369 | 24.573 |
| Actual single-scale `step_grid`, including IF/calibration | 71.250 | 76.205 |

The first four rows share precomputed complex inputs and exclude mixing. The prefix additionally includes coefficient computation and oscillator work. Actual `step_grid` includes IF and calibration windows but excludes `scale_measurement`, ridge finding, mode association and tracking. These rows must not be interpreted as interchangeable whole-pipeline timings or browser throughput.

At 48 kHz / ±100 Hz, the pair's source loop uses eight real multiplications per input; generic five-section complex SOS uses 50. The 4,819-tap FIR requires about 160.63 with retained-output evaluation, or 80.33 when coefficient symmetry is used. The original full-rate FIR would require 9,638. Filter-only state counts are two, ten and 4,818 complex values respectively; coefficients, transport buffers and estimator state are additional. Optimizing FIR decimation before comparing cost avoids attributing discarded output work to the mathematical design.

## Reproduction and provenance

Run from the repository root using its Python environment. The pinned diagnostic requirements are separate from training/runtime dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r formal/checks/requirements-cycle-filter-comparison.txt
.venv/bin/python formal/checks/compare_cycle_filter_bank.py --output formal/checks/cycle-filter-comparison-results.json
.venv/bin/python formal/checks/plot_cycle_filter_comparison.py --results formal/checks/cycle-filter-comparison-results.json --output docs/research/figures/109-cycle-filter-comparison.png
```

If a project `.venv` already exists, reuse it rather than recreating it. On Windows use `.venv\Scripts\python.exe`. `--skip-benchmarks` omits nondeterministic timings but still compiles Rust and runs native parity; its output is not a substitute for the captured timing artifact.

The native wrapper always uses `cargo build --offline --locked --release`. Rust and the exact dependencies must already be installed/cached. The committed [probe Cargo.lock](../../formal/checks/native-cycle-filter-probe.Cargo.lock) pins transitive dependencies as well as `num-complex=0.4.6`, `serde=1.0.228`, and `serde_json=1.0.149` with `float_roundtrip`. Where dependency download is available, this one-time bootstrap populates the cache using the same manifest and lockfile without modifying the production crate:

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import shutil
import subprocess
import tempfile

manifest = '''[package]
name="native_cycle_filter_probe"
version="0.0.0"
edition="2021"
[dependencies]
num-complex="=0.4.6"
serde={version="=1.0.228",features=["derive"]}
serde_json={version="=1.0.149",features=["float_roundtrip"]}
'''
cargo = shutil.which("cargo") or str(Path.home()/".cargo"/"bin"/"cargo")
with tempfile.TemporaryDirectory(prefix="fractalsync-probe-cache-") as folder:
    root = Path(folder)
    (root/"src").mkdir()
    (root/"src"/"main.rs").write_text("fn main() {}\n")
    (root/"Cargo.toml").write_text(manifest)
    shutil.copyfile("formal/checks/native-cycle-filter-probe.Cargo.lock", root/"Cargo.lock")
    subprocess.run([cargo, "fetch", "--locked", "--manifest-path", str(root/"Cargo.toml")], check=True)
PY
```

The captured environment is Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. The figure requirements additionally pin Matplotlib 3.10.8. `source_sha256` in the result records the comparison, original reference, wrapper, probe, requirements file and lockfile. Native metadata records the executed source and extracted block hashes. In this capture:

| Provenance item | SHA-256 |
|---|---|
| Canonical `cycle_bank.rs` | `3e6516b83c56544bc574d5550dd5462e11e0afd8f33d48cf2e6755993feaf080` |
| Probe `Cargo.lock` | `ef8f69ea5ceec0a589100a4a208c8686130bdce0762f039de7a50a4be4ca17d0` |
| Extracted filter prefix | `3878ace94b2a75cd29c69eefa90168b005baf2ed691451021bd788b580d672e9` |
| Extracted two-pole loop | `4acba68021d2e7484dde3ea203d7c57ec265776ef1fc8353608402207aad8c32` |

The native source reports `cycle-bank/3`; the separate evidence repair's version change is outside this experiment. The earlier reference is identified by Git blob `61c0872a216a9feb36a2a0a24e3a985d19f41ff4`. Timing reruns will vary; compare numeric invariants and the recorded provenance rather than demanding byte-identical timing JSON.

## Next bounded implementation

The next useful Rust experiment is one opt-in analytic-band primitive with explicit source-rate support, decimation phase, persistent filter/oscillator state, source-sample availability indices and a documented phase/delay convention. Keep the FIR and SOS designs selectable in the experiment so they can be evaluated under the same streaming transport and native/WASM workload. This comparison does not select the final production filter.

Before promotion, that primitive needs meaningful chunk, reset, epoch, source-gap and sample-rate-change tests; an explicit startup/weak-evidence validity rule; and alias accounting after envelope formation and every rate change. Measure a small full bank on the target browser, including mixing, allocation and output delivery, then compare onset, changing-rate and discontinuity behavior against a chosen latency/distortion budget. Those requirements are narrower than freezing AudioActivation or changing CycleBank tracking. Any later runtime-consumed semantics must remain Rust-authoritative and receive the appropriate versioned binding and golden-vector changes under ADR 0001.
