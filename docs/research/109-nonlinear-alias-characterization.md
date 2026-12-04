# Squared-envelope aliasing in the native analytic bank

Issue: [#109](https://github.com/rhythmatician/FractalSync/issues/109).
The [native probe](../../runtime-core/examples/analytic_bank_alias_probe.rs)
and [shared fixture](../../runtime-core/tests/support/analytic_bank_alias_fixture.rs)
exercise the existing `analytic-band/1` and `analytic-bank/2` implementations.
The complete numerical capture is
[analytic-bank-nonlinear-alias/1](data/109-nonlinear-alias-summary.json).

Two individually resolved acoustic components can produce a false modulation
component after squaring their decimated complex envelope. In this fixture,
920 Hz and 1,080 Hz tones become baseband offsets of −80 Hz and +80 Hz. Both
offsets fit below the 100 Hz Nyquist frequency of a 200 Hz parent output, but
their 160 Hz power beat folds to −40 Hz. An actual 40 Hz child then reports
approximately 0.5 amplitude. At an 800 Hz parent output, the bank retains the
160 Hz beat and the 40 Hz child's residual RMS is 99.28 dB below the expected
beat amplitude with FIR kernels, or 75.91 dB below it with SOS kernels.
[Captured measurements](data/109-nonlinear-alias-summary.json).

This is a controlled counterexample and regression, not a production alias
guarantee. The 200 Hz case protects the two specified ±80 Hz offsets; the full
acoustic transition region up to the nominal 150 Hz stop edge does **not** fit
below its output Nyquist frequency. The experiment keeps both distinctions
visible and changes no runtime configuration rule,
filter coefficient, or previous reference fixture.

## Stimulus and declared configuration

The source is 72 seconds of generated binary64 real PCM at 48,000 Hz:

\[
x(t)=\tfrac12\cos(2\pi\,920t+0.37)
    +\tfrac12\cos(2\pi\,1080t-0.23).
\]

All samples pass through `AnalyticBank::ingest` in 128-sample blocks. The
acoustic center is 1,000 Hz. Parent and child decimation phases are zero, and
the source origin is frame zero. The common pre-roll is 64 seconds; scoring
uses the half-open interval `[64, 72)` after every compared branch is
history-ready. Each kernel family is replayed at both parent rates.
[Fixture implementation](../../runtime-core/tests/support/analytic_bank_alias_fixture.rs).

| Setting | 200 Hz parent | 800 Hz parent |
|---|---:|---:|
| Acoustic decimation from 48 kHz | 240 | 60 |
| Parent Nyquist frequency | 100 Hz | 400 Hz |
| Largest specified complex offset | 80 Hz | 80 Hz |
| Physical power-beat frequency | 160 Hz | 160 Hz |
| Folded signed power-beat frequency | −40 Hz | 160 Hz |
| Parent Nyquist minus physical beat | −60 Hz | 240 Hz |
| Parent Nyquist minus twice the nominal stop edge | −200 Hz | 100 Hz |
| Constructed child centers | 40 Hz | 40 Hz and 160 Hz |
| Child decimation | 10 | 10 |
| Child output rate | 20 Hz | 80 Hz |
| Scored parent samples per case | 1,600 | 6,400 |
| Scored samples per child | 160 | 640 |

Both parent factors divide 48,000 exactly, satisfying the bank's integral
parent-rate contract. A 160 Hz child is not constructed at a 200 Hz source
rate because its center exceeds source Nyquist.
[Composition contract](109-parallel-modulation-bank.md).

The acoustic coefficients come unchanged from profile
`48000Hz-1000Hz-100Hz` in the preserved
[independent coefficient fixture](../../runtime-core/tests/fixtures/analytic-band-reference.json):
nominal pass edge 100 Hz and stop edge 150 Hz. The FIR uses the existing
4,819-tap Kaiser design; the SOS uses the existing ninth-order elliptic design
with five sections. Their specifications and earlier response measurements
are documented in the
[native-rate comparison](109-native-rate-filter-comparison.md).

Every child reuses the digital lowpass coefficients and warmup sample count
from profile `800Hz-40Hz-10Hz`; only the declared source rate, mixer center,
and decimation phase change. At 800 Hz, the nominal lowpass pass/stop edges
are 10/15 Hz. At 200 Hz, the same digital coefficients have exact physical
edges of 2.5/3.75 Hz. Consequently, the two 40 Hz children have different
physical bandwidths. Both measure the component at their own mixer center;
this experiment does not compare matched-bandwidth filters. Retaining the
sample-count warmup also multiplies its physical duration by four at 200 Hz.

## Amplitude and phase conventions

Let \(H(f)\) be the actual acoustic lowpass transfer function evaluated from
the supplied coefficients at baseband frequency \(f\). The bank's real-input
mixer is \(2x(t)e^{-i2\pi1000t}\), so the desired positive-frequency branches
have coefficients

\[
a_- = \tfrac12 H(-80)e^{i0.37},\qquad
a_+ = \tfrac12 H(80)e^{-i0.23}.
\]

Ignoring the small residual negative-frequency images for this stationary
oracle, the complex acoustic output and its power are

\[
z(t)=a_-e^{-i2\pi80t}+a_+e^{i2\pi80t},
\]

\[
|z(t)|^2=P_0+\operatorname{Re}\!\left[C_{160}e^{i2\pi160t}\right],
\qquad
P_0=|a_-|^2+|a_+|^2,\qquad
C_{160}=2a_+\overline{a_-}.
\]

Thus \(|C_{160}|\) is the real cosine amplitude, close to 0.5 here. The
coefficient is measured as
\(2\operatorname{mean}(p(t)e^{-i2\pi ft})\) for real power \(p\), while
complex acoustic branches use
\(\operatorname{mean}(z(t)e^{-i2\pi ft})\), without that factor of two.
All times are exact retained root-sample availability times converted to
seconds for these finite measurement sums. The eight-second window contains
integer periods of the specified components.

On the 200 Hz parent grid, \(t=m/200\),

\[
e^{i2\pi160t}=e^{-i2\pi40t}.
\]

The positive 40 Hz coefficient is therefore
\(C_{40}=\overline{C_{160}}\). Its phase changes sign. The 40 Hz and 160 Hz
projections of that sampled real power are aliases of one component, not
independent evidence for two physical modulations.

For each child, the reported complex mean removes only its declared mixer
origin: multiply by \(e^{-i2\pi f_m t_{\mathrm{origin}}}\). Acoustic transfer
phase, finite DC/image leakage, gain and filter delay remain in the measured
output. The expected on-center child coefficient is the corresponding power
coefficient multiplied by the child's actual \(H_m(0)\). The shared fixture
computes this stationary transfer-function oracle; every measured filtered
sample comes from the public Rust bank.

The oracle excludes residual real-input negative images. The replay includes
them. Their leakage explains small differences from the desired-branch
prediction and is not removed by amplitude or phase fitting.

## Measured power and child outputs

These values are rounded from the
[committed capture](data/109-nonlinear-alias-summary.json). Expected physical
beat amplitudes are 0.499982190796 for FIR and 0.498998712925 for SOS, reflecting
their actual acoustic gains at ±80 Hz.

| Kernel | Parent rate | Sampled component | Measured amplitude | Measured phase, rad | Relative complex error versus sampled oracle |
|---|---:|---:|---:|---:|---:|
| FIR | 200 Hz | 40 Hz | 0.499981138682 | 0.788495120134 | 2.14962 × 10⁻⁶ |
| FIR | 800 Hz | 160 Hz | 0.499982190798 | −0.788495559237 | 2.23663 × 10⁻¹¹ |
| SOS | 200 Hz | 40 Hz | 0.499003643710 | −2.006239808583 | 2.53491 × 10⁻⁵ |
| SOS | 800 Hz | 160 Hz | 0.498998711900 | 2.006263151106 | 2.38207 × 10⁻⁹ |

The largest absolute complex error in either measured acoustic ±80 Hz branch
is 1.01199 × 10⁻⁶ for FIR at 200 Hz and 2.52083 × 10⁻⁵ for SOS at 200 Hz. At
800 Hz it is below 1.575 × 10⁻¹¹ for both. The large false 40 Hz component is
therefore not explained by failure to resolve the two intended acoustic
branches before squaring.

| Kernel | Parent rate | 40 Hz child coherent amplitude | 40 Hz child RMS | RMS relative to expected physical beat | 160 Hz child coherent amplitude |
|---|---:|---:|---:|---:|---:|
| FIR | 200 Hz | 0.499981348638 | 0.499981348638 | −0.0000146 dB | Not admissible |
| FIR | 800 Hz | 2.16532 × 10⁻¹⁵ | 5.43133 × 10⁻⁶ | −99.28097 dB | 0.499982088329 |
| SOS | 200 Hz | 0.498966893075 | 0.498966893075 | −0.0005539 dB | Not admissible |
| SOS | 800 Hz | 1.06301 × 10⁻¹⁴ | 7.99092 × 10⁻⁵ | −75.91005 dB | 0.499045521714 |

Here coherent amplitude is the magnitude of the origin-aligned complex mean;
RMS includes the complete complex residual. A nearly zero mean does not imply
zero leakage. Envelope DC moves to \(-f_m\) after child mixing, and the real
modulation's negative image moves to \(-2f_m\). Their finite rejection and
subsequent folding remain in these measurements. The largest nonzero-target
child relative complex error is 0.0001272205, with phase error 0.0001100888 rad.

Define the false-component energy ratio using real cosine energies:

\[
R_{40}=\frac{|\widehat C_{40}|^2/2}{|C_{160,\mathrm{oracle}}|^2/2}.
\]

At 200 Hz, \(R_{40}\) is **0.999995791398** for FIR and
**1.000019762815** for SOS: essentially the full expected beat energy appears
at the false sampled frequency. At 800 Hz, the coherent ratios are
3.70580 × 10⁻²⁹ and 5.85344 × 10⁻²⁸. Those very small values describe an
orthogonal projection in this stationary, integer-period fixture; they are
not broadband rejection bounds. The child RMS values above are the relevant
finite-leakage observations. Near-zero residual variance fields also have
floating-point cancellation limits and must not be interpreted as exact
absence of residual energy.

## Startup and regression scope

| Kernel | Parent rate | First history-ready acoustic output | First history-ready child output |
|---|---:|---:|---:|
| FIR | 200 Hz | 0.105 s | 4.155 s |
| FIR | 800 Hz | 0.10125 s | 1.11375 s |
| SOS | 200 Hz | 1.405 s | 57.705 s |
| SOS | 800 Hz | 1.405 s | 15.48 s |

Both children at 800 Hz have the same readiness time. FIR readiness means
complete finite history; SOS readiness means the configured warmup has elapsed.
The inherited SOS heuristic is `ceil(-40/log(max_pole_radius))`, not a proven
arbitrary-input settling bound. These readiness times are distinct from group
delay, step response, and application latency. The common 64-second pre-roll
prevents scoring one candidate before its declared startup completes.
[Existing validity contract](109-streaming-analytic-band.md).

The [focused contract test](../../runtime-core/tests/analytic_bank_alias_contract.rs)
passes all four cases. It requires the intentionally unsafe parent rate to
reproduce the false component, rather than expecting a downstream filter to
repair information already lost. It checks the physical coefficient scale,
conjugated alias phase, integer rate relationships, completed warmup, preserved
160 Hz output at 800 Hz, and rejection of its unsupported 40 Hz component.

Diagnostic tolerances are absolute acoustic-branch complex error below 0.0003,
desired-component relative complex error below 0.002, desired phase error below
0.002 rad, protected-parent coherent false-component energy below 10⁻¹², and
protected-parent 40 Hz child RMS below −65 dB relative to the expected beat.
These are regression criteria for this source. They do not certify arbitrary
PCM, perceptual consonance, useful rhythm selection, live callback cost,
continuous-frequency rejection, or an expanded ERB bank.

## Reproduction and exact provenance

Run from the repository root:

```sh
cargo test --locked --release -p runtime_core --features experimental-analytic-band --test analytic_bank_alias_contract
cargo run --locked --release -p runtime_core --features experimental-analytic-band --example analytic_bank_alias_probe -- target/analytic-bank-alias-probe.json
```

The report embeds hashes of the executed source and the unchanged coefficient
reference. All recorded source hashes matched the working files when this
capture was copied. The compact committed JSON preserves every field and
number from the native output; no timings or generated PCM are embedded.

| Source | SHA-256 |
|---|---|
| `runtime-core/src/analytic_band.rs` | `e89bd3a68276ba1e5b0540654c6098be8a0b407c18b023cdeec9bd36570394a7` |
| `runtime-core/src/analytic_bank.rs` | `0c84b02ae95b28cd520b9b652da5ceb2d0692ae7b1e2d60e0d98bf33e049b702` |
| `runtime-core/tests/support/analytic_bank_alias_fixture.rs` | `1e9a70d788867a34f2b6c890e2fc69908c55b57123c33dd33855e28c366f9230` |
| `runtime-core/examples/analytic_bank_alias_probe.rs` | `29de3dc9c27386603de06f9f905f3624d375d4c09c3141fa029da30f6eeab9de` |
| `runtime-core/tests/support/analytic_band_fixture.rs` | `5c6ff7f24ac842482318f63cce0d0965cb2497306405816adc22c1b3079ef39c` |
| `Cargo.lock` | `3cf65f4cde80309479b107ac61765a893da99bb37e0873b53cc7947af22c36a1` |
| `runtime-core/tests/fixtures/analytic-band-reference.json` | `c5ecfc84588e43e5781204d9d5c6424559fe1bfa1fb480815441b20e10262909` |

## Next bounded layout criteria

The next engineering experiment can use the existing
[ERB layout helper](109-erb-layout.md) with 48 kHz input, 80–12,000 Hz center
bounds, one-ERB spacing, and a 64-channel allocation limit. This yields 35
centers, ending near 11,752.598 Hz. It is a proposed characterization layout,
not an accepted auditory resolution or coverage choice.

1. Declare kernel pass and stop edges separately from nominal auditory ERB.
   A first policy can use pass half-width \(B=\operatorname{ERB}_N(f_c)/2\)
   and stop edge \(S=1.5B\), retaining the existing Kaiser and elliptic
   design families. Report measured full ENBW, −3 dB width and overlap rather
   than describing nominal ERB as the measured filter width.
2. Choose each parent decimation from exact divisors of the root sample rate
   whenever it has children. The existing \(F_p\ge8B\) rate rule provides
   nominal room for squaring when \(S=1.5B\), because \(F_p/2\ge4B>2S\).
   Implement it as the largest divisor meeting that rate, not arbitrary
   `floor(root_rate/(8B))` followed by a rounded child rate.
3. Treat \(F_p>4S\) as a support condition for an ideal complex signal
   bounded to \([-S,S]\): its power can occupy \([-2S,2S]\). Real FIR/SOS
   stopbands have residual tails, so a nominal stop edge is not compact
   support. Measure own-image leakage, all relevant folded regions, and
   nonlinear cross-products under declared input and interferer levels.
4. Measure child DC leakage, negative modulation images, desired complex
   coefficients and residual RMS at the actual parent rates. Include weak
   modulation on strong carriers. A fixed absolute stopband attenuation is
   not an equal relative error budget for every modulation depth.
5. Keep startup readiness, passband group-delay range, step settling and
   availability-time error separate. Benchmark the actual expanded bank,
   including mixing, allocation and output delivery. The previous small-bank
   timings and illustrative 200 ms DC-delay comparison do not establish its
   latency or cost.

The current `AnalyticBandConfig` supplies coefficients but no certified
effective support, input-level bound or allowable leakage budget. This
experiment therefore supplies a counterexample and measurable design criteria;
it does not justify silently rejecting existing configurations through a new
production guard. Perceptual and real-music utility remain separate evidence.
