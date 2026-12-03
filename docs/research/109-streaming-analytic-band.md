# Opt-in streaming analytic band

Issue: [#109](https://github.com/rhythmatician/FractalSync/issues/109).
Preceding experiment: [filter comparison, PR #363](https://github.com/rhythmatician/FractalSync/pull/363).

## Purpose and boundary

The [Rust implementation](../../runtime-core/src/analytic_band.rs) supplies one
stateful pipeline for real input, complex demodulation, selectable FIR or SOS
filtering, and integer decimation. Native code and the [WASM binding](../../wasm-orbit/src/analytic_band.rs)
call that complete pipeline. Filter choice does not change the transport API.

Both crates gate it behind `experimental-analytic-band`, which is absent from
default features. It is an independent experiment, with Rust-owned version
`ANALYTIC_BAND_VERSION = "analytic-band/1"`. The feature does not connect to
AnalysisTimebase, CycleBank, AudioActivation, model inputs, or the browser audio
graph. Existing feature, controller, analysis and CycleBank version contracts
therefore retain their meanings. The new independent reference vectors and
compiled-WASM replay test this API without changing production golden vectors.

The preceding comparison found that retuning CycleBank's two identical poles
does not provide the broad-band reference's selectivity. This experiment makes
the FIR and elliptic SOS candidates available behind the same streaming seam;
it does not select a final filter or claim perceptual acceptance.

## Configuration and filtering

`AnalyticBandConfig` explicitly supplies:

| Field | Meaning |
|---|---|
| `source_sample_rate: u32` | Rate for which the supplied coefficients are intended. |
| `center_hz: f64` | Mixer center, finite and in `[0, fs/2)`. |
| `decimation: u32` | Positive integer source-to-output factor `D`. |
| `decimation_phase: u32` | Retained relative source index modulo `D`, in `[0, D)`. |
| `min_magnitude: f64` | Nonnegative, finite floor for reporting usable phase. |
| `kernel` | `Fir { taps }` or `Sos { sections, warmup_samples }`. |

There are no implicit design defaults. The caller supplies real filter
coefficients; the primitive does not implement an online FIR/elliptic designer.
The [committed reference fixture](../../runtime-core/tests/fixtures/analytic-band-reference.json)
contains the seven evaluated Kaiser FIR and elliptic SOS designs from the
comparison: 44.1, 48 and 96 kHz acoustic bands at `(1000, 100)` and
`(20000, 1000)` Hz center/nominal half-width, plus an 800 Hz modulation stream
at `(40, 10)` Hz. These are test inputs, not a production preset bank.

FIR taps are causal `h[0]..h[L-1]`. Every input updates a persistent ring buffer,
but convolution is evaluated only for retained outputs. Exactly symmetric taps
use paired history samples; arbitrary finite FIR taps use direct convolution.
Even-length symmetric FIRs are supported, including their half-sample delay.

SOS sections use numerator `b[0..2]` and denominator `a[0..2]` in powers of
`z^-1`. Rust normalizes by nonzero `a[0]`, rejects nonfinite normalized
coefficients, and checks strict second-order stability with the real Jury
conditions. Each section has two persistent complex states and uses transposed
direct form II. All source samples advance those states, including samples
whose outputs are discarded by decimation.

Validation establishes numerical shape and section stability. It does **not**
certify a passband, image rejection, anti-alias rejection, unity gain, or a
latency target for arbitrary caller-supplied coefficients. Those properties
must be established for each design, including after nonlinear envelope
formation and subsequent rate changes.

## Source clock, oscillator and availability

The first accepted nonempty block establishes source origin `o`. For a source
sample at inclusive index `n`, the mixer is

\[
m[n] = 2 x[n]\exp\left(-i\,2\pi f_c\frac{n-o}{f_s}\right).
\]

Rust evaluates the causal low-pass result and emits it when

\[
(n-o)\bmod D = p,
\]

where `p` is `decimation_phase`. The oscillator begins at one, advances once
per source sample, and is renormalized every 4,096 segment samples. Its
maintenance schedule is independent of block boundaries. Absolute `u64`
positions never enter floating-point oscillator arithmetic.

Each `AnalyticBandSample` carries the complex coefficient, exact
`source_sample_index`, `stream_epoch`, `phase_origin_source_frame`,
`history_ready`, and `phase_valid`. The source index is the **inclusive sample
that made the result available**. Existing `AnalysisTick.sample_index` instead
names an exclusive canonical hop boundary; these conventions must not be
interchanged during future integration.

There is no silent delay correction. Diagnostics report `Constant { samples:
(L-1)/2 }` for symmetric FIRs and `FrequencyDependent` for other FIRs and SOS.
This describes the complex low-pass response. Availability stays at `n`; a
delayed baseband phase/envelope reference is a separate interpretation.

The epoch counter belongs to this independent instance. Its number is not an
alias for an independently running AnalysisTimebase's counter. Future pipeline
integration must arrange common source discontinuities explicitly.

## Continuity and failure semantics

The API is:

```rust
AnalyticBand::new(config) -> Result<AnalyticBand, AnalyticBandError>
band.ingest(samples: &[f64], source_rate: u32, source_start: u64)
    -> Result<Vec<AnalyticBandSample>, AnalyticBandError>
band.ingest_into(samples, source_rate, source_start, &mut output)
    -> Result<(), AnalyticBandError>
band.reset() -> Result<(), AnalyticBandError>
band.reconfigure(config) -> Result<(), AnalyticBandError>
band.config()
band.diagnostics()
```

`ingest_into` appends to a caller-owned buffer so native callers can reuse
output storage. The WASM binding returns an array of records. Input samples
are `f64` to support real modulation streams as well as converted PCM.

| Event | Behavior |
|---|---|
| Arbitrary first source frame | Establish that frame as oscillator/decimation origin; no leading zeros are invented. |
| Contiguous next block | Continue all filter, oscillator and schedule state. |
| Forward source gap | Increment epoch, clear history, reanchor at the new first frame. |
| Overlap or duplicate block | Reject before consuming input. |
| Wrong source rate | Reject nonempty input; rate changes require a new validated configuration. |
| Empty block | Complete no-op, including ignored representable source metadata. |
| Explicit reset | Increment epoch, clear all temporal state, accept a new origin on the next nonempty block. |
| Valid reconfiguration | Validate/build replacement first, then advance epoch and clear state. |
| Invalid configuration or block | Return an error without changing state or appending outputs. |
| Nonfinite arithmetic after valid input | Discard this block's appended outputs, latch a fault, require reset/reconfiguration. |

The entire block is checked for finite samples, representable exclusive end,
rate and continuity before any gap reset or consumption. This makes validation
errors atomic even when an invalid block would otherwise declare a gap.
Arithmetic overflow is a separate failure class: finite inputs and stable
sections with extreme gains can still overflow. It is deliberately not a
transactional operation. On that fault, block counters are not committed, but
a new origin or gap epoch may already be established. No further nonempty
input is accepted until recovery. Missing source audio and unobserved filter
tails are never synthesized.

## Startup and weak evidence

FIR `history_ready` becomes true after `L` actual samples since the segment
started, at the first retained output on or after that boundary. Initial
zero-padded outputs still exist but are marked unready.

SOS `history_ready` means that the positive, explicitly configured
`warmup_samples` count has elapsed. An IIR has infinite support, so this is a
declared evaluation criterion rather than an exact full-history timestamp or
a universal error bound. The reference fixture uses its recorded conservative
pole-decay horizon for oracle comparisons; this horizon is neither the filter's
group delay nor a proposed production startup requirement.

`phase_valid = history_ready && magnitude > min_magnitude`. Warmed silence
therefore has complete history and invalid phase. This flag only states that
the declared history/magnitude conditions are satisfied. It does not establish
spectral isolation, rhythmic confidence, or a calibrated phase uncertainty.

## WASM transport

`wasm-orbit` forwards the feature and exposes `AnalyticBand`. Configuration is
JSON, with coefficient arrays and ordinary `u32` configuration fields.
Source-frame arguments and every returned `u64` identity/counter use JavaScript
`bigint`. The wrapper validates range/type before narrowing, avoiding the
modulo wrapping of unchecked integer ABI conversion. Rust owns the exported
TypeScript record declarations beside the binding.

```javascript
const band = new wasm.AnalyticBand(JSON.stringify(config));
const coefficients = band.ingest(
  Float64Array.from(pcm),
  config.source_sample_rate,
  sourceStartBigInt,
);
```

Maintain the source position as a BigInt from the start. Converting an already
rounded JavaScript Number to BigInt cannot restore lost sample identity.
The adapter does not reconstruct phase, timestamps, decimation or validity.

## Verification and reproduction

The [contract suite](../../runtime-core/tests/analytic_band_contract.rs) covers
all decimation phases for several factors, arbitrary chunks, oscillator
maintenance boundaries, independent FIR/SOS oracles, large source positions,
startup/weak-evidence flags, reset/gap/rate transitions, invalid input
transactionality, numerical-fault recovery, and future-sample causality.

The [reference suite](../../runtime-core/tests/test_analytic_band_reference.rs)
uses independent SciPy outputs for all seven profiles and both kernels,
including startup, mixed tones, changing AM, silence, an alias probe and a
second-stage squared-envelope fixture. The adjacent offline generator and
requirements record NumPy/SciPy versions and a source hash. The fixture is
outside every training/runtime import path.

```bash
cargo test --locked --release -p runtime_core --features experimental-analytic-band --test analytic_band_contract --test test_analytic_band_reference
cargo run --locked --release -p runtime_core --features experimental-analytic-band --example analytic_band_replay -- target/analytic-band-replay.json --timings
```

The example produces native expected records for the same sequence of
ingestion, reset and reconfiguration operations consumed by the WASM checker.
Exact `u64` fields are decimal strings in the transient replay JSON so JSON
parsing cannot round them before the comparison. The optional `--timings`
adds benchmark inputs and native results; omit it for deterministic CI replay.

The current lockfile pins `wasm-bindgen` to 0.2.108. Use the matching CLI (the
workflow derives its version directly from `Cargo.lock`):

```bash
rustup target add wasm32-unknown-unknown
cargo install --locked wasm-bindgen-cli --version 0.2.108
cargo build --locked --release -p orbit-synth-wasm --target wasm32-unknown-unknown --features experimental-analytic-band
wasm-bindgen --target nodejs --out-dir target/analytic-band-wasm target/wasm32-unknown-unknown/release/orbit_synth_wasm.wasm
node scripts/check_analytic_band_wasm.cjs target/analytic-band-wasm/orbit_synth_wasm.js target/analytic-band-replay.json --timings
```

The [CI workflow](../../.github/workflows/analytic-band.yml) runs the native
contracts/reference checks, generates replay records, verifies that the default
WASM build has no `AnalyticBand` export, then executes the feature-enabled
compiled module against the native replay. Timing is diagnostic and has no
machine-dependent CI threshold.

## Captured result

The [compact result artifact](109-streaming-analytic-band-results.json) records
the source hashes, lockfile hash, native/WASM provenance and every timing
repetition. The 36.5 MB generated replay remains a transient build output.

All 15 native contract tests and three reference tests passed. The seven
profiles supply 1,336 independent complex checkpoints across 14 filter streams;
their maximum SciPy discrepancy was `3.346e-12` (test tolerance `2e-9`).
Another 170 checkpoints test recursive startup/transient composition. That
three-second recursive fixture does not reach the modulation SOS's configured
11,253-sample warmup; it does not establish a settled recursive measurement.
The standalone modulation profile does cross its warmup boundary. The 14
selected alias probes are regression checks, not a new full-stopband sweep.

Compiled WASM replay passed 15 cases, 2,668 operations and 26,666 output samples,
including 5,986 sample identities above `2^53`. Maximum native/WASM complex
discrepancy was `1.044e-12`; indices and status flags matched exactly. Eleven
additional binding-level rejection/reconfiguration checks preserved state.
The feature-off WASM build exported no `AnalyticBand`. The architecture
guardrail also passed.

Representative median costs at 48 kHz input, 1 kHz center and nominal ±100 Hz,
with 128-sample ingestion blocks, were:

| Kernel | Native, reused output | Native, allocated output | Node WASM, returned records |
|---|---:|---:|---:|
| FIR | 60.84 ns/input | 60.82 ns/input | 140.89 ns/input |
| Elliptic SOS | 22.17 ns/input | 21.34 ns/input | 42.75 ns/input |

Native measurements include input validation, mixing, persistent filtering,
decimation, output metadata and checksum consumption. The WASM measurements
also include PCM transfer and record serialization. Construction, coefficient
design, input synthesis and source decoding are outside the timed regions.
Native and WASM benchmark counts/checksums were compared, with maximum checksum
discrepancy `6.253e-12`.

These are seven-repetition measurements on a shared AMD EPYC 9V74 Linux host,
using Rust 1.100.1 and Node 24.22.3, without affinity or clock locking. Their
scope differs from the preceding experiment's pre-demodulated filter-only
kernel timings. They support comparing these two implementations under the
same streaming transport, not extrapolating whole-bank browser throughput.

## Remaining integration decisions

Promotion still requires an explicit latency/distortion budget, a justified
SOS startup criterion, alias accounting for each chosen band and nonlinear
stage, propagation of upstream validity through recursive analysis, and a
small complete bank measured in the target browser. The present
Node WASM test exercises compiled bindings and transport; it is not an
AudioWorklet/rendering/decode or browser scheduling benchmark. No online
coefficient designer, multiband orchestration, UI routing, or model-input
contract is introduced by this primitive.
