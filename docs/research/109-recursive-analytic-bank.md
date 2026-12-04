# Small analytic bank with propagated startup validity

This document records the v1 experiment. See
[parallel modulation children](109-parallel-modulation-bank.md) for the v2
implementation and migration; the measurements below retain their original
five-filter topology and meaning.

Issue [#109](https://github.com/rhythmatician/FractalSync/issues/109), extending
[PR #368](https://github.com/rhythmatician/FractalSync/pull/368). The original
[single-band implementation and measurements](https://github.com/rhythmatician/FractalSync/blob/9b155e36e0d0903254e2bcf2af2f4ada01fa9ade/docs/research/109-streaming-analytic-band.md)
remain a separate captured baseline.

## What this adds

`runtime_core::analytic_bank::AnalyticBank` composes the existing
`AnalyticBand` pipeline into a flat vector of acoustic channels, each with at
most one squared-envelope modulation child. Both are behind the existing
`experimental-analytic-band` feature. A single ingestion call owns the root
transport, runs every branch and returns exact source-clock outputs. The bank
has its own version, `analytic-bank/1`; the single-band API remains unchanged.

The evaluation uses three acoustic channels at 48 kHz: 1 kHz and 4 kHz with
nominal half-width 100 Hz, and 20 kHz with half-width 1 kHz. The first two feed
40 Hz modulation bands with half-width 10 Hz. The high-frequency channel has
no modulation child. This is five filter instances with mixed output rates,
without introducing a general graph or routing framework.

```mermaid
flowchart TD
    PCM["48 kHz PCM"] --> A["1 kHz acoustic band"]
    PCM --> B["4 kHz acoustic band"]
    PCM --> C["20 kHz acoustic band"]
    A -->|"Ready squared envelope"| M1["40 Hz modulation"]
    B -->|"Ready squared envelope"| M2["40 Hz modulation"]
```

Configuration supplies the root sample rate and ordered channels:

```text
AnalyticBankConfig {
    source_sample_rate,
    channels: [
        { acoustic: AnalyticBandConfig, modulation: Some(AnalyticBandConfig) },
        { acoustic: AnalyticBandConfig, modulation: None },
        ...
    ]
}
```

Channel position is its stable identity within an epoch. Native and WASM APIs
expose `new`, `ingest`, `reset`, `reconfigure`, `config`, and `diagnostics`.
The browser calls the entire Rust pipeline; it does not reconstruct power,
validity, decimation, sample clocks, or reset behavior.

## Validity through the nonlinear stage

Before an acoustic coefficient has `history_ready == true`, the bank supplies
no sample to its modulation child. It does not fill the missing prefix with
zero power. The first ready coefficient establishes the child's source origin;
the child then builds its own history exclusively from eligible observations.

After that point, every finite squared magnitude is consumed, including zero
power during silence. Acoustic `phase_valid` is deliberately not a gate:
undefined phase at zero magnitude does not invalidate a known zero power.
Gating on phase would puncture the envelope clock and turn quiet passages into
fabricated discontinuities.

Consequently a modulation output marked `history_ready` has met both stages'
startup criteria. FIR criteria refer to finite actual history; SOS criteria
remain the explicitly configured warmup counts, not universal transient-error
certificates. Neither readiness nor magnitude-based phase validity certifies
spectral isolation or perceptual confidence.

Root gaps, explicit resets and reconfiguration clear both stages together.
There is no arbitrary per-sample validity-mask API in this increment, because
single-band history readiness is monotonic within each continuous segment.
Nonfinite power is a numerical fault for the whole bank, not a skipped sample.

## Exact nested sample identities

Let the root source origin be `O`, the acoustic decimation be `D1`, and its
phase be `p1`. Acoustic output ordinal `j` corresponds to root sample

\[
n = O + p_1 + D_1 j.
\]

The bank passes `j`, including the suppressed startup ordinals, as the child's
input index. If `j0` is the first eligible ordinal, the child starts at `j0`.
With child decimation `D2` and phase `p2`, its retained root grid is

\[
n_k = O + p_1 + D_1(j_0 + p_2 + kD_2).
\]

Both availability and phase-origin indices are mapped back with checked
integer arithmetic. All published acoustic and modulation samples use the root
source clock and the bank-owned epoch. The WASM interface transports those
identities as checked BigInts, including indices above `2^53`.

Diagnostic child state is explicitly named `modulation_on_envelope_clock`:
those debug counters and positions use the acoustic-output clock, not root
positions. Internal per-filter epochs are not external stream identities.

Different kernels may first become ready at different times and therefore
establish different child oscillator origins and output grids. Raw complex
coefficients cannot be compared without respecting those origins. The
evaluation aligns each coefficient to its documented source/phase convention;
it does not invent input to force equal startup times.

The single-band rate is an integer `u32`. A channel with a child therefore
requires `root_rate % D1 == 0` and child rate exactly `root_rate / D1`.
Fractional rates are rejected for that composition, without rounding or hidden
resampling. Acoustic-only channels retain support for fractional output rates.

## Bank-wide transport and faults

The complete incoming block is checked for source rate, overlap, finite input,
exclusive-end overflow and prospective epoch overflow before any channel
advances. Invalid input or invalid reconfiguration leaves every branch intact.
An empty call preserves all state and returns the same channel layout with
empty sample vectors.

After processing begins, arithmetic failure in any branch, nonfinite derived
power, or an internal allocation/processing failure aborts the entire bank
block. No partial channel output is published, and the bank refuses further
nonempty input until reset or reconfiguration. This is explicitly a fault
state, not a promise of rollback after partially completed arithmetic.

Each stage retains its own delay metadata. No single corrected timestamp is
assigned through the nonlinear squared-envelope transformation. Numeric
configuration validation also does not establish adequate anti-alias
protection: power formation can double envelope bandwidth, and a downstream
filter cannot remove aliases already created upstream.

## Evaluation design

The compared policies are all-FIR, all-SOS, and FIR acoustic filtering with SOS
modulation filtering. They share the same five-node topology and source PCM.
The mixed policy isolates whether preserving acoustic-envelope phase is useful
while avoiding the long FIR modulation delay.

The synthetic input has a common 16-second steady pre-roll, followed by
held-out steady modulation, a modulation-frequency chirp/change, a depth step,
silence and resumed audio. It includes separate carriers and selected alias
probes. Every scored region and phase convention is recorded explicitly in
the generated evaluation artifact.

The sum of the stages' DC group delays is reported as a diagnostic proxy,
alongside measured phase/amplitude errors and transient behavior. A provisional
200 ms DC-delay budget is an experimental comparison threshold, not a product
requirement or an end-to-end time-delay theorem for the nonlinear cascade.
Steady-state accuracy, time-varying distortion and settling are separate
measurements; no policy is accepted solely because it passes the delay budget.

The previous single-band fixtures and results are preserved. The new bank
oracle starts modulation only after upstream readiness and includes fully
warmed recursive outputs. It therefore tests the composition implemented here,
rather than relabeling the earlier raw-startup recursion fixture.

## Measured filter tradeoffs

The [local native/Node capture](109-recursive-analytic-bank-local-results.json)
contains the full evaluation, source hashes, checks and timing repetitions.
The deterministic signal metrics below use the first acoustic/modulation pair,
except the rejected 8 Hz measurement, which uses the second pair.

| Measurement | FIR / FIR | SOS / SOS | FIR / SOS |
| --- | ---: | ---: | ---: |
| Sum of DC group delays | 552.69 ms | 90.41 ms | 132.37 ms |
| Acoustic group delay at 40 Hz + modulation DC delay | 552.69 ms | 91.42 ms | 132.37 ms |
| First history-ready child output | 1.117 s | 15.472 s | 14.167 s |
| Steady 40 Hz relative amplitude error | 0.000317% | 0.00664% | 0.00630% |
| Rejected 8 Hz envelope RMS relative to the 40 Hz target | −94.19 dB | −74.07 dB | −74.06 dB |
| Delay-aligned acoustic chirp complex NRMSE | 0.00814% | 5.497% | 0.00814% |
| Delay-aligned modulation chirp complex NRMSE | 0.508% | 1.453% | 1.477% |
| Depth-step first 50% response | 554.17 ms | 109.17 ms | 141.67 ms |
| Depth-step overshoot relative to increment | 7.80% | 19.62% | 18.96% |
| Depth-step settling within 1% of increment | 729.17 ms | 809.17 ms | 854.17 ms |

Startup readiness is measured from an initially empty pipeline and is separate
from group delay or step response. The long SOS readiness horizons inherit the
earlier conservative configured warmup counts. Those counts are explicit
experimental criteria, not a minimum latency implied by the recursive kernel.
The common 16-second pre-roll makes every policy ready before scoring begins.

Each policy is scored at its own exact root timestamps. The acoustic chirp
metric removes only the known input carrier phase and aligns the target by the
acoustic DC group delay; its normalization is the 0.06 modulation depth.
The modulation chirp metric removes the known child-origin phase and the
acoustic transfer phase at 40 Hz, then shifts the complete time-varying target
by the acoustic group delay at 40 Hz plus modulation DC delay. Its normalization
is the 0.024 target amplitude. Neither metric corrects gain. The reported
modulation phase oracle is specific to this known synthetic source, not a
general runtime phase estimator. The capture also retains availability-time
errors without delay alignment. Those availability-time acoustic errors should
not establish a general recency advantage: the 50.1875 ms FIR delay happens to
be close to two periods of this particular 40 Hz modulation stimulus.

Step response is sampled on a 12.5 ms output grid. Overshoot and settling use
the measured pre/post step increment, not the total post-step magnitude.
The settling observation ends at 24 seconds; a missing settling value would
mean the criterion was not met within that window. The 8 Hz rejection figure
includes the power harmonic, DC leakage and the selected alias-probe residuals;
it is not a sweep of the continuous stopband.

For this workload, all-SOS offers the smallest delay and lowest measured compute
cost, while all-FIR preserves the acoustic waveform and reduces modulation
chirp error and overshoot. The hybrid retains the same acoustic coefficients as
all-FIR and substantially lowers the modulation delay. It still inherits the
SOS modulation ringing and conservative child warmup. Its acoustic fidelity
improvement over all-SOS is real in this fixture; the modulation-only metrics
do not establish a corresponding improvement. This leaves a measured tradeoff
between the acoustic phase fidelity and the delay/cost of the recursive path,
without selecting a production policy.

## Actual browser capture

The [dedicated CI job](https://github.com/rhythmatician/FractalSync/actions/runs/47079705004/job/144160098048)
passed all native, Node and Chromium checks. The
[complete browser result](109-recursive-analytic-bank-browser-results.json)
records a clean checkout of the GitHub test merge
[`35a80a0`](https://github.com/rhythmatician/FractalSync/commit/35a80a0c1a7b1acc05fa3751ec9b0426180dd7db),
which includes implementation commit
[`45f9433`](https://github.com/rhythmatician/FractalSync/commit/45f94338e9e973b32ef0967222eb953559313fef).
All seven recorded source hashes match the published source files. The PCM
digest also matches the local capture exactly. Browser and native timings below
come from the same CI job and machine.

The host reported AMD EPYC 9V74, Linux x64 and four browser-visible logical
processors. It ran headless Chromium `158.0.8127.36`, Playwright `1.62.1` and
Node `22.23.5`, with cross-origin isolation enabled.

| Policy | Native median ns/root input | Browser median ns/root input | Browser range across seven runs |
| --- | ---: | ---: | ---: |
| FIR / FIR | 182.33 | 337.89 | 335.73–357.30 |
| SOS / SOS | 67.61 | 188.25 | 185.85–191.23 |
| FIR / SOS | 181.42 | 340.25 | 336.07–346.22 |

Each policy consumes the same 28-second, 1,344,000-sample source in 128-sample
blocks, with one unmeasured warmup run and seven recorded repetitions. Timings
cover the public bank ingestion path, all active stages, output allocation,
source identities and count/complex-sum consumption. WASM timings additionally
include PCM transfer and result serialization. Construction and source
generation are excluded; native per-call timers are included. These are whole
pipeline measurements, not isolated kernel instruction costs.

All-SOS is cheaper in both hosts. The two FIR-containing policies have nearly
the same cost in this capture; replacing only the modulation kernels does not
produce a meaningful whole-bank saving here. The browser/native ratio includes
binding, allocation and host differences and should not be interpreted as a
standalone code-generation penalty. The full result retains every repetition;
there is no CI timing pass/fail threshold.

Browser replay covers the same operation/count/identity checks as Node. Its
maximum selected complex difference from native is
`4.134470543704083e-13`; maximum aggregate checksum difference is
`1.2585587683133781e-8`, within the declared count-scaled tolerance. The run
validates exact sample clocks and flags at the checked samples and all output
counts/checksums. It does not claim pairwise comparison of every coefficient.

The separate local native/Node record predates the source commit and truthfully
records a dirty checkout. Its recorded DSP, wrapper and harness hashes were
verified against the published files. It remains useful provenance, but its
timings are not used in the same-machine browser table above.

## Verification and reproduction

The combined native suites contain 32 passing tests: 18 from the original
primitive and 14 for this bank increment. Maximum complex discrepancy from the
independent bank SciPy oracle is `9.439732177724371e-11`. Local compiled Node
WASM replay covers three policies, 45 operations and 17,355 ingestion calls.
Counts/checksums account for 921,606 acoustic and 14,592 modulation outputs;
sparse sample checkpoints agree with native to `3.9265812823430224e-13`.
58,304 selected sample identities are above `2^53`, and 11 binding rejection
cases preserve state. Counts, integer identities and flags compare exactly.

The independent bank contract suite checks multi-channel chunk invariance,
nested phase combinations, exact root positions above `2^53` and near
`u64::MAX`, an analytical FIR startup oracle, silence continuity, atomic
rejections, whole-bank reset/reconfiguration and fault recovery, and causality.

```bash
cargo test --locked --release -p runtime_core --features experimental-analytic-band --test analytic_bank_contract --test test_analytic_bank_reference
cargo run --locked --release -p runtime_core --features experimental-analytic-band --example analytic_bank_evaluation -- target/analytic-bank-replay.json --timings
```

Browser measurements use a compiled web-target WASM package and the same
Rust-generated PCM/replay records as native and Node checks. They measure
offline main-thread ingestion, copying and result delivery. They do not certify
AudioWorklet deadlines, renderer coexistence, source decoding, or the user's
target computer. The exact browser/version, workload, all timing repetitions,
source hashes and WASM hash belong in the result artifact.

The default-feature check and single-band native/WASM gates remain in CI;
bank gates are additional. The experiment remains outside production audio,
CycleBank tracking, GUI routing and model inputs.
