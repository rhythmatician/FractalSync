# Parallel modulation children in analytic-bank/2

Implementation increment for [#109](https://github.com/rhythmatician/FractalSync/issues/109).
The bank remains opt-in under `experimental-analytic-band`. It does not change
the production feature extractor, CycleBank, Player tensors, or native project
replay. [The v1 experiment](109-recursive-analytic-bank.md) and its recorded
numerical/browser results remain historical evidence.

## What changed

Each acoustic channel can now feed any explicitly configured number of parallel
modulation filters. The parent is evaluated once and its finite squared envelope
is computed once per block. Every child consumes that same history-ready power
stream, with its own center, kernel, warmup, decimation and decimation phase.
This permits several temporal scales to be measured within one acoustic band
without duplicating its acoustic filter or introducing an arbitrary DSP graph.

The contract is `analytic-bank/2`, with these canonical shapes:

| Field | v1 | v2 |
| --- | --- | --- |
| Channel config `modulation` | One config or null | Ordered array of configs |
| Channel output `modulation` | Flat sample vector | One sample vector per configured child |
| `modulation_on_envelope_clock` | One diagnostic record or null | One diagnostic record per configured child |

The JSON constructor and reconfiguration parser accept the old object/null
configuration as one/zero children. Serialization always produces v2 arrays.
Rust callers migrate `Some(config)` to `vec![config]` and `None` to `vec![]`.
Consumers must inspect the version and use the new nested output shape; this is
not a claim that a v1 output consumer can read v2 unchanged. Child order is an
identity only within a bank epoch, not a persistent musical source identity.

An empty call preserves every configured child, with an empty sample vector
for each. A channel with no children returns an empty child array and never
computes squared power unnecessarily.

## Preserved timing and failure contracts

Children begin at the first actual history-ready parent output, without invented
startup history. They continue through finite zero power and weak carrier phase.
`phase_valid` is not a gate for whether power exists. Different children become
ready and emit at different times, but each uses the same observed parent origin.

For root origin `O`, parent decimation `D1` and phase `p1`, first eligible parent
ordinal `j0`, and child-specific decimation `D2` and phase `p2`, the retained
root positions remain

\[
n_k = O + p_1 + D_1(j_0+p_2+kD_2).
\]

Public positions and phase origins use checked integer arithmetic and root-clock
`u64` values, transported as BigInts in WASM. Child diagnostics explicitly use
the envelope-input clock. Filters retain their individual delay metadata; the
bank does not assign a single corrected timestamp through the nonlinear stage.

Input/configuration validation is atomic across all siblings. A processing
failure in any child discards the whole public block and latches the bank-wide
fault until reset or reconfiguration. It does not promise arithmetic rollback.
Root gaps and explicit resets clear all children together.

## Verification

The existing independent SciPy fixture and previously recorded result JSONs are
unchanged. Its consumer now reads the one-child v2 shape and continues to check
the same numerical values and root-clock identities.

The bank contract suite includes a parent with three different children and
checks isolated-branch equivalence, arbitrary transport partitions, causal
prefixes, independent clock/readiness oracles, silence, gap/reset behavior,
invalid later-sibling reconfiguration and a numerical fault in a later sibling.
Origins above `2^53` and near `u64::MAX` exercise exact mapping.

The native replay schema is now `analytic-bank-replay/2`. It retains the three
original numerical policies and adds parallel-child and legacy-input cases.
The shared Node/browser checker traverses every child and compares configuration,
sample identities, readiness, selected complex coefficients and aggregate sums.

The implementation run passed 19 native bank contract tests and the independent
SciPy reference test. The compiled Node WASM replay passed all five cases and 53
operations across 24,578 ingestions, accounting for 966,406 acoustic outputs and
26,126 modulation outputs. It checked 92,861 identities above `2^53` and 11
state-preserving transport rejections. Maximum selected coefficient discrepancy
was `3.93e-13`; maximum aggregate discrepancy was `8.15e-10`, within the existing
declared tolerances. The three original policy evaluation records and PCM hash
were exactly equal to the historical v1 local capture. This run used Rust
1.100.1, wasm-bindgen 0.2.108, and Node 24.22.3. It was a Node parity run, not a
new browser timing measurement.

Reproduction commands, with the repository's locked dependencies:

```sh
cargo test --locked --release -p runtime_core --features experimental-analytic-band --test analytic_bank_contract --test test_analytic_bank_reference
cargo run --locked --release -p runtime_core --features experimental-analytic-band --example analytic_bank_evaluation -- target/analytic-bank-v2-replay.json
cargo build --locked --release -p orbit-synth-wasm --target wasm32-unknown-unknown --features experimental-analytic-band
wasm-bindgen --target nodejs --out-dir target/analytic-bank-v2-wasm target/wasm32-unknown-unknown/release/orbit_synth_wasm.wasm
node scripts/check_analytic_bank_node.mjs target/analytic-bank-v2-wasm/orbit_synth_wasm.js target/analytic-bank-v2-replay.json target/analytic-bank-v2-node-results.json
```

Use the `wasm-bindgen` CLI version pinned by `Cargo.lock`. These checks establish
composition and compiled binding parity, not real-time callback deadlines or
perceptual validity. The previous five-filter timing measurements do not measure
the cost of an expanded bank.

## Remaining auditory work

Filter coefficients and decimation remain explicit. Numerical validity does not
establish passband isolation, image rejection or alias suppression. Forming
power can double envelope bandwidth; a downstream child cannot undo aliases
already created at the parent output rate.

ERB center spacing is separate from actual kernel bandwidth. Before using the
bank as an auditory front end, compare measured kernel bandwidth/selectivity,
latency, phase dispersion, transient behavior and cost on controlled and real
audio. Acoustic harmonicity and modulation relationships need their own evidence.
The complex output is demodulated baseband, so a stationary argument alone does
not establish a rational relationship between the original carriers.
