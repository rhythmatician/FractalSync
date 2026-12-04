# Native rhythm: memory profile comparison

## Decision and scope

The new temporal provider uses `q_cycles = 1` as its response candidate while
the existing `canonical.temporal-modes` provider keeps its original recipe.
Shorter resonator memory materially improves the controlled rate-transition
results. It does not establish current support: even the `q = 1` bank remains
selected through 2.752 seconds of a four-second zero-PCM interruption.
Qualification against recent input is a separate acceptance boundary.
The [complete recent-provider evaluation](326-recent-temporal-evidence.md)
includes that qualification and the fixed support controls. Its shared-carrier
failure keeps the profile explicitly opt-in; the default remains legacy.

The [compact capture](data/326-rhythm-memory-profile.json) contains all ten
diagnostic variants, all case/window counts, selected-only errors, calibration
statistics, recovery stamps, input hashes, and implementation hashes. The
raw-frequency `q = 4` metrics reproduce the
[published baseline](326-rhythm-source-characterization.md) exactly. All ten
variants received the same seven PCM recordings and nine authored selectors.
No new support qualification was applied in these captures.

## Fixed experiment

The original 36-second stationary, dual-rate, interruption, step, chirp, tone,
and silence controls remain unchanged. Analysis uses the actual canonical PCM
pipeline at 48 kHz with 1024-sample hops. Each profile changes only `q_cycles`
unless identified as the separate calibrated-frequency return experiment.
The bank range, scale density, confidence threshold, authored frequency
ranges, phase-calibration prefix, and reconstruction are fixed.

“Correct” means selected frequency within 5% of the unique active truth
component in the authored range. Missing and ambiguous observations remain in
the opportunity denominator. Recovery requires at least 0.5 seconds of
consecutive correct observations and reports confirmation availability. It
does not certify phase recovery. Phase offsets are fitted only from eligible
observations delivered before 12 seconds, using the fixed 6–12 second prefix.
No offset is refitted during a transition.

The comparison has 1125 held-out observations for stationary/dual controls,
844 after the step, and 844 during the chirp. The broad dual selector contains
two active truth components, so it has no arbitrarily chosen frequency target.

## Changing resonator memory alone

| `q_cycles` | Stationary selected / 1125 | Stationary RMSE, Hz | Dual 3 Hz selected / 1125 | Step correct / 844 | Step recovery, s | Chirp correct / 844 | Selected in 4 s gap, s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1118 | 0.001894 | 1125 | 149 | 15.472 | 337 | 4.000 |
| 2 | 1125 | 0.007544 | 1125 | 615 | 5.829 | 659 | 4.000 |
| 1 | 1125 | 0.029899 | 1064 | 795 | 1.563 | 789 | 2.752 |
| 0.75 | 1125 | 0.052629 | 836 | 796 | 1.541 | 625 | 1.856 |
| 0.5 | 801 | 0.175431 | 582 | 216 | Not confirmed | 70 | 0.939 |

For `q >= 0.75`, the broad simultaneous 2/3 Hz case is ambiguous at all 1125
held-out observations. At `q = 0.5`, it selects at 105 observations despite
both components remaining active. All five profiles remain unselected on the
held-out unmodulated-tone and silence controls. The full capture includes the
low-frequency dual selector and all startup windows.

Selected-only transition errors show the same main tradeoff; coverage must be
read with them:

| `q_cycles` | Step frequency RMSE, Hz | Chirp frequency RMSE, Hz | Stationary frozen phase RMSE, rad |
|---:|---:|---:|---:|
| 4 | 0.538907 | 0.152553 | 0.005079 |
| 2 | 0.262849 | 0.096544 | 0.008042 |
| 1 | 0.119278 | 0.069159 | 0.024018 |
| 0.75 | 0.100020 | 0.083141 | 0.039939 |
| 0.5 | 0.238585 | 0.197361 | 0.087375 |

`q = 1` retains substantially more chirp and dual-high coverage than `q = 0.75`
while giving almost the same step recovery. `q = 2` preserves full dual-high
coverage, but its raw-frequency version remains selected for the entire gap.
Initial acquisition also depends on the selector: the `q = 1` broad selector
does not obtain a sustained correct run before 12 seconds, even though the
narrow stationary selector does. These measurements do not support a general
startup-latency guarantee.

## Calibrated-frequency return: rejected as the current candidate

The bank already maintains a causal `2M - M²` frequency estimate to evaluate
its transfer-phase correction. `M` averages over one numerical scale period.
A separate experiment returned that existing estimate in `scale_measurement`
instead of raw instantaneous frequency:

```rust
frequency_hz: scale.calibration_frequency_hz.unwrap_or(frequency_hz),
```

This is the only bank-code difference in that experiment. It changes the
frequencies used by downstream clustering and identity association as well as
the published estimate. It does not change the analytical field or phase
correction code.

| `q_cycles` | Stationary RMSE, Hz | Dual 3 Hz selected / 1125 | Step correct / 844 | Step recovery, s | Chirp correct / 844 | Selected in 4 s gap, s |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.000127 | 1125 | 310 | 12.763 | 337 | 4.000 |
| 2 | 0.000402 | 1125 | 608 | 3.632 | 665 | 3.680 |
| 1 | 0.001341 | 646 | 796 | 1.563 | 752 | 2.816 |
| 0.75 | 0.002138 | 828 | 806 | 1.328 | 668 | 1.771 |
| 0.5 | 0.005323 | 500 | 604 | 1.307 | 525 | 0.832 |

The reduction in stationary frequency ripple is substantial. At `q = 1`,
however, dual-high selection coverage falls from 1064 to 646 observations.
The additional ambiguity comes from weak extra ridges around 3.36–3.43 Hz,
with strengths around 0.013–0.028 and confidence around 0.76–0.80, alongside
the principal 3 Hz ridge. These remain eligible under the unchanged selector.
All calibrated variants keep the broad dual case ambiguous throughout the
held-out window, but lower conditional error alone is insufficient to accept
the measurement change. The recent provider therefore retains raw IF inside
the bank.

## Why the tradeoff occurs

For numerical scale frequency \(f_c\), the bank uses

\[
\rho=\exp(-\Delta t f_c/q), \qquad \tau=q/f_c.
\]

Its two low-pass sections have near-resonance group delay

\[
\tau_g(0)=\frac{2\rho\Delta t}{1-\rho}.
\]

At 2 Hz and `q = 4`, this is approximately 3.98 seconds. The downstream
frequency EMA contributes approximately 64 milliseconds at the canonical
hop. Changing that EMA cannot remove the principal lag. Shortening the
resonator memory increases DC/image leakage; the approximate two-stage DC
amplitude response is \(1/[1+(2\pi q)^2]\). The measured within-cycle raw-IF
ripple is consistent with that mechanism.

A ridge generated by decaying filter state is still a current bank
observation, so free-run/death counters do not impose a finite evidence
window. Confidence can also stay high when strength decays because the age,
support, phase, and frequency terms remain substantial. This motivates an
explicit support qualification rather than a claim that the memory change
alone solves absence detection.

The analytical phase remains the phase of directional-rise evidence, not the
original acoustic AM envelope. A frozen AM-prefix offset does not remove the
rate-dependent phase convention of the input transform. The recorded phase
errors must retain that interpretation.

## Reproduction and separate support controls

The version-2 runner makes the profile and diagnostic override explicit:

```bash
cargo run --locked --release -p runtime_core --example native_rhythm_evaluation -- --provider legacy --analysis-q 1 --output target/rhythm-q1.json --trace target/rhythm-q1.jsonl
cargo run --locked --release -p runtime_core --example native_rhythm_evaluation -- --provider recent --suite support --output target/rhythm-support.json --trace target/rhythm-support.jsonl
```

Repeat the first command with `4`, `2`, `0.75`, and `0.5` for the raw-memory
comparison. Explicit `--analysis-q` captures have no native prepared-source
recipe identity, including an explicit override to `4`. They are diagnostic
analysis configurations. The calibrated-return experiment requires the
one-line change above in an isolated checkout; it is not a selectable runtime
profile.

The fixed support suite adds weak 2 Hz AM at gain 0.001, shallow 2 Hz AM at
depth 0.01, and simultaneous 2/3 Hz modulation of one 1500 Hz carrier with a
10:1 modulation-amplitude ratio and three authored selectors. It also includes
a 64-second quarter-Hz fixture with ten active periods followed by a fixed
24-second zero-PCM tail, one isolated smooth envelope pulse, one isolated
carrier onset, and an unmodulated-tone control. Isolated events carry empty
periodic truth; external recordings retain unknown truth. These are separate
qualification controls, not retrospective changes to the baseline.

Optional traces expose both current and previous linear cycle-envelope arrays
directly from `AnalysisTick`, alongside the existing rise channels. No timing
or envelope transform is reimplemented in the benchmark.
