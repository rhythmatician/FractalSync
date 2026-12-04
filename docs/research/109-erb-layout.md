# Explicit ERB-rate acoustic layouts

The opt-in `auditory_layout` module provides a center-frequency layout for
[#109](https://github.com/rhythmatician/FractalSync/issues/109). Its independent
contract is `auditory-layout/1`. It supplies configuration data for the analytic
bank; it does not replace or retune any existing filter.

The conventional rounded expressions are

\[
E(f)=21.4\log_{10}(1+0.00437f),\qquad
\operatorname{ERB}_N(f)=24.7(1+0.00437f)\ \mathrm{Hz}.
\]

These are the normal-hearing, moderate-level conventions in Moore (2014),
[equations 1–2](https://doi.org/10.1177/2331216514550620), citing Glasberg and
Moore (1990), [Derivation of auditory filter shapes from notched-noise
data](https://doi.org/10.1016/0378-5955(90)90170-T). The rounded scale and width
expressions are implemented as stated; no exact derivative identity between
their independently rounded constants is assumed.

## Use

```rust
use runtime_core::auditory_layout::ErbLayoutConfig;

let bands = ErbLayoutConfig {
    source_sample_rate: 48_000,
    min_center_hz: 20.0,
    max_center_hz: 20_000.0,
    step_erb: 1.0,
    max_channels: 128,
}.bands()?;
```

The result records `center_hz`, its `erb_rate`, and `nominal_erb_hz`. The example
has 41 grid points anchored at 20 Hz. That count follows from these bounds and
spacing; it is not a default bank size or a perceptually validated resolution.

The caller still chooses each `AnalyticBandConfig` kernel and decimation, and
may give each acoustic channel several modulation children. An ERB is an
equivalent rectangular bandwidth; it is not automatically a passband half-width,
FIR cutoff, SOS cutoff, or the measured equivalent noise bandwidth of a chosen
kernel. Neither centers below Nyquist nor nominal widths establish a usable
passband or alias margin. This separation is intentional and is tested.

## Boundaries and verification

The generator uses `E_min + k*step_erb`, not cumulative stepping. It includes the
configured minimum exactly and never appends or snaps an irregular maximum.
Subsequent inclusion uses the computed binary64 center and upper bound.
Frequency bounds must be finite, nonnegative, ordered and below source Nyquist.
Spacing is finite and positive, and the caller supplies a channel budget up to
the implementation ceiling of 4,096. An over-budget or unrepresentable grid
returns an error rather than a truncated bank.

Eight native contract tests passed for reference values, inverse conversion,
deterministic ERB spacing, increasing frequency gaps, endpoints, invalid inputs,
resource bounds, serialization and separation from actual filter bandwidth:

```sh
cargo test --locked --release -p runtime_core --features experimental-analytic-band --test auditory_layout_contract
```

The next filter-design experiment must report actual passband/stopband response,
image and alias rejection, measured bandwidth, phase dispersion, startup and
cost for the selected kernels. Layout metadata cannot substitute for those
measurements or for auditory evaluation.
