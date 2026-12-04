# Carrier-aware causal phase-harmonic measurements

The opt-in `phase_harmonic` module implements a bounded relationship experiment
for [#252](https://github.com/rhythmatician/FractalSync/issues/252) and
[#109](https://github.com/rhythmatician/FractalSync/issues/109). Its independent
version is `phase-harmonic/1`. It is not connected to Player packing, native
choreography, or default analysis.

## Restore the carrier convention first

`AnalyticBand` mixes real input by

\[
2x[n]\exp[-i2\pi f_c(n-O)/f_s]
\]

before filtering. Its output argument is therefore **baseband** phase. Two
unrelated tones exactly at their respective configured centers can both have
stationary baseband arguments. Applying a rational phase test to those arguments
would discard the original frequencies.

`carrier_restored_coefficient` rotates the coefficient by
`exp(i*2*pi*center_hz*(frame-origin)/root_rate)`. For modulation children, the
bank has already mapped both frame and phase origin to the root PCM clock.
The helper uses integer differences and modular multiplication without converting
an absolute `u64` position or large difference to `f64`.

The frequency increment itself is binary64, and the filters use floating-point
oscillators; this does not promise exact oscillator agreement over arbitrarily
long segments. Tests include positions above `2^53` and near `u64::MAX`, with an
exactly representable carrier as an independent clock oracle.

This operation restores the configured carrier gauge. It **does not** remove
filter transfer phase or group-delay dispersion, separate unresolved partials,
or estimate a musical event's phase. Each filter's response and support still
matter when interpreting a relationship.

## Measurement and support

The phase-harmonic primitive is

\[
H_k(z)=|z|e^{ik\arg z},\qquad H_k(0)=0.
\]

This follows the operator used in Mallat, Zhang and Rochette,
[Phase Harmonic Correlations and Convolutional Neural
Networks](https://arxiv.org/abs/1810.12136). The current implementation bounds
orders to magnitude 32 as an engineering limit, not a musical ontology.

For restored coefficients `z1`, `z2`, fixed positive orders `p`, `q`, and a
rectangular window of consecutive aligned observations, the analyzer returns
the uncentered normalized complex moment

\[
\Gamma_{p,q}=
\frac{\sum H_p(z_1)\overline{H_q(z_2)}}
{\sqrt{\sum|z_1|^2}\sqrt{\sum|z_2|^2}}.
\]

The generalized phase is `p*phase1 - q*phase2`, so a 200/300 Hz pair uses orders
3 and 2. The same operation applies to a 2/3 Hz modulation pair with appropriate
support and sampling. This algebraic relationship does not establish perceptual
equivalence across those time scales.

Real and imaginary parts are retained. Magnitude reflects both phase consistency
and amplitude-envelope alignment: perfectly fixed relative phase with envelopes
`[1,2]` and `[2,1]` gives magnitude `4/5`. It is not a pure phase-only order
parameter, centered covariance, confidence probability, or consonance score.

Each result retains the common inclusive availability frame, stream epoch,
earliest retained pair frame, pair count and full-window readiness. A partial
window can have a moment but is explicitly not history-ready. The pair-window
support does not replace the upstream filters' support.

Inputs must have equal root positions and epochs. Unaligned or malformed input
is rejected before state changes. Missing/invalid phase, gaps, changed phase
origins or changed epochs clear accumulated support. No interpolation, missing
sample filling, coasting or phase extrapolation occurs. A window contains at most
4,096 pairs, with an explicit positive expected stride. Scaled sums avoid raw
power overflow; computing them costs O(window size) per pair. This is a bounded
diagnostic implementation, without a measured audio-callback cost guarantee.

## Generalized-phase aliasing

The common stride must resolve the phase combination. Individual carrier
isolation is insufficient. For example, at a 1 kHz pair-sampling rate, centers
200/800 Hz with orders 3/2 have a generalized drift of -1,000 Hz, which would
sample as constant phase. The configuration validator rejects known center
detuning at or beyond common-stride Nyquist.

That guard is necessary for the supported experiment, not a complete alias
certificate. Residual bandwidth and phase multiplication can still exceed the
common sampling rate. Callers must retain enough sampling margin for the actual
signal/filter support. A narrow output grid or downstream averaging cannot
recover phase information already aliased.

## Verification and interpretation

All 13 native release contract tests passed. The suite checks signed rational relations at acoustic and
modulation scales, independent phase origins, zero and invalid evidence, exact
large root identities, causal prefixes, atomic error rejection, gap/reset
support, large finite amplitudes, and envelope-dependent normalization.
It rejects the explicit aliased-center example.

One integration case runs actual two-tone PCM through `AnalyticBank` and then
the relationship analyzer. Its 20 ms moving-average fixture has analytical
zeros at the unwanted mixed frequencies; the recovered 3:2 phase is compared
against the known source phases. That fixture is an isolation oracle, not a
recommended auditory kernel.

A separate detuned fixture has stationary baseband coefficients at 200 and
300.5 Hz. Restoring the carriers yields generalized drift -1 Hz, and its
one-second normalized moment cancels instead of reporting a false stable
relation. Predictable drift can therefore have low window concentration; this
measurement is not a test of future predictability or causal coupling.

```sh
cargo test --locked --release -p runtime_core --features experimental-analytic-band --test phase_harmonic_contract
```

Harmonic organization, auditory-band beating/roughness, and listener judgments
remain distinct evaluation targets. The next experiment needs controlled
spectra, timbre/register and detuning variations plus held-out listening or
downstream evidence before assigning a perceptual consonance interpretation.
