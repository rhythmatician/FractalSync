# Two-stage perceptual spectra: common operations for audio and Julia texture

Research increment for #140, #105, #109 and #348. Related to #343/#345
(estimator fidelity), #252 and #339 (phase relations and resonance). Independent
offline diagnostic only; not a new runtime feature contract.

The [phase and geometry continuation](perceptual-phase-geometry.md) connects
these operations to existing auditory phase-harmonic statistics, finite-horizon
detuning and the marked Julia multiplier, with three additional reproducible
diagnostics and explicit landmark/crop failure controls.

## Prior art and hypothesis

- Portilla & Simoncelli (2000), [A Parametric Texture Model Based on Joint
  Statistics of Complex Wavelet Coefficients](https://www.cns.nyu.edu/pub/eero/portilla99-reprint.pdf):
  multiscale, multiorientation subband statistics and interactions.
- McDermott & Simoncelli (2011), [Sound Texture Perception via Statistics of
  the Auditory Periphery](https://pmc.ncbi.nlm.nih.gov/articles/PMC4143345/):
  cochlear envelopes, modulation filters and cross-channel statistics, with
  explicit comparison to visual texture statistics.
- Bruna & Mallat (2013), [Invariant Scattering Convolution Networks](https://arxiv.org/abs/1203.1513):
  cascaded wavelet-modulus representations for images and texture.
- Andén, Lostanlen & Mallat (2019), [Joint Time-Frequency Scattering](https://arxiv.org/abs/1807.08869):
  joint filtering across time and log-frequency, including chirp direction.
- Okada & Motoyoshi (2021), [Human Texture Vision as Multi-Order Spectral Analysis](https://doi.org/10.3389/fncom.2021.692334),
  and Maruyama, Okada & Motoyoshi (2023), [A Two-Stage Spectral Model for Sound
  Texture Perception](https://pubmed.ncbi.nlm.nih.gov/36845027/): particularly
  direct precedents for a common filter-rectify-filter vocabulary across modalities.
- Maruyama & Motoyoshi (2025), [Two-stage spectral space and the perceptual properties
  of sound textures](https://pubmed.ncbi.nlm.nih.gov/40130951/): relates ratings
  of 17 sound qualities for 325 sounds to two-stage spectral measurements and
  reports effects of manipulating selected bands.

The candidate common operation is a complex band-pass, envelope extraction,
and another band-pass. Audio operates over time and log-frequency; image
texture operates over space, orientation and spatial scale. The fact that
both operations are mathematically related does not establish a perceptual
correspondence or a natural identification of their axes.

For signal or field x and filters psi_lambda, chi_mu, use

    z_lambda = x * psi_lambda
    U_lambda = |z_lambda|
    V_lambda,mu = (U_lambda - mean(U_lambda)) * chi_mu

and retain complex/local responses where direction, timing and phase matter.
For this diagnostic only, reduce to mean-square coefficients

    P1_lambda = mean(|z_lambda|^2) / Var(x)
    P2_lambda,mu = mean(|V_lambda,mu|^2) / Var(x)

after subtracting x's global mean. Absolute level and DC must remain separate
if using such normalization. Exclude silence/degenerate variance in a real
implementation; the reference has a numerical floor, not a validity contract.

By Parseval, P1 is determined by the Fourier power spectrum. P2 can change
when relative Fourier phases change, because taking the modulus mixes
frequency components. This is related to the two-source interference
identity already studied in #252, not a claim that the particular diagnostic
is a standard scattering transform or a neural model.

## Reproduction

From repo root, using an isolated research environment with NumPy 2.3.5
and Matplotlib 3.10.8:

    python formal/checks/check_two_stage_spectra.py --out tmp/two-stage

The executed Python 3.13.5 / NumPy 2.3.5 script has git blob
a63a0c3dea23715ef645891d8bb818e8fd866ca9 and SHA-256
d62faefd22d0d8c14bdf22d9d16b6dc8871823fd87c2c9ea2a111390f2980708.
The [result JSON](../../formal/checks/two-stage-results.json) preserves
the measurements, with compact JSON formatting. The script regenerates
both comparison figures. These are independent, offline circular-FFT
experiments, not native Rust or canonical-renderer execution.

### Upstream modulation fidelity (#348)

The current features/2 formulas use 4096-point RMS-normalized periodic Hann
magnitude spectra at 48 kHz, 1024-sample hop, mean squared spectral flux,
and the same log transform on copied onset and flux. Reproduce those formulas
on a 1500 Hz sinusoid with amplitude .2+.1*cos(2*pi*f*t). Use 375 valid
differences (8 s at 46.875 Hz), omitting startup.

| Actual modulation | Peak in compressed RMS | Peak in flux and copied onset |
| ---: | ---: | ---: |
| 2 Hz | 2 Hz | 4 Hz |
| 5 Hz | 5 Hz | 10 Hz |

At 2 Hz the Fourier amplitude at 4 Hz is about 81.7 times the amplitude at
2 Hz in the compressed flux. The signed difference of the carrier bin
retains the dominant input modulation rate. This establishes a concrete
frequency-doubling counterexample to interpreting unsigned change energy
as an envelope clock, not that flux is an invalid novelty feature or that
CycleBank necessarily nominates those exact peaks.

The source copy also independently establishes that onset and flux are not
independent corroboration. The production cluster and confidence weights
need review, including the normalization denominator. No claim that the
duplicate always increases confidence numerically. This does not explain
PR #345's demonstrated phase distortion on direct synthetic evidence.

### Same power spectrum, different organization

Audio: 22 equally weighted, initially aligned cosine partials in two combs
centered at 440 and 840 Hz, spacing 8 Hz; 8192 Hz sampling, 16384 samples.
First-stage Gaussian frequency windows (sigma 50 Hz), second-stage temporal
bands at 4,8,16,32,64,128 Hz. The audio fixture is synthetic and is not
intended to approximate a specific recording.

Julia: c=-.745+.113i, 192x192 fixed camera, half-width 1.6, 240 iterations,
escape radius 4; monotone bounded smooth escape field before palette/glow.
First-stage directional Gaussian windows at 4,8,16,32,64 cycles per image
and six directions; second-stage radial bands at 2,4,8,16,32 cycles per
image. The image is a reference field, not the canonical renderer or an
exact Julia boundary.

For each input use eight deterministic phase scrambles, generated by
replacing Fourier phases with those of real Gaussian noise while preserving
DC and Hermitian symmetry. Keep the same spectrum and input variance. Also
test integer circular shifts and 2*x+.7 as nuisance controls. Report the
relative L2 distance from the original descriptor vector.

| Input | Maximum stage 1 error, scrambled | Stage 2 range, scrambled | Median |
| --- | ---: | ---: | ---: |
| Audio | 1.40e-16 | .622–.922 | .791 |
| Julia | 3.08e-16 | .483–.541 | .509 |

All normalized Fourier power differences are below 7e-16. Shift and gain/
offset controls change both coefficient sets by less than 4e-16. These
invariances follow from the specific circular averaging and normalization;
they are not a rotation/zoom/deformation robustness test. They would also
remove useful information if we kept only the invariant summaries.

This is a counterexample to power-only descriptions, not proof that these
features predict roughness, distinguish Julia families on held-out examples,
or supply cross-modal fit. The randomized Julia surrogate is not a Julia
set, and may also differ in marginal histogram and other statistics.

### Joint direction

Filter a one-second amplitude-tapered exponential up-chirp (180 Hz initial,
2 octaves/sec) into 65 Gaussian log-frequency channels. Reverse the
resulting envelope field in time as an exact control. Each channel has
the same temporal power spectrum before and after reversal (relative L2
difference 2.77e-16). Center per-channel in time and measure the 2D spectral
power in opposite-sign vs same-sign nonzero time/log-frequency Fourier
quadrants, excluding Nyquist edges. The normalized difference is +.99445
for the rising field and -.99445 for its reversal.

A joint directional transform can therefore distinguish the sign of
coordinated spectral change when separate temporal power summaries cannot.
This is a deliberately simplified demonstration, not full JTFS, a causal
chirp estimator, or a real guitar bend test.

## Next investigation, without proliferating detectors

A particularly natural visual analogue of a joint time/log-frequency field
is a local Julia patch in log-polar coordinates around a selected tracked
landmark. Write u=log|z-z_*|, v=arg(z-z_*). Similarity motion around that
landmark becomes translation in (u,v), and an ideal logarithmic spiral
u=a+b*v becomes a straight ridge. An ideal exponential chirp is likewise
a straight ridge in (time, log-frequency). Directional analysis can measure
both types of ridge. The correspondence is a hypothesis about comparable
structural statistics, not an equation identifying seconds with radians
or octaves with spatial log-scale. Camera motion is not parameter-induced
morphology, and an arbitrary Julia deformation is not a similarity.

First isolate the signal fidelity repair (#348/#343). Then compare:
- an auditory-scale filter bank and published two-stage spectral reference;
  temporal-only scattering vs joint time-frequency scattering; preserve
  local complex responses and explicit phase reference for clock use;
- Cartesian oriented image filters vs landmark-relative log-polar analysis,
  using pre-palette geometry and matched sampling density, zoom, rotation,
  translation, crop, escape cap, resolution and landmark errors;
- simple first-order baselines, marginal-distribution and spectrum-matched
  controls, second-order and cross-band responses, and held-out nuisance
  vs actual morphology changes. Do not compare raw coefficient arrays
  across domains without establishing a calibrated correspondence;
- human audio-only and image-only ratings first; paired fit/legibility
  judgments under activity-, level- and presentation-matched controls
  second. #105 owns detailed roughness; #140 owns the cross-axis evidence;
  #109 owns any causal feature contract and #108 observation inclusion.

Use finite local averaging to trade stability for responsiveness, and carry
the complex phase separately for relations and Ramanujan analyses. The
results support continued offline investigation, not adopting a scattering
package or adding a training reward. No canonical runtime changes, no
dedicated guitar-bend detector, no replacement of CycleBank, no new Lean
claim, and no perceptual validation yet.
