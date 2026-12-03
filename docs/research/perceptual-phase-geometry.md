# Shared phase structure for texture, near periodicity, and Julia geometry

Continuation of [two-stage perceptual spectra](two-stage-perceptual-spectra.md)
in research PR #349. This note connects #105/#140 texture research, #109
AudioActivation, #163 phase harmonics, #271 marked Julia scale/turn, and
#339 rational relations. The upstream defects in #348 and the independent
phase-estimator problem in #343/#345 remain separate requirements.

**Status:** literature-backed representation proposal, conventional derivations,
and three reproducible independent numerical diagnostics. No new Lean proof,
canonical Rust behavior, feature version, policy input, or reward is introduced.
The Python scripts are offline diagnostics under ADR 0001 and have no runtime
or training consumers.

## 1. Result and design decision

The useful common object is a complex multiscale response together with selected
phase-harmonic relations. The proposed three structures have specific roles:

| Structure | Role | Information to retain |
| --- | --- | --- |
| Multiscale spectral analysis | Resolve carrier content, envelopes, modulation and texture across supported scales | Local amplitudes, complex responses, cross-band organization, diffuse energy |
| Almost-periodic structure | Describe integer phase combinations, detuning, and departures from predictable motion over finite horizons | Relative phase, signed drift, prospective errors, support and epoch |
| Log-polar geometry | Express local rotation and scale as translations around a valid Julia landmark | Complex spatial responses, chart motion, landmark/radius validity, remaining morphology |

The combination does not require three separately derived feature engines.
An amplitude-preserving phase operator already links the first two, and its
transformation algebra carries over to the visual coordinate chart. Shared
operators do not imply shared physical units, identical filter bandwidths,
or a predetermined perceptual correspondence.

The current numerical evidence supports retaining signed complex relationships
and measured detuning. It supports log-polar coordinates for controlled local
similarity analysis, with an explicit landmark and sampling contract. It does
not yet establish a common perceptual distance or justify a new live input.

## 2. The established auditory bridge

Define, for integer k,

$$
H_k(z)=\begin{cases}|z|e^{ik\arg z},&z\ne0,\\0,&z=0.\end{cases}
$$

Then H_0(z)=|z|, H_1(z)=z, and H_2 doubles phase while retaining amplitude.
The existing [phase-harmonic note](163-covariant-phase-harmonics.md) already
specifies this operation, its gauge/epoch constraints, and the established
Lipschitz bound max(1,|k|). This is reused mathematics.

McDermott and Simoncelli's auditory texture model [R1] uses the same operation.
It takes analytic modulation bands within a cochlear channel, doubles the
phase of one band using a^2/|a|, and compares it with an octave-separated band.
The real and imaginary correlation components preserve temporal asymmetries
that modulation power and ordinary cross-band correlation omit. The paper's
C2 uses the conjugate of the phase-product convention below and a normalization
defined from its real modulation bands. Our analytic-energy normalization is
therefore not asserted to be numerically identical to the printed C2 statistic.

This connection is relevant to roughness: controlled phase and temporal-envelope
manipulations can change roughness even at a fixed amplitude spectrum and
modulation depth [R2]. It supports retaining phase organization; it does not
establish that one correlation predicts roughness in music.

Phase-harmonic theory explicitly covers both time series and images [R3].
Zhang and Mallat identify established Portilla-Simoncelli image statistics as
low-order cases of the same construction [R4]. JTFS supplies joint directional
filtering across time and log frequency [R5]. Its direction index may retain
chirp orientation after a modulus; the phase of the particular coefficient
is nevertheless discarded by that modulus. Direction, local phase and pooled
energy must not be treated as interchangeable quantities.

For complex responses z_lambda, use a documented common nonnegative window or
causal smoother S and define the normalized **raw cross-moment**

$$
\Gamma_{\lambda\mu}^{p,q}
=\frac{\mathcal S\left[H_p(z_\lambda)\overline{H_q(z_\mu)}\right]}
{\sqrt{\mathcal S|z_\lambda|^2\;\mathcal S|z_\mu|^2}}.
$$

Positive denominator and common support are required. If covariance is wanted,
subtract the product of the two phase-harmonic means and normalize with
centered energies. These differ on finite windows, especially at order zero.
Numerical regularization can define an arithmetic output near silence, but
does not establish observed phase or calibrated confidence.

## 3. One transformation calculation

Consider ideal local modes on a coordinate domain y:

$$
z_j(y)=A_j e^{i(\kappa_j\cdot y+b_j)}.
$$

For constant amplitudes, the phase-harmonic product is

$$
H_p(z_i)\overline{H_q(z_j)}
=A_iA_j\exp\!\left(i[(p\kappa_i-q\kappa_j)\cdot y+pb_i-qb_j]\right).
$$

The phase is independent of y when p*kappa_i=q*kappa_j. A small residual
wavevector produces slow drift. This is the same elementary calculation
for temporal modes and log-polar spatial modes, with distinct coordinates:

| Domain | Coordinate y | Frequency/wavevector | Residual |
| --- | --- | --- | --- |
| Audio or modulation time | t | omega in radians/second | p*omega_i-q*omega_j |
| Local visual chart | (u,theta), u=ln(r/r0) | (xi,m), m an integer angular order | (p*xi_i-q*xi_j, p*m_i-q*m_j) |

A window averages this residual according to its own Fourier response. Exact
translation-invariant products are a special case, not a guarantee that every
finite-window wavelet correlation identifies a resonant oscillator.

For many retained phases, the corresponding unit character is
exp(i*n.dot(phi)), n in Z^d. An exact temporal relation has n.dot(f)=0;
a near relation has a small signed residual. Amplitude and support remain
separate from this unit-phase representation.

The common operator family is therefore

$$
x\longmapsto z_\lambda=x*\psi_\lambda,
\qquad H_k(z_\lambda),
\qquad\mathcal S\left[H_p(z_\lambda)\overline{H_q(z_\mu)}\right].
$$

Another band-pass on H_0(z_lambda) supplies envelope modulation. Joint
time/log-frequency or spatial filtering supplies directional organization.
The application chooses which local complex responses and which summaries
are retained. No general invertibility claim applies to a small pooled subset.

### Controlled information-loss example

Use positive envelopes

$$
e_\pm(t)=1+0.4\cos(\omega t)+0.2\cos(2\omega t\pm\pi/2),
\quad \omega=2\pi\cdot4\ \mathrm{rad/s}.
$$

Over an integer number of periods they have identical power spectra and value
distributions, because they are time reversals. Their analytic modulation modes
yield Gamma^(2,1)_+=-i and Gamma^(2,1)_-=+i. Ordinary cross-correlation vanishes
and both harmonic correlation magnitudes equal one. Keeping only the magnitude
therefore removes the distinction.

[The executable](../../formal/checks/check_phase_texture_bridge.py) first puts
these envelopes on a 1000 Hz carrier sampled at 4096 Hz for two seconds. An
ideal positive-frequency band from 900 to 1100 Hz recovers the envelope.
Separate ideal modulation selectors recover 4 and 8 Hz. It repeats the
calculation on a synthetic cylindrical field with Fourier indices (3,2) and
(6,4). These manufactured fields are not Julia sets and the comparison does
not assert matched perceptual qualities.

| Measurement | Audio envelope | Synthetic cylindrical field |
| --- | ---: | ---: |
| Power-spectrum relative difference | 2.49e-15 | 5.29e-17 |
| Sorted-value relative difference | 2.52e-14 | 5.07e-16 |
| Complex Gamma separation | 2.000 | 2.000 |
| Circular-shift control error | 3.42e-16 | 1.55e-16 |

Envelope recovery error is below 6.92e-14. Gain/offset control errors are below
1.43e-16. The script asserts the conjugation sign as well as separation.
Single-bin selectors deliberately produce pure fixed-frequency modes, so unit
coherence magnitude is guaranteed for the selected exact harmonic pair.
This is an information-retention counterexample, not a phase-lock estimator
benchmark, a causal auditory model, or a roughness calibration.

![Phase texture counterexample](figures/perceptual-phase-geometry/phase-texture-bridge.png)

## 4. Almost periodicity becomes finite-horizon relationship measurement

A finite sum of constant-frequency sinusoids is Bohr almost periodic, including
when the frequencies have irrational ratios [R9]. Real music has transients,
changing amplitudes and detuning, so global almost periodicity is not an
acceptance condition for a recording. Exact rational rank changes under
arbitrarily small frequency perturbations; finite noisy data cannot reliably
decide that classification.

The Miller paper [R6] is relevant at the level of phase structure. Remark 6.4
represents polynomial-phase exponential sums as a Laurent polynomial in torus
phases after choosing rationally independent phase-polynomial generators.
Its main results concern closure under integration and Fourier transformation.
It is not a signal estimator. General polynomial chirps extend beyond Bohr
almost periodicity; e^(it^2), for example, is not uniformly continuous on R.

For a relative phase chi(t)=chi0+2*pi*delta*t, an ordinary rectangular-window
phase concentration is

$$
\left|\frac1T\int_{t-T}^{t}e^{i\chi(s)}\,ds\right|
=|\operatorname{sinc}(\delta T)|,
\qquad \operatorname{sinc}(x)=\frac{\sin(\pi x)}{\pi x}.
$$

At delta=0.25 Hz and T=4 seconds this vanishes. The phase is still exactly
predictable. Consequently distinguish concentration, signed drift, past-fit
residuals, and errors of already-issued forecasts.

[The finite-horizon diagnostic](../../formal/checks/check_finite_phase_relations.py)
uses a fixed prospective relation chi=3*phi1-4*phi2, synthetic complex
coefficients at 100 Hz, 48 seconds, a 400-sample contiguous past window and a
0.5-second forecast horizon. Predictions are emitted every 0.25 seconds by a
forward-only pass using ordinary least squares on unwrapped past phase.
A separate scorer accesses future outcomes. No mode, ratio, horizon, or
predictor selection uses the evaluation record.

| Supplied relation | Median raw concentration | Median past-detrended concentration | Past-rate forecast RMSE (rad) | Hold latest phase RMSE (rad) |
| --- | ---: | ---: | ---: | ---: |
| Constant phase | 1.000 | 1.000 | 1.19e-13 | 1.81e-13 |
| Constant +0.25 Hz detuning | 2.09e-15 | 1.000 | 1.42e-13 | 0.78540 |
| Slow detuning drift | 0.16042 | 0.99989 | 0.06147 | 0.72127 |
| Unannounced smooth 2*pi slips | approximately 0 | 1.000 | 1.14598 | 0.81086 |
| Phase diffusion | 0.33967 | 0.86471 | 1.24230 | 1.07382 |
| Detuning with support gaps | approximately 0 | 1.000 | 1.52e-13 | 0.78540 |

Each uninterrupted condition has 175 scored forecasts. The gaps condition
has four phase epochs, 56 rejected origins lacking contiguous history, four
invalid future targets, two targets in a different epoch, and 113 scored
forecasts. Its small error describes re-established supported epochs; it does
not describe prediction across silence. Recovered epochs receive unrelated
phase offsets and require a new four-second history.

The unfavorable slip/diffusion results are part of the finding: high
past-detrended concentration does not justify a prediction-confidence claim.
The simple predictor can be worse than holding the latest phase. Overlapping
origins are not independent trials, and the table makes no significance claim.
A prefix-replacement check verifies that changing future observations leaves
all already-emitted forecasts exactly unchanged.

![Finite phase relations](figures/perceptual-phase-geometry/finite-phase-relations.png)

A candidate relation record should contain current phase, signed detuning,
residual variation, matured prospective errors, and support/epoch. Prefer
low orders and explicit uncertainty. For a phase-error covariance Sigma, the
linearized relation error variance is n^T*Sigma*n. Predictable relative phase
does not establish causal interaction: independent stationary tones predict
equally well. Fixed time shifts or phase rotations are not universal nulls,
because they can merely rotate such a relation character.

## 5. Log-polar geometry is connected to the existing Julia multiplier

For a valid tracked landmark p, let w=z-p, u=ln(|w|/r0), theta=arg(w).
A similarity w -> exp(beta+i*alpha)*w gives

$$
(u,\theta)\longmapsto(u+\beta,\theta+\alpha).
$$

Its characters are

$$
\chi_{\xi,m}(w)=e^{i[\xi\ln(|w|/r_0)+m\arg(w)]},
\qquad\xi\in\mathbb R,\ m\in\mathbb Z.
$$

They acquire phase xi*beta+m*alpha. The integer m makes the expression
single-valued on the angular circle. Constant-phase curves are logarithmic
spirals when both orders are nonzero. A fixed finite radial window requires
windowing and overlap handling; it is not physically periodic. These are
spatial Fourier-Mellin characters, not the full translation-invariant
Fourier-magnitude registration pipeline sometimes called Fourier-Mellin [R7].

The runtime already supplies a specific geometric origin. As documented in
[marked scale/turn](271-julia-scale-turn-contours.md) and implemented in
`runtime-core/src/model_io.rs`, the selected branch is

$$
\mu(c)=1-\sqrt{1-4c},\qquad p(c)=\mu(c)/2.
$$

Its current repelling chart excludes c in [1/4,infinity) and |mu|<=1. The
plus-root fixed point used in some other research is a different branch.
For this quadratic map the exact local expansion is

$$
f_c(p+w)-p=\mu w+w^2.
$$

Thus the forward error normalized by the linear prediction |mu*w| is exactly
|w|/|mu| for w!=0. In physical log-polar coordinates, treating the quadratic
return as a translation is only locally approximate. A genuine local
Koenigs coordinate h, normalized by h'(p)=1, instead satisfies
h(f_c(z))=mu*h(z), with h(p)=0 [R8]. In its valid neighborhood, inverse return
is multiplication by 1/mu and hence a translation
(-ln|mu|,-arg(mu)) in log-polar coordinates.

For fixed c and z0!=p, repeatedly use the local inverse branch fixing p.
While its iterates remain in the linearizing chart, a character sampled
along n such inverse returns obeys

$$
\chi_{\xi,m}(h(z_n))=
\chi_{\xi,m}(h(z_0))
\exp\!\left(-in[\xi\ln|\mu|+m\arg\mu]\right).
$$

This is a restriction of an almost-periodic exponential sequence in return
count. Finite linear combinations of these ideal characters retain that
structure. The physical inverse orbit is local;
the algebraic extension to all integer n does not assert that a forward orbit
stays in the coordinate neighborhood. **Return count is geometric depth,
not physical time.** No equality with audio frequencies follows. The present
diagnostic does not compute a Koenigs map.

### Finite Julia image experiment

[The visual diagnostic](../../formal/checks/check_logpolar_geometry.py) renders
four independent reference escape fields before palette and glow, centered on
the marked p(c): c=-0.8+0.156i, -0.9+0.22i, -1.1+0.15i, -0.12+0.72i.
It uses 384-square rasters, half-width 0.66, 240 iterations, bailout radius 4,
and the bounded field 1-exp(-nu/12). These are not canonical renderer outputs
or exact Julia boundaries.

Bilinear sampling produces 128 radial by 256 angular samples over
r in [0.025,0.6]. Registration searches 25 radial and 256 angular integer
shifts on the same 104-row reference core, preserving 81.25% of radial samples.
Angle wraps; radius never wraps. Intensity standardization removes each
candidate's mean and scale. The JSON also records an unstandardized-relative
error. This is an oracle within-modality alignment, with no held-out learning.

| Change | Raw standardized RMSE, range | After alignment, range |
| --- | ---: | ---: |
| Scale 1.25259 and rotation 23.90625 degrees | 0.990-1.328 | 0.0503-0.0621 |
| Actual parameter change c+0.01 | 0.1513-0.3912 | 0.1245-0.3407 |
| Landmark displaced by 0.01 | 0.2637-0.2995 | 0.2637-0.2995 |
| Raster resolution 384-square to 768-square | 0.0544-0.0648 | 0.0544-0.0648 |
| Same raster, radial window shifted inward | 0.3601-0.5927 | below 4.6e-15 |

All four known similarities recover the specified shifts (9 radial,17 angular).
The remaining error is comparable to the measured raster-resolution
discrepancy. The parameter-change residual is not removed by the same shift
search, but the landmark-error residual can be comparable to or larger than
that morphology change. Smaller c+0.002 changes already overlap the scale of
sampling or landmark discrepancies. This is not a general discriminability test.

The exact common-support radial-window control still changes the full-window
normalized, radially tapered power spectrum by relative L2 0.00883-0.15093.
Cropping can therefore change a descriptor while the underlying field is
unchanged. The comparison uses uniform du*dtheta, which weights relative
scales equally; Cartesian area would require the exp(2u) Jacobian. Neither
weighting is asserted to be a perceptual law.

The escape-cap control 240 to 480 iterations is nearly unchanged because the
chosen bounded field already nearly saturates by iteration 240. This is a
weak control by construction, not evidence of general cap insensitivity.

![Julia log-polar diagnostics](figures/perceptual-phase-geometry/logpolar-diagnostics.png)

For landmark error delta, a conventional coordinate bound is

$$
\left|\log\!\left(1-\frac{\delta}{w}\right)\right|
\le-\log\!\left(1-\frac{|\delta|}{|w|}\right),
\qquad |\delta|<|w|.
$$

This follows from the convergent power series for log(1-z). It becomes poor
near the center. It bounds coordinate error, not fractal image-value error.
The diagnostic checks this bound and the exact forward remainder, measures
the shrinking-radius inverse-return error, and checks a separately labeled
ideal periodic-cylinder phase law. Its ideal shift-law error is 3.81e-16;
that exact manufactured
invariance is not substituted for the finite image results above.

## 6. Candidate architecture and consequences

One causal complex auditory front end should receive PCM before existing
low-rate summaries remove information. Its envelopes and complex descendants
can supply both texture statistics and periodic modes. Low-rate CycleBank
observations cannot be extended to acoustic frequencies by changing a maximum
frequency constant. A multirate implementation must preserve the bandwidth of
each intermediate field, anti-alias before decimation, and account for
filter-specific phase and delay.

Beating arises without note labels. If an analytic auditory band contains
two components, its squared envelope includes

$$
|a e^{i\omega_1t}+b e^{i\omega_2t}|^2
=a^2+b^2+2ab\cos((\omega_1-\omega_2)t)
$$

for real nonnegative component amplitudes. Arbitrary starting phases add a
constant offset inside the cosine.
A second transform measures the changing difference rate and organization.
This is conditional on the auditory band's containing both components; an
arbitrarily narrow bin decomposition can remove the within-band interaction.
Carrier bandwidth, level and auditory processing therefore matter. Detuning
itself is not a roughness score. The goal is a field in which beating, bends,
tremolo and more diffuse textures can leave evidence without event labels.

The corresponding visual branch should analyze pre-palette geometry in
Cartesian coordinates and, when valid, a marked local log-polar chart.
Keep the chart's scale/angle motion as observable information. Registration
may factor it out for a morphology test, but expressive motion would be lost
if all downstream inputs were made invariant to it. Changes in c, Julia camera
zoom, and Mandelbrot scale remain distinct quantities.

| Candidate retained quantity | Reason |
| --- | --- |
| Local complex band responses with observed support | Phase/timing must survive pooling |
| Dense envelope/modulation summaries and absolute level | Noisy or diffuse texture must survive ridge selection and normalization |
| Selected low-order complex phase-harmonic moments | Cross-scale asymmetry and organization |
| Relation phase, signed drift, past residuals, matured forecast errors | Predictable detuning must remain distinct from locking and instability |
| Coordinates, band centers/bandwidths, sample times, delay and phase convention | Make comparisons interpretable rather than mixing unlike observations |
| Landmark, finite annulus, resolution, validity and epoch | Bound chart meaning and prevent unsupported phase stitching |

Different summaries of one coefficient field are dependent evidence, not extra
independent votes. Preserve source lineage when estimating support. Sparse
relation edges may be useful, but independently detrended pairwise scores do
not automatically form a positive-semidefinite Gram matrix. Such a matrix
requires compatible per-mode transformations and common reference/support,
as emphasized by #163.

The existing architectural seam remains: AudioActivation and permitted visual
state feed PlayerObservation; the Player emits Controls; Physics and Julia
presentation realize the result. A shared mathematical vocabulary does not
authorize an audio-to-shader bypass or a fixed tension-to-color law.

## 7. Next bounded acceptance experiment

1. Resolve and measure the native evidence and estimator defects in #348 and
   #343. Preserve feature lineage and compare actual PCM-to-CycleBank outputs
   on amplitude modulation, pulses, silence and independent bands. The new
   ideal-filter and supplied-mode diagnostics do not close those issues.
2. Compare a small causal multirate auditory bank with its offline reference,
   then compare envelope power alone, signed low-order phase moments, and
   joint directional modulation on frozen inputs. Use the same causal origins,
   explicit group-delay calibration and phase/alias error budgets. A streaming
   filter replacement must not inherit offline phase conventions silently.
3. Compare Cartesian and marked log-polar visual descriptors on canonical
   geometry buffers with matched observation budgets. Include center errors,
   finite crops, resolution and real parameter changes; retain presentation
   motion separately. Use the existing marked branch as a landmark only where
   its neighborhood is visible and valid in the current Julia view. The
   always-centered reference rasters do not test offscreen landmarks.
4. Freeze feature selection before evaluating held-out audio and visual
   conditions. Validate unimodal discrimination first, then matched-versus-
   mismatched audiovisual judgments, including timing and texture ablations.
   The fitting family must not earn a pass by choosing per-example offsets
   or by maximizing coherence indiscriminately.

Advance only the smallest representation that adds information beyond those
baselines at acceptable causal cost. No musical-note identification, dedicated
guitar-bend classifier, full biological ear simulation, or universal
cross-modal metric is a prerequisite for this experiment.

## 8. Reproduction and verification boundary

From the repository root with the project virtual environment active:

```sh
python -m pip install -r formal/checks/requirements-perceptual.txt
python formal/checks/check_phase_texture_bridge.py --out tmp/perceptual-bridge
python formal/checks/check_finite_phase_relations.py --out tmp/perceptual-relations
python formal/checks/check_logpolar_geometry.py --out tmp/perceptual-logpolar
python scripts/architecture_guardrail.py
```

Executed with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8.
Each result records its script SHA-256, configuration and relevant package
versions. JSON uses allow_nan=False. Numerical guards check the exact controls,
not arbitrary quality thresholds for approximate image or prediction results.
Independent review found no remaining mathematical or causality blockers.
Repeated executions produced byte-identical JSON and figures in this environment.
The architecture guardrail passes. No Rust, WASM, human test, full JTFS
implementation, or new Lean proof was run in this increment.

Committed complete results:

- [Phase texture bridge](../../formal/checks/phase-texture-bridge-results.json)
- [Finite-horizon phase relations, including every scored origin](../../formal/checks/finite-phase-relations.json)
- [Log-polar geometry, including all four image cases](../../formal/checks/logpolar-results.json)

## Primary literature

- **R1.** McDermott and Simoncelli (2011), [Sound Texture Perception via Statistics
  of the Auditory Periphery](https://mcdermottlab.mit.edu/bib2php/papers/McDermott_Simoncelli_2011_sound_texture_synthesis.pdf).
  Journal Methods and supplemental Fig. S6/C2 construction. Also
  [separate supplement](https://www.cns.nyu.edu/pub/eero/mcdermott10-supplementary.pdf).
- **R2.** Pressnitzer and McAdams (1999), [Two phase effects in roughness
  perception](https://www.mcgill.ca/mpcl/files/mpcl/pressnitzer_1999_jasa.pdf).
- **R3.** Mallat, Zhang and Rochette (2019 version), [Phase Harmonic Correlations
  and Convolutional Neural Networks](https://arxiv.org/html/1810.12136v2).
- **R4.** Zhang and Mallat, [Maximum Entropy Models from Phase Harmonic
  Covariances](https://arxiv.org/html/1911.10017v2), Fourier frequency matching
  and the relation to Portilla-Simoncelli statistics.
- **R5.** Anden, Lostanlen and Mallat (2019), [Joint Time-Frequency
  Scattering](https://arxiv.org/html/1807.08869v2).
- **R6.** Cluckers, Comte, Miller, Rolin and Servi (2017 version), [Integration
  of Oscillatory and Subanalytic Functions](https://arxiv.org/html/1601.01850v2),
  especially Remark 6.4 and the scope of Proposition 8.7.
- **R7.** Zokai and Wolberg (2005), [Image Registration Using Log-Polar
  Mappings](https://www-cs.ccny.cuny.edu/~wolberg/pub/tip05.pdf), including
  finite-border and new-detail limitations.
- **R8.** Abate (2008), [Discrete holomorphic local dynamical
  systems](https://pagine.dm.unipi.it/abate/articoli/artric/files/DiscLocHolDynSys.pdf),
  Theorem 2.1, Koenigs local conjugacy for a nonzero hyperbolic multiplier.
- **R9.** Besicovitch and Bohr, [Almost periodicity and general trigonometric
  series](https://projecteuclid.org/journals/acta-mathematica/volume-57/issue-none/Almost-periodicity-and-general-trigonometric-series/10.1007/BF02403047.pdf).
