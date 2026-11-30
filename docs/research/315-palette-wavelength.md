# Palette wavelength, phase, and visual alignment

Research increment for [#315](https://github.com/rhythmatician/FractalSync/issues/315).
The motivating observation is the Lateralus “human” rehearsal: stretching the
Julia gradient appeared to organize colors into broader regions. This note
identifies mathematical mechanisms and limits. It does not define or prove
perceptual alignment, and the new fixtures do not reconstruct that rehearsal.

## Results that affect the design

1. Wavelength controls contrast through the *unwrapped* scalar coordinate.
   A positive wavelength change scales its differential exactly. A Lipschitz
   palette gives a contrast envelope that shrinks inversely with wavelength.
2. The existing sine RGB palette has an additional quadrature identity. For
   the same differentiable scalar field, changing `N=32` to `N=288` reduces
   the Euclidean RGB directional derivative norm to at most
   `sqrt(2)/3 ≈ 0.4714` of its previous value, regardless of the two phases.
   This concerns the base palette, before accent, quantization and lighting.
3. Neither result makes image variance or pairwise color differences monotone.
   Cyclic colors can initially coincide and separate when stretched. The
   committed Julia comparisons demonstrate increasing variance alongside
   decreasing neighboring-pixel differences.
4. Phase compensation can hold a chosen scalar level at a chosen palette
   color during stretching. Inverse wavelength provides a finite control
   coordinate for exact flattening and a precise first-order join condition.
5. The finite smooth count is smooth on strict stopping branches; its
   square-root palette coordinate additionally needs a positive count. Threshold
   crossings, unresolved masks and postprocessing require separate treatment.
   The current accent formula is not periodic in its wrapped coordinate.

These are standard calculus, periodicity and norm arguments applied to the
actual palette and a finite quadratic-orbit model. No originality claim is made.

## Shader correspondence

The inspected source is `main` at
`6798be8b35dbbf9a0a9148c72a6c455b0ed48a31`:

| Source | Relevant behavior |
| --- | --- |
| [`shared/shaders/julia.frag`](../../shared/shaders/julia.frag) | Quadratic iteration; squared bailout radius `1e10`; cap `min(maxIter,1024)`; radius-normalized log-log count; square-root cycle coordinate; sine palette; optional steps, accent and lighting |
| [`frontend/src/lib/juliaRenderer.ts`](../../frontend/src/lib/juliaRenderer.ts) | Default cycle parameter `32`, default iteration budget `500`, parameter smoothing and uniform uploads |
| [`runtime-core/examples/rehearse_lateralus_full.rs`](../../runtime-core/examples/rehearse_lateralus_full.rs) | Authored rehearsal presentation state; a seed alone does not identify an approved frame |

Let `n` denote a positive smooth escape count, not the iteration budget, and
let `N` denote the palette-cycle parameter. Above the shader's `N=1e-9` floor,
write

\[
u(x)=\sqrt{n(x)},\qquad \lambda=\sqrt N,\qquad
q(x)=u(x)/\lambda+\phi,\qquad C(x)=P(q(x)).
\]

The shader applies `fract` before adding its palette phase. For a genuinely
one-periodic palette this has the same color as the unwrapped expression.
Its phase includes `u_hue + 0.02*u_time`, so even a fixed authored hue does not
give a fixed phase unless that time drift is accounted for.

## General field and palette results

For a differentiable real scalar field on a normed space, fixed wavelength
and phase, and a differentiable vector-valued palette, Lean checks the actual
Fréchet derivative

\[
DC_x=DP_{q(x)}\circ(\lambda^{-1}Du_x).
\]

For `n>0`, the unwrapped spatial rule specializes conventionally to

\[
\nabla q=\frac{\nabla n}{2\sqrt n\sqrt N}.
\]

Thus multiplying `N` by nine divides this differential by three. The palette
differential is evaluated at a new phase, so an exact threefold RGB scaling
does not follow. At critical points `Du=0`, the color differential is zero;
this supplies no inverse-gradient estimate for physical band thickness.

If `P` is one-periodic, Lean proves `P(fract q)=P(q)` and the corresponding
derivative through the wrapped expression, including at integer `q`. Ideal
wraps alone do not create a seam. Continuity and differentiability of the
palette, including how it joins at a cycle boundary, remain essential.

If `P` is `L`-Lipschitz and `lambda>0`, then

\[
\|C(x)-C(y)\|\le\frac L\lambda |u(x)-u(y)|.
\]

Lean also checks the squared bound and its sum with arbitrary nonnegative
sample weights around a selected scalar anchor. These are bounds around
`P(anchor/lambda+phase)`, not claims that this color is the empirical mean.
For a uniformly bounded field and fixed phase, the actual color field
converges uniformly to `P(phase)` as wavelength tends to infinity. The result
does not assert that contrast decreases at every intermediate wavelength.

An unwrapped phase band `[a,b)` in cycle `k` is the scalar preimage

\[
\lambda(k+a-\phi)\le u(x)<\lambda(k+b-\phi).
\]

Its width in scalar-value space is `lambda*(b-a)`. Its shape and connected
components are determined by the level sets of `u`. A local physical-width
estimate requires a nonzero gradient and control of its variation; the scalar
identity alone does not establish that visible regions merge or grow monotonically.

## A stronger result for the current base palette

The unaccented, full-saturation palette is

\[
P_j(q)=\tfrac12+\tfrac12\sin(2\pi(q+\delta_j)),\qquad
(\delta_0,\delta_1,\delta_2)=(0,0.15,0.25).
\]

The first and third channels are in quadrature. Consequently,

\[
\|P'(q)\|_2^2
=\pi^2\left[1+\cos^2(2\pi(q+0.15))\right],
\qquad \pi^2\le\|P'(q)\|_2^2\le2\pi^2.
\]

The Lean module represents Euclidean RGB derivative energy as the explicit
sum of three squared channel derivatives, avoiding the different default
norm of a product type. It checks both the actual channel derivative and
these energy bounds. For arbitrary old/new phases and the same scalar
directional derivative `d`,

\[
E(q_{new},d/3)\le\frac29 E(q_{old},d).
\]

Taking square roots gives the `sqrt(2)/3` upper bound above. Applying the
same bound to coordinate directions also bounds the Frobenius norm of the
spatial color Jacobian. A fixed positive saturation factor multiplies both
sides equally. This is not a theorem about a perceptual color space.

Even this palette has a simple nonmonotone pairwise example. For scalar
values `u=0` and `u=1`, wavelength `1` assigns identical colors by periodicity.
At wavelength `3`, their phases are `0` and `1/3`: the third channel changes
from equal values to a difference of `3/4`. Local differential contraction
and finite-sample coherence are different properties. Smaller wavelength
increments also need not contract the local RGB derivative; the numerical
probe includes a `N=32` to `N=40` example.

## Where finite Julia derivatives apply

The Lean model follows the actual finite quadratic orbit jointly in parameter
and initial point,

\[
F_0(c,z)=z,\qquad F_{m+1}(c,z)=F_m(c,z)^2+c.
\]

For radius `R>1`, positive first bailout index `m` within the cap, assume

\[
|F_k(c,z)|<R\quad(1\le k<m),\qquad |F_m(c,z)|>R.
\]

Lean proves that these strict conditions retain the same first bailout in
one neighborhood of `(c,z)`. On that neighborhood the selected finite count

\[
\mu_m(c,z)=m-
\frac{\log(\log|F_m(c,z)|/\log R)}{\log2}
\]

is smooth of every finite order. If its value is positive, its square root
is also smooth. This is the shader's indexing for loop index `i=m-1`, before
numerical clamps and the positive-count mask. It does not identify this finite
quantity with an infinite escape potential.

The log-log correction does not make all stopping branches agree exactly.
Lean checks, for every `R>1` and real `c>0`, that evaluating the next-index
formula at `R^2+c` gives a smaller count than the previous-index formula at
`R`. This proves a branch-expression mismatch, not a complete global
discontinuity theorem for the selected two-variable field. A separate
70-digit calculation with `R=1e5,c=1` gives a mismatch of approximately
`-6.2655e-12` iterations. That tiny value is not evidence of a visible defect.

Finite nonescape is only unresolved status. A cap cannot certify Julia-set
membership. The shader outputs black for unresolved or nonpositive counts;
our fixtures verify that every escaped sample has a positive count. The
uniform palette-collapse result applies to the eligible scalar field, while
unresolved black regions can remain in the framebuffer.

## Temporal control and an anchored flattening coordinate

For differentiable time traces, Lean checks

\[
\dot q=\frac{\dot u}{\lambda}
-\frac{u\dot\lambda}{\lambda^2}+\dot\phi,
\qquad \dot C=\dot q\,P'(q).
\]

The field derivative may include parameter and camera motion, but it must
exist. The square-root specialization is also checked under `n,N>0`:

\[
\dot q=\frac{\dot n}{2\sqrt n\sqrt N}
-\frac{\sqrt n\dot N}{2N\sqrt N}+\dot\phi.
\]

The exact shader correspondence additionally requires the cycle floor to be
inactive. Smooth controls alone do not supply differentiability of a changing
escape branch, mask, quantizer or final shading pipeline.

Choose an anchor `a(t)` and desired anchor phase `theta(t)`:

\[
q=\frac{u-a}{\lambda}+\theta,
\qquad \phi=\theta-\frac a\lambda.
\]

The anchor's color stays at `P(theta)`. The wavelength-induced drift now
depends on `u-a`, and field motion on `dot u-dot a`. Lean checks the derivative
and the sufficient coordinate-speed bound

\[
|\dot q|\le V/\lambda_{min}
+DW/\lambda_{min}^2+H
\]

when `|u-a|<=D`, `|dot u-dot a|<=V`, `|dot lambda|<=W`,
`|dot theta|<=H`, and `lambda>=lambda_min>0`. A palette-derivative norm bound
converts this into a color-speed bound.

For authoring an exact flattening endpoint, use inverse wavelength
`kappa=1/lambda`:

\[
q=\kappa(u-a)+\theta.
\]

At `kappa=0`, all eligible samples have the same palette color. If also
`dot kappa=0`, Lean proves that their coordinate derivatives all equal
`dot theta`; the fixed differentiable palette inherits this first-order
matching. This parameterization avoids representing an infinite wavelength.
It is a candidate control design, not an implemented renderer change or a
global smoothness guarantee. A live median anchor may change nonsmoothly
when sample order or eligibility changes; its regularity needs its own policy.

## Distribution-aware screen measures

The following finite-sum identities are conventional derivations and are
checked numerically, separately from the Lean results. For nonnegative
normalized weights `w_i`, define the actual sample moments

\[
S_k(\lambda)=\sum_i w_i e^{2\pi i k u_i/\lambda}.
\]

The mean of sine channel `j` is

\[
\bar C_j=\tfrac12+
\tfrac12\operatorname{Im}\left(e^{2\pi i(\phi+\delta_j)}S_1\right).
\]

Its second moment is

\[
\mathbb E[C_j^2]=\tfrac38+
\tfrac12\operatorname{Im}\left(e^{2\pi i(\phi+\delta_j)}S_1\right)
-\tfrac18\operatorname{Re}\left(e^{4\pi i(\phi+\delta_j)}S_2\right).
\]

These predict mean RGB and RGB variance without a uniform escape-value
assumption. The concentration `|S_1|` is invariant under a common phase shift;
actual RGB variance need not be. Neither is a validated perceptual alignment
score. Visibility masks, lighting and temporal consistency are additional inputs.

For a Hilbert-valued palette, the weighted pairwise variance identity and
the Lipschitz bound give `Var(C)<=L^2*Var(u)/lambda^2`. This variance bound is
not the same theorem as the Lean anchor-dispersion bound and is not separately
formalized here. A shrinking upper bound does not force measured variance to
shrink at every step.

## Reproducible numerical evidence

Run from the repository root with the project Python environment and Pillow
from `formal/checks/requirements.txt`:

```sh
.venv/bin/python formal/checks/check_palette_wavelength.py
```

The script writes [structured results](../../formal/checks/palette-wavelength-results.json)
and the panel below. Optional `--output` and `--image` arguments permit a
separate repeat. Arithmetic is binary64, except for the 70-digit Decimal
threshold calculation. Statistics use unquantized RGB values in `[0,1]`;
only the displayed PNG is rounded to 8-bit channels.
Three frozen `240x180` fields use cap `500`, radius
`1e5`, pixel-center sampling and width `3.2`. There is no antialiasing, accent,
step coloring, lighting, GPU comparison or audio. Black means unresolved.
The same field and mask are reused for every palette treatment.

![Frozen scalar fields under wavelength and phase changes](assets/palette-wavelength/comparison.png)

For the new fixed view at Lateralus seed `c=-0.745+0.113i`:

| Palette treatment | RGB variance over resolved pixels | Neighbor RGB RMS difference |
| --- | ---: | ---: |
| `N=32`, phase zero | 0.197347 | 0.380898 |
| `N=288`, phase zero | 0.231867 | 0.333972 |
| `N=288`, median scalar color anchored | 0.181738 | 0.333264 |

The variance increase is a measured counterexample to a universal finite-step
coherence claim. Neighbor RMS is a sampled finite difference, not the
continuous derivative from the Lean theorem. It includes pairs across different
stopping branches, and finite sampling can alias multiple palette turns.

The checks also cover a generic one-channel derivative counterexample, the
specific RGB quadrature identity and contraction envelope, a two-point
pairwise counterexample, nonuniform sample weights, harmonic moment identities,
uniform-collapse bounds and an accent wrap jump. Repeated JSON and PNG outputs
were byte-identical in the recorded environment. These are finite numerical
checks, not floating-point correctness certificates.

## Full-shader failure cases and remaining work

The shader mixes an accent using `smoothstep(0.25,0.75,tColor)` and then
multiplies by `1+0.25*accent*tColor`. With nonzero accent those terms generally
do not join periodically at `tColor=0/1`; the probe supplies a nonzero jump
example. Optional step coloring is deliberately nonsmooth. Lighting, distance
estimation, derivative gating, stripe history and clipping add other spatial
and temporal effects. The base-palette smoothness and gain theorems do not
cover them.

The useful next experiment is a matched, audio-synchronized capture of the
authored rehearsal, varying wavelength and anchor policy independently while
recording masks and final shaded output. Compare local contrast, circular
moments, RGB/perceptual-space dispersion, temporal variation and human
judgments. Establish whether accent wrapping should change through a separate
renderer decision. GPU precision, camera/c motion, changing masks, dynamic
anchor selection and perceptual prediction remain open.

This increment changes research artifacts only. Any adopted shared control or
metric belongs in Rust `runtime-core` under ADR 0001. No new training gate,
Physics change or ColorIntent contract is introduced. Keep #315 open for
the rendered-motion and visual-evaluation work.

## Checked boundary

| Lean module | Checked content |
| --- | --- |
| `PaletteSpatial` | Periodic wrap removal, actual Fréchet chain rules, pairwise and weighted anchor-dispersion envelopes, uniform bounded-field color convergence |
| `PaletteSinusoid` | Actual sine-channel derivative, explicit Euclidean RGB energy identity/bounds, triple-wavelength contraction and a pairwise obstruction |
| `PaletteTemporal` | Temporal and square-root chain rules, cycle scaling, anchoring, rate budgets, inverse-wavelength flattening and first-order matching |
| `PaletteEscape` | Actual finite orbit smoothness, first-cap bailout selection and local stability, selected log-log/square-root smoothness, finite-unresolved sentinel and threshold-expression mismatch |

See the [exact declaration inventory](../../formal/README.md) and
[verification record](verification.md). Formal statements use exact real and
complex arithmetic and retain their explicit hypotheses. They do not verify
IEEE evaluation, GLSL execution, filtering or a perceptual model.
