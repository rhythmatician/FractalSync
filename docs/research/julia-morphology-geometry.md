# Intrinsic quadratic motion and Julia morphology

This note extends the sensitivity work in [#161](161-sensitivity-preconditioning.md)
and the [marked scale/turn analysis](271-julia-scale-turn-contours.md). It concerns
exact quadratic dynamics and the mathematical observables stated below.

The proof package separates two questions. An infinitesimal conjugacy, when it
exists with the stated regularity, determines a positive parameter-space length
density and quantitative whole-set transport bounds. Constructing that
conjugacy for a hyperbolic Julia family is a further analytic theorem. The Lean
results below prove the transport implications and several actual Julia-set
facts; they do not introduce the classical existence theorem as an axiom.

The follow-up [Cantor Julia construction](cantor-julia-contraction.md) now
discharges motion existence, actual Julia coverage, and parameter regularity
on one explicit disconnected parameter patch. The real-cusp and general-family
statements in this note keep their stated hypotheses.

The current escape-time renderer and its floating-point implementation are not
instances supplied by this increment. Its explicit image theorem applies to a
Lipschitz function of distance to a set.

## 1. Actual quadratic Julia sets on the real cusp arc

`QuadraticJuliaSet` defines the literal polynomial and its bounded-orbit set:

\[
f_c(z)=z^2+c,\qquad
K_c=\{z:\sup_{n\geq0}|f_c^n(z)|<\infty\},\qquad
J_c=\partial K_c.
\]

In Lean, boundedness is `BddAbove` of the range of the actual orbit norms.
The Julia set is the topological frontier of that set.

For

\[
c=r-r^2,\qquad \tfrac12\leq r\leq1,
\]

the following facts are proved directly from these definitions:

1. The closed disk of radius `r` is forward invariant, since
   \(|z^2+c|\leq r^2+c=r\). Its open disk therefore lies in the interior of
   `K_c`, and every Julia point has modulus at least `r`.
2. Every real `x > r` escapes. The proof gives the explicit lower bound
   \(f_c^n(x)\geq x+n(x-r)^2\), including at `r = 1/2`.
3. The real fixed point `r` belongs to `J_c`: its own orbit is bounded, and
   escaping real points occur arbitrarily near it.
4. Consequently, for `0 ≤ x ≤ r`,
   \(\operatorname{dist}(x,J_c)=r-x\).

`QuadraticJuliaInvariance` proves
\(f_c^{-1}(K_c)=K_c\) by removing or adjoining the first term of a bounded
orbit. Continuity then gives \(f_c(J_c)\subseteq J_c\). Thus the radial lower
bound holds at **every** iterate of a Julia point. It is not a finite sampling
assumption.

The separate sharpness theorem in `QuadraticJuliaSet` combines these lower
bounds with an onto correspondence whose displacement is at most `r-q`:

\[
d_H(J_{r-r^2},J_{q-q^2})=r-q,
\qquad \tfrac12\leq q\leq r\leq1.
\]

That theorem by itself is conditional on the supplied displacement bound.
The response-series and real-motion results below explain how such a bound
follows from dynamical response and actual trajectory derivatives.

## 2. The infinitesimal conjugacy series

On a patch admitting a differentiable conjugacy, differentiating
\(f_c\circ H_c=H_c\circ f_{c_0}\) gives the physical-point response equation

\[
V_c(f_c(z))=1+2zV_c(z).
\]

Write

\[
D_n(c,z)=\prod_{j=0}^{n-1}2f_c^j(z).
\]

`JuliaMotionDifferential` proves that this product is the actual spatial
derivative of the quadratic iterate and derives the response recurrence from
an actual locally valid differentiable conjugacy. `JuliaMotionSeries` then
proves the finite response identity

\[
V_c(z)=-\sum_{n=1}^{N}\frac1{D_n(c,z)}
       +\frac{V_c(f_c^N(z))}{D_N(c,z)}.
\]

Assume explicit expansion constants `C > 0`, `Λ > 1` with
\(|D_n(c,z)|\geq C\Lambda^n\), and a bounded response along the orbit.
The remainder tends to zero, so

\[
V_c(z)=-\sum_{n=1}^{\infty}\frac1{D_n(c,z)}.
\]

The checked geometric comparison gives the truncation estimate

\[
\left|V_c(z)+\sum_{n=1}^{N}\frac1{D_n(c,z)}\right|
\leq\frac{\Lambda^{-N}}{C(\Lambda-1)}.
\]

These are proofs about the actual orbit and a bounded solution of its
inhomogeneous response equation. They do not infer expansion from a finite
orbit trace, nor do they construct the differentiable conjugacy. On the real
cusp arc, the actual-Julia radial theorem supplies the orbit lower bound
needed for the expansion product.

## 3. A positive conformal motion density

For a nonempty invariant set `J` and a bounded response field `V`, define

\[
k=\sup_{z\in J}|V(z)|.
\]

`JuliaMorphologyMetric.motionGain_pos` proves `k > 0` from the response
equation. If `k` vanished, both `V(z)` and `V(f_c(z))` would vanish, contradicting
the constant `1` in that equation. Positivity is not an extra metric hypothesis.

For every complex parameter tangent `v`, the pointwise response satisfies

\[
|V(z)v|\leq k|v|.
\]

The corresponding conformal quadratic form is \(k^2|dc|^2\). On a compact
fixed label set, joint continuity of the **response field** implies continuity
of `k`. A transported label set gives the same supremum as its image. None of
these results asserts differentiability of a supremum, so they do not silently
promote this density to a smooth Riemannian tensor.

A finite-cover theorem records what a numerical certificate would require.
If the response is `L`-Lipschitz on `J`, samples cover `J` within radius `δ`, and
sampled response norms are at most `B`, then

\[
k\leq B+L\delta.
\]

Both the covering property and the spatial Lipschitz bound are explicit
premises. Orbit truncation control at sampled points alone does not certify a
supremum over an entire Julia set.

## 4. From point derivatives to whole-set and image bounds

`JuliaMorphologyTransport` uses the finite-dimensional absolutely continuous
fundamental theorem already in the package. If every labelled trajectory is
absolutely continuous and its actual derivative is bounded almost everywhere
by one integrable `speed(t)`, it proves

\[
d_H(H_a(S),H_b(S))\leq\int_a^b\operatorname{speed}(t)\,dt.
\]

The proof constructs correspondences in both directions from the common
labels. It also proves that the extended Hausdorff distance is finite before
using the real-valued Hausdorff distance. This avoids Mathlib's convention
that conversion of an infinite extended distance to a real returns zero.

`JuliaMotionTransport` proves the actual complex-to-real chain rule

\[
\frac{d}{dt}H(c(t),z)=W(c(t),z)c'(t)
\]

and obtains the preceding Hausdorff bound with
\(\operatorname{speed}(t)=k(c(t))|c'(t)|\). The hypotheses include the actual
derivatives, absolute continuity of the trajectories, and integrability of
the chosen length density. These assumptions are not replaced by an assumed
endpoint Hausdorff bound.

### The existing graph metric

For a certified positive majorant `b` of the response norm, take
\(\rho=1/b\). The existing `ScaleMetric.metric` gives

\[
G_\rho(v,v)
=b^2\bigl(|v|^2+\alpha^2\langle u,v\rangle^2\bigr)
\geq b^2|v|^2.
\]

Lean derives point-speed, whole-set Hausdorff, and image bounds from this
inequality. The rank-one term is nonnegative for any supplied `u`; identifying
`u` with an actual ruler gradient remains the responsibility of an instance
using that interpretation. No signed-distance premise is needed for the
comparison itself.

### The specified image observable

`JuliaDistanceImage` defines

\[
I_A(x)=\psi\left(\frac{\operatorname{dist}(x,A)}{\varepsilon}\right),
\qquad \varepsilon>0,
\]

where `ψ` has Lipschitz constant `Lψ`. For finite extended Hausdorff distance,

\[
\operatorname{dist}(I_A(x),I_B(x))
\leq\frac{L_\psi}{\varepsilon}\,d_H(A,B).
\]

Nonempty compact sets satisfy that finiteness premise. The same constant
controls the maximum pixel distance on any finite sampling grid. Combining
this result with the derivative-derived graph length gives a complete checked
bound for this explicit renderer.

This result does not establish a bound for escape-time coloring, changing
camera parameters, a perceptual image metric, or floating-point execution.

## 5. The real cusp coordinate

`JuliaCuspGeometry` checks the actual coordinate and inverse polynomial

\[
s(c)=\frac{1-\sqrt{1-4c}}2,\qquad c(s)=s-s^2.
\]

On `0 ≤ c ≤ 1/4`, the coordinate lies in `[0,1/2]`. Below the cusp,

\[
s'(c)=\frac1{\sqrt{1-4c}},\qquad
d\ell^2=\frac{dc^2}{1-4c},\qquad
\int_a^b\frac{dc}{\sqrt{1-4c}}=s(b)-s(a).
\]

The checked parameter-speed identity is

\[
\frac{|(1-2s)v|}{\sqrt{1-4c(s)}}=|v|,
\qquad s<\tfrac12.
\]

Thus constant coordinate speed has constant length speed despite the
singular coefficient in `c`. The endpoint has finite length; a divergent
metric coefficient does not by itself imply infinite distance.

For actual Julia motion on this arc, the radial bound gives
\(|D_n|\geq(2r)^n\), where `r = 1-s > 1/2`. The series therefore bounds the
physical response by \(1/(1-2s)\).

The real-motion specialization also has a shorter direct proof. Put
\(M=\sup_{z\in J_c}|V_c(z)|\). Forward invariance and the response equation give

\[
2r|V_c(z)|\leq |V_c(f_c(z))|+1\leq M+1.
\]

Taking the supremum yields \((2r-1)M\leq1\). Thus boundedness of the supplied
response, rather than a supplied numerical envelope for it, implies the sharp
bound. Multiplication by the actual parameter velocity `dc/ds = 1-2s` gives
unit point speed. Absolute continuity and the onto-motion premises then give
the sharp Hausdorff upper bound, while the actual-Julia radial witness supplies
the matching lower bound. The exact real-motion theorem uses this direct
supremum argument; the series estimates are independently available.

The resulting theorem is
`JuliaRealMotion.real_julia_hausdorff_eq_of_bounded_motion`. It proves
\(d_H(J_{a-a^2},J_{b-b^2})=b-a\) for `0 ≤ a ≤ b < 1/2`. Neither a numerical
response bound nor an endpoint displacement bound is a premise of that
theorem. The hypotheses supply the actual derivatives, onto set transport,
initial identity, absolute continuity, boundedness of the infinitesimal field,
and its differentiated conjugacy equation.

Existence of that onto differentiable motion, with the required bounded
response and AC trajectories, remains a classical analytic input. The exact
all-pairs Julia formula is not an unconditional Lean theorem in this increment.
The derived-motion specialization concerns `0 ≤ a ≤ b < 1/2` in the `s`
coordinate. Identifying the limiting transported set at `b = 1/2` with the
actual parabolic Julia set requires an additional endpoint theorem; the finite
coordinate-length limit alone does not supply that identification.

## 6. Marked effects and finite landmarks

Using the actual derivatives from `JuliaMarkedBranch`, the new metric module
checks

\[
(DS_c[v])^2+(DT_c[v])^2
=\frac{4}{|m(c)|^2|1-m(c)|^2}|v|^2,
\qquad m(c)=1-\sqrt{1-4c}.
\]

The square-root branch domain and `m ≠ 0` are explicit. This form is positive
on every nonzero tangent there. A repelling multiplier is additionally needed
for the inverse-return dynamical interpretation, but not for the differential
identity. Equal natural-log/radian weights are part of the stated observable.

For finitely many complex-differentiable landmarks `p_j`, Lean also checks

\[
\sum_j w_j|Dp_j[v]|^2
=\left(\sum_jw_j|p_j'|^2\right)|v|^2.
\]

The identity allows signed weights. A positive metric follows when all weights
are nonnegative and some positive-weight landmark has a nonzero derivative.
These finite observations do not imply a lower bound on full morphology change.

## 7. The global obstruction and its boundary

`JuliaMorphologyObstruction` proves the general separated-sequence implication.
Suppose `c_n → c`, while the output stays at least `η > 0` away from its value
at `c`. No finite Lipschitz output bound can hold in a proposed parameter
distance `ρ` for which `ρ(c_n,c) → 0`. An eventual estimate
\(0\leq\rho(c_n,c)\leq C\,d(c_n,c)\) is one sufficient condition.

The formal theorem assumes the separated output sequence. It does not prove
parabolic implosion or instantiate that sequence for the actual Julia family.
The classical discontinuity result therefore remains an external analytic
input to the conclusion about a globally finite smooth metric. A topology
change alone is not the stated obstruction.

## Classical sources and originality

The conventional Julia-motion inputs and the real-cusp estimate are discussed
in the following primary sources:

- Yi-Chiuan Chen and Tomoki Kawahira,
  [Simple Proofs for the Derivative Estimates of the Holomorphic Motion near Two Boundary Points of the Mandelbrot Set](https://arxiv.org/abs/1808.08335).
  The real-axis derivative bound, radial estimate, and cusp Hausdorff limit
  motivate the specialization above.
- Yi-Chiuan Chen and Tomoki Kawahira,
  [From Cantor to Semi-hyperbolic Parameters along External Rays](https://arxiv.org/abs/1803.03130).
  The inverse-orbit derivative series is a standard tool for holomorphic motion.
- Adrien Douady,
  [L'ensemble de Julia dépend-il continûment du polynôme ?](https://www.numdam.org/item/10.5802/xups.1994-03.pdf).
  This is a classical source for discontinuity phenomena, not a theorem added
  to Lean by the present work.

The all-pairs real-cusp identity is an elementary consequence of the derivative
upper bound and the radial lower witness. No claim of a new research theorem
or a new formalization of general hyperbolic stability is made here. The
contribution is a checked combination of actual quadratic-set facts,
response-series estimates, length comparisons, and observable-specific bounds.

## Verification and application obligations

The [formal inventory](../../formal/README.md) records the exact checked
modules and declaration counts. Verification uses the repository's unchanged
Lean 4.24.0 and Mathlib pins, with the full package build and transitive axiom
audit. The standard axiom allowlist remains unchanged.

This increment adds 90 explicit theorem/lemma declarations across eleven
modules, including one private helper. The package total is 2,127 explicit
declarations. These counts include supporting lemmas and are not counts of
independent research results.

Validation completed on 2026-12-02:

```text
lake build --wfail
Build completed successfully (2947 jobs).

lake env lean Audit.lean
Transitive axioms: [propext, Classical.choice, Quot.sound]
Axiom audit passed for 4614 project declarations
```

All eleven modules are imported by the package umbrella. The dependency pins,
Lake manifest, and audit allowlist are unchanged.

An application still needs to supply the motion and its analytic regularity,
a certified response majorant on the region traversed, and the intended
observable. A finite provider additionally needs its own covering, truncation,
and arithmetic error evidence. These proofs add development-time mathematics;
they do not select a new production ruler or change Rust runtime behavior.
