# Constructed Cantor Julia motion and certified morphology

This extends [the Julia morphology proofs](julia-morphology-geometry.md). The
previous results connected a supplied differentiable motion to whole-set
transport. This increment constructs the motion for an explicit complex
parameter rectangle, proves that it covers the actual Julia sets, and supplies
its parameter derivatives and quantitative bounds.

All statements use the existing definitions

\[
f_c(z)=z^2+c,\qquad K_c=\{z:(f_c^n(z))_{n\ge0}\text{ is bounded}\},
\qquad J_c=\partial K_c.
\]

The certified parameter patch and common inverse domain are

\[
P=\left\{c:\frac32\le\Re c\le\frac{13}{8},\quad
                  |\Im c|\le\frac18\right\},\qquad
D=\left\{z:|\Re z|\le1,\quad |\Im z|\le\frac74\right\}.
\]

Every parameter in `P` satisfies `|c| < 2`. Set transport and finite
approximation hold on this **closed** patch. Complex parameter derivatives
are proved on its **open interior** `P°`.

## Main result and scope

For every `c,d ∈ P`, the formal construction yields an onto correspondence
between the actual Julia sets with point displacement at most `3 |c-d|`.
Consequently,

\[
\boxed{d_H(J_c,J_d)\le3|c-d|.}
\]

Motion existence, convergence, onto coverage, and the displacement estimate
are conclusions. There is no assumed holomorphic motion, no assumed Julia
correspondence, and no finite orbit sample standing in for the whole set.

On `P°`, the same construction has actual complex parameter derivatives. A
sharper, varying bound gives the positive dynamical ruler

\[
\rho(c)=2\sqrt{\Re c-1}-1,\qquad
|\partial_c\pi_c(\omega)|\le\frac1{\rho(c)}.
\]

Here `π_c` is the constructed infinite binary-address map. This is a
certified upper envelope obtained from quadratic expansion and the chosen
enclosure. It is not an optimal sensitivity formula or a claim that this
particular enclosure produces a unique canonical geometry.

The patch is one explicit region of disconnected Julia dynamics. These
theorems do not extend the certificate to every escaping parameter, the
Mandelbrot boundary, parabolic parameters, or Shore crossings. They do not
select a replacement production ruler.

## 1. A complete enclosure of bounded orbits

`QuadraticJuliaEscape` proves that `|c| ≤ 2` and boundedness of a forward
orbit imply `|f_c^n(z)| ≤ 2` for every `n`. The proof uses

\[
|z^2+c|\ge |z|^2-|c|
\]

to show at least linear growth from any starting norm greater than two.
Thus `K_c` is the intersection of the closed preimages of the radius-two
disk, and is compact.

`JuliaCantorEnclosure` then sharpens this disk enclosure on `P`. If `z ∈ K_c`,
the next iterate is also in `K_c`, and

\[
|z^2+\Re c|\le |f_c(z)|+|\Im c|\le\frac{17}{8}.
\]

The exact identity

\[
|z^2+a|^2=(|z|^2-a)^2+4a(\Re z)^2,\qquad a=\Re c,
\]

gives `|Re z| ≤ 1`. Applying that bound to the next iterate, together with
its norm bound, gives `|Im z| ≤ 7/4`. Therefore **every bounded orbit lies
in `D`**, at every iterate.

The real-part equation also gives

\[
|z|\ge\sqrt{\Re c-1}>\frac12,
\qquad |z|\ge\frac23.
\]

These are exact consequences of actual orbit boundedness. They are not
numerical interval observations. In particular, the critical point zero
does not have a bounded orbit on this patch.

## 2. Explicit inverse branches and their constants

`JuliaCantorRectangle` defines

\[
g_{0,c}(z)=i(c-z)^{1/2},\qquad g_{1,c}(z)=-g_{0,c}(z),
\]

using the same principal complex-power convention as the existing marked
fixed-point proofs. On `P × D`, `Re(c-z) ≥ 1/2`, so the square root stays
on one consistent branch. The proofs establish all of the following:

- `f_c(g_{b,c}(z)) = z`.
- Both branches map `D` into `D`.
- The upper branch has imaginary part at least `2/3`; the lower branch has
  imaginary part at most `-2/3`.
- The two branches exhaust all preimages of the quadratic map.
- Equal branch labels satisfy the joint estimate
  \[
  |g_{b,c}(z)-g_{b,d}(w)|
  \le\frac34\bigl(|z-w|+|c-d|\bigr).
  \]

For the last statement, factor the difference of the squared roots:

\[
(u-v)(u+v)=(z-w)-(c-d).
\]

For two upper roots, `|u+v| ≥ 4/3` follows from their imaginary parts.
The lower-root case has the same norm estimate. Hence both the spatial
contraction constant and the parameter Lipschitz constant may be taken as

\[
q=L=\frac34.
\]

The proof certifies a particular inverse domain. It does not assume that
raw square-root branches are Euclidean contractions on arbitrary domains.

## 3. Constructing all infinite addresses

`ContractingAddress` supplies a general construction for a complete,
nonempty, bounded metric space with uniformly contracting branch maps.
For a binary sequence `ω`, act on bounded sequences by

\[
(T_\omega u)_n=g_{\omega_n,c}(u_{n+1}).
\]

The sup metric makes `T_ω` a contraction. Mathlib's contraction theorem
constructs its unique fixed sequence, including every tail. The construction
also proves convergence of actual finite pullbacks, independence of the
terminal point, and the perturbation estimate `L/(1-q)`.

`JuliaCantorCoding` instantiates this on the closed rectangle subtype and
defines `π_c(ω)=u_0`. Coherence gives

\[
f_c(u_n)=u_{n+1}.
\]

Every constructed orbit is bounded because all its points lie in `D`, so
`π_c(ω) ∈ K_c`. Conversely, label each step of the actual forward orbit of
any `z ∈ K_c` by its inverse branch. The enclosure proves that this entire
orbit stays in `D`; uniqueness of the fixed sequence recovers `z` exactly.
Thus

\[
\pi_c(\{0,1\}^{\mathbb N})=K_c.
\]

Disjoint upper and lower branch images make the address unique. The
`addressOf` selection in Lean uses classical choice, with its inverse and
uniqueness laws proved. This is an exact mathematical construction, not an
extracted finite-precision itinerary algorithm.

The total Lean function `addressPoint` is assigned zero outside `P`. No
analytic extension of that totalized function across the boundary of `P`
is claimed. All derivative statements restrict to `P°`.

## 4. Identifying the actual Julia set

The filled set's frontier must still be identified; bounded symbolic
orbits alone do not supply that step.

`JuliaCantorFrontier` proves the actual derivative-product estimate

\[
|(f_c^n)'(z)|=\prod_{j=0}^{n-1}|2f_c^j(z)|
\ge\left(\frac43\right)^n,\qquad z\in K_c.
\]

If `z` were an interior point of `K_c`, a closed disk of some radius `R>0`
around it would lie in `K_c`. Every iterate is holomorphic and bounded by
two on that disk. The formalized Cauchy estimate would then give

\[
|(f_c^n)'(z)|\le\frac2R
\]

for every `n`, contradicting exponential expansion. Hence `K_c` has empty
interior. Its proved closedness now gives

\[
J_c=\partial K_c=K_c.
\]

The Julia motion is therefore about the project's literal frontier
definition. No equivalence with a separately defined normal-family Julia
set is imported or assumed.

## 5. Motion, derivatives, and the inverse-orbit series

Transport fixes the source point's unique address:

\[
H_{c,d}(z)=\pi_d(\operatorname{address}_c(z)).
\]

`JuliaCantorMotion` proves initial identity, onto Julia images, inverse and
composition laws, injectivity, and the exact intertwining relation

\[
f_d\circ H_{c,d}=H_{c,d}\circ f_c\quad\text{on }J_c.
\]

The topology module constructs the homeomorphism from the compact binary
sequence space to each actual Julia set, so these correspondences also
preserve the spatial topology.

`JuliaCantorHolomorphic` proves that each finite inverse composition is
complex differentiable in the parameter. The geometric error estimate is
uniform across `P`, so Mathlib's holomorphic uniform-limit theorem gives
actual complex differentiability of `c ↦ π_c(ω)` on `P°`.

Write `V_c(ω)=∂_c π_c(ω)` and let `σ` remove the first symbol. Differentiating
the proved shift relation gives

\[
V_c(\sigma\omega)=1+2\pi_c(\omega)V_c(\omega).
\]

The uniform parameter estimate gives `|V_c(ω)| ≤ 3`. These conclusions
discharge the earlier response-series hypotheses. `JuliaCantorResponse`
proves

\[
V_c(\omega)=-\sum_{n=1}^{\infty}
\frac1{(f_c^n)'(\pi_c(\omega))},
\]

with truncation error

\[
\left|V_c(\omega)+\sum_{n=1}^{N}
\frac1{(f_c^n)'(\pi_c(\omega))}\right|
\le3\left(\frac34\right)^N.
\]

This is the derivative of the constructed motion, rather than a hypothetical
bounded solution of the response equation.

## 6. Dynamical ruler and whole-set length

Using the sharper orbit radius `sqrt(Re c-1)` in the geometric series yields

\[
|V_c(\omega)|\le\frac1{2\sqrt{\Re c-1}-1}=\frac1{\rho(c)}.
\]

Thus the positive conformal form

\[
G_c(v,v)=\frac{|v|^2}{\rho(c)^2}
\]

controls the speed of every coded Julia point. The path theorem applies
this to an absolutely continuous parameter path inside `P°`. The absolute
continuity of each transported point is derived from the proved parameter
Lipschitz bound. The chain rule uses its actual complex derivative.

The length density is proved integrable from parameter-path absolute
continuity and containment in the patch. The resulting estimate is

\[
\boxed{d_H(J_{\gamma(a)},J_{\gamma(b)})
\le\int_a^b\frac{|\gamma'(t)|}{\rho(\gamma(t))}\,dt.}
\]

The only input-path hypotheses are absolute continuity, containment in
`P°`, and ordered endpoints. They are not
assumptions about existence, regularity, or coverage of an unknown Julia
motion. The enclosure fixes the numerical certificate; a more precise
domain or expansion estimate could improve its constants.

The existing `ScaleMetric` graph form also dominates this conformal length:
its extra rank-one term is nonnegative. `hausdorffDist_le_graphLength`
therefore supplies a whole-Julia bound for that form with `rho = radialRuler`.
The graph corollary retains integrability of its length as a premise because
its additional direction field is arbitrary. The conformal path theorem
above needs no such extra premise.

## 7. Finite approximation and the explicit image observable

The finite cloud uses **every** binary word of length `N`, pulling terminal
point zero back through the corresponding exact branches. Its cardinality
is at most `2^N`, and the whole-set Hausdorff error satisfies

\[
d_H(\operatorname{cloud}_{c,N},J_c)\le6\left(\frac34\right)^N.
\]

The terminal point need not itself lie in the Julia set. The proved
finite-pullback error compares each cloud point with its infinite address,
and every infinite address has a word in the cloud. Both directions of
Hausdorff approximation are covered.

This is a rigorous finite covering result. Its exponential point count
does not make it an efficient renderer, and retaining an arbitrary small
subset of the words does not preserve the whole-set guarantee. Numerical
evaluation additionally needs a justified rounding-error budget; the
present cloud is defined using exact complex arithmetic.

For the already specified distance-field image

\[
I_c(x)=\psi\!\left(\frac{\operatorname{dist}(x,J_c)}r\right),
\qquad r>0,\qquad\operatorname{Lip}(\psi)\le K,
\]

the unconditional parameter bound gives

\[
\operatorname{dist}(I_c(x),I_d(x))\le\frac{3K}{r}|c-d|.
\]

The same constant controls the maximum output distance over any finite
pixel grid. The scale `r` remains explicit, so increased image sensitivity
at small spatial scales is not hidden in a parameter-only constant. These
are statements about the specified distance-field observable, not about
escape-time coloring, moving cameras, perceptual similarity, or current
Rust floating-point rendering.

## 8. External-library compatibility assessment

The following source revisions were inspected before choosing the proof
route. They were not built or transitively audited in this increment, and
none was added as a dependency or copied into the project.

| Repository | Inspected revision | Relevant material and compatibility |
| --- | --- | --- |
| [Ray](https://github.com/girving/ray/tree/75d38a904591d9ae222c5ee99952815ef07b60d9) | `75d38a904591d9ae222c5ee99952815ef07b60d9` | Lean/Mathlib 4.35; analytic limits, contracting inverse constructions in parabolic coordinates, exterior Böttcher coordinates and derivative bounds. These do not directly give the desired Julia coding certificate. |
| [RiemannDynamics](https://github.com/will1491/RiemannDynamics/tree/b3fa37cc0f18a23ea66b654ea3f73eb472129010) | `b3fa37cc0f18a23ea66b654ea3f73eb472129010` | Lean/Mathlib 4.33 plus RMT4 and Carleson; local rational inverse branches, normal-family Julia sets, repelling-point density, and analytic dependence of Beltrami solutions. Its Julia definition would require a bridge to this project's frontier definition. |
| [Bottcher](https://github.com/girving/bottcher/tree/5f9446931564c402164bfaae594153bb426f6f07) | `5f9446931564c402164bfaae594153bb426f6f07` | Lean 4.35 with Ray, Series and Interval dependencies. The computational theorems in `Bottcher/Actual.lean` use `native_decide`. They were not adopted into this package, which rejects native-evaluation axioms. |

The required general tools already exist in the pinned Mathlib:

- [Contracting.lean](https://github.com/leanprover-community/mathlib4/blob/f897ebcf72cd16f89ab4577d0c826cd14afaafc7/Mathlib/Topology/MetricSpace/Contracting.lean): fixed-point construction, uniqueness, convergence, and perturbation estimates.
- [LocallyUniformLimit.lean](https://github.com/leanprover-community/mathlib4/blob/f897ebcf72cd16f89ab4577d0c826cd14afaafc7/Mathlib/Analysis/Complex/LocallyUniformLimit.lean): holomorphic limits on open domains.
- [Liouville.lean](https://github.com/leanprover-community/mathlib4/blob/f897ebcf72cd16f89ab4577d0c826cd14afaafc7/Mathlib/Analysis/Complex/Liouville.lean): the Cauchy derivative estimate used to exclude interior.

The decision is to retain Lean 4.24.0 and the existing Mathlib pin. The
external libraries remain relevant to broader future complex dynamics,
but importing them would not replace the concrete enclosure and coverage
proofs needed here.

## Verification and remaining application work

The [formal inventory](../../formal/README.md) records the exact new modules,
declaration counts, and full-package build and transitive axiom-audit results.
All accepted modules are imported by the umbrella. The toolchain, dependency
manifest, and axiom allowlist remain unchanged.

This increment adds **116 explicit theorem/lemma declarations in 13 modules**,
including helper lemmas. After incorporating the already merged effect-rhythm
proofs from main, the package contains **2,263 explicit declarations** across
200 result modules and fourteen analysis-support modules. These counts are
not counts of independent mathematical research results.

Full verification completed on 2026-12-02 after synchronizing the parent
proof branch with main's effect-rhythm increment:

```text
lake build --wfail
Build completed successfully (2966 jobs).

lake env lean Audit.lean
Transitive axioms: [propext, Classical.choice, Quot.sound]
Axiom audit passed for 4872 project declarations
```

The inventory matches all 200 result modules, every result module is imported
exactly once, and `git diff --check` passed. Independent semantic review
checked the actual-set coverage, branch separation, topology, derivative
domain, series indexing, AC transport, and stated application boundaries.

The construction uses standard contraction, holomorphic-limit, and Cauchy
arguments. No claim of a new general theorem in complex dynamics is made.
The contribution is the complete machine-checked specialization with explicit
rational certificates, actual Julia coverage, a constructed motion, and
observable-specific estimates.

For FractalSync, the remaining work is to extend such certificates toward
useful performance regions, select and track visually useful addresses,
and bound the arithmetic and renderer errors of an implementation. The
formal results do not choose the spiral of interest, a runtime failure
policy, or a numerical method for deep-zoom rendering.
