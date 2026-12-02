# Marked Julia scale/turn contours and their spectrum

This note records the Lean specification for [issue #271](https://github.com/rhythmatician/FractalSync/issues/271)
and its controller corollary. The five modules contribute 136 explicit theorem
declarations to the pinned development-time proof package. They connect the
selected Julia fixed point to actual scale/turn observables, construct finite
contour paths, and account for a general positive-definite mechanical metric.

## Branch, domain and observables

For the quadratic map and selected multiplier, write

\[
f_c(z)=z^2+c,\qquad
m(c)=1-\sqrt{1-4c},\qquad p(c)=m(c)/2.
\]

The square root is the principal one. Lean expresses it as complex power
`(1 - 4*c)^(1/2 : ℂ)`, consistently with the existing orbit-trap formalization.
The branch domain is exactly

\[
\mathcal D=\{c:\operatorname{Im}c\ne0\ \text{or}\ \operatorname{Re}c<1/4\}
=\mathbb C\setminus[1/4,\infty).
\]

The inverse polynomial

\[
P(m)=\frac{m(2-m)}4
\]

is the existing `MainCardioidRuler.parameter`, reused through
`parameterFromMultiplier`. Lean proves `P(m(c)) = c` for every complex `c`
and `m(P(m)) = m` when `Re m < 1`. The exact branch correspondence is

\[
P(m)=c\ \land\ \operatorname{Re}m<1
\quad\Longleftrightarrow\quad
c\in\mathcal D\ \land\ m(c)=m.
\]

Thus the selected branch is in bijective correspondence with the open multiplier
half-plane `Re m < 1`. The repelling subdomain adds `|m| > 1`; both domains are
open. Several exclusions have different meanings:

| Condition | Exact role |
| --- | --- |
| `c` on the real ray `[1/4, ∞)` | Outside the selected differentiable square-root chart |
| `m = 1`, equivalently `c = 1/4` | The two fixed-point branches collide and the parameter derivative denominator vanishes |
| `m = 0`, equivalently `c = 0` | The inverse-return logarithm and normalized turn require exclusion; this point is inside the square-root branch domain |
| `|m| = 1` | The neutral boundary, excluded by the repelling interpretation |

The competing multiplier is `2 - m(c)`. It supplies the other fixed point and
has real part above one on `D`, so the two branches are distinct there.

One inverse return has multiplier `1/m`. Its exact scale and circle-valued turn
observables are

\[
S(c)=-\log|m(c)|,\qquad U(c)=\frac{\overline{m(c)}}{|m(c)|}.
\]

`U` has norm one wherever `m` is nonzero and is continuous on the regular
branch. For a base parameter `b`, the local signed turn is

\[
T_b(c)=\operatorname{Im}\bigl[-\log(m(b)^{-1}m(c))\bigr].
\]

Lean proves `T_b(b)=0` and `exp(i T_b(c)) = U(c)/U(b)` under the stated nonzero
hypotheses. Differentiation uses this centered chart near a ratio of one.
Consequently a negative real multiplier does not introduce an artificial local
angle seam. A fixed principal angle need not remain a real-valued unwrapped
turn along a long path; the finite result below uses `U` instead.

## Actual differential and the eigenvector question

The formalization constructs the derivative of the marked multiplier,
`m'(c) = 2/(1-m(c))`, using the existing fixed-point derivative theorem.
It then differentiates the actual observables above:

\[
DS_c[h]+i\,D(T_c)_c[h]=g(c)h,
\qquad g(c)=-\frac{2}{m(c)(1-m(c))}.
\]

On the repelling branch, `g` is nonzero. The assertions are about exact complex
arithmetic; they do not assert numerical overflow bounds or a floating-point
acceptance margin.

For `g=a+ib`, let

\[
A=\begin{pmatrix}a&-b\\b&a\end{pmatrix},\quad
s=(a,-b),\quad t=(b,a),\quad k=|g|^2.
\]

The checked identities are

\[
As=(k,0),\qquad At=(0,k),\qquad
s\mathbin{\cdot}t=0,\qquad |s|^2=|t|^2=k,\qquad\det A=k.
\]

The separate sensitivity tensors `H_S = ssᵀ` and `H_T = ttᵀ` satisfy

\[
H_Ss=ks,\quad H_St=0,\qquad
H_Tt=kt,\quad H_Ts=0.
\]

For `g ≠ 0`, the two axes are nonzero eigenvectors of those tensors. Their sum
is the response Gram matrix:

\[
A^{\mathsf T}A=H_S+H_T=|g|^2I.
\]

Every nonzero direction is an eigenvector of this combined Gram matrix. It does
not single out the scale/turn pair. Moreover, multiplication by a nonreal `g`
has no nonzero real eigenvector: the real eigenvector equation
`g*h = μ*h`, with nonzero `h` and real `μ`, forces `g = μ`. This distinction
identifies exactly which operator supports the spectral description.

The seam-free positive unit headings are

\[
\widehat s=\overline g/|g|,\qquad
\widehat t=i\overline g/|g|.
\]

Their responses are `|g|` and `i|g|`, respectively. The tangent/observable
convention in issue #271 is therefore:

| Contour | Constant observable | Positive pure-effect tangent |
| --- | --- | --- |
| Cyan | Scale `S` | Turn heading `t̂` |
| Magenta | Circle-valued turn `U` | Scale heading `ŝ` |

The Lean APIs use semantic names rather than color names. Colors identify
level-set families; the tangent of a constant-scale contour changes turn.

All complex directions have Euclidean gain `|g|`. The equal-gain theorem gives
condition number one for the Euclidean Cartesian input norm and unweighted
natural-log/radian output. It does not bound the absolute gain or the inverse
speed `|r|/|g|`. Changing output weights or the mechanical input norm changes
the relevant conditioning problem.

## Finite paths with prescribed rates

For a complex signed rate `r = s + i t`, define

\[
m_r(\tau)=m_0\exp(-r\tau),\qquad
c_r(\tau)=P(m_r(\tau)).
\]

Lean checks their actual real-time derivatives and the exact laws

\[
|m_r(\tau)|=|m_0|e^{-s\tau},\qquad
S(c_r(\tau))=-\log|m_0|+s\tau,
\]

\[
U(c_r(\tau))=
\frac{\overline{m_0}}{|m_0|}\,e^{it\tau}.
\]

The scale formula assumes `m₀ ≠ 0`. Identification with the selected branch
requires `Re m_r(τ) < 1` at each time under consideration. Repelling
interpretation further requires `|m_r(τ)| > 1` throughout the selected segment.
The theorem `eventually_repelling_parameterPath` establishes a neighborhood of
time zero satisfying both the multiplier half-plane and repelling conditions
for every repelling starting point and every finite prescribed rate. It supplies local existence, not an
unrestricted duration guarantee.

At every regular point of the path, the actual centered negative-log composite
has derivative `r`, and the parameter velocity is

\[
\dot c_r(\tau)=r/g(c_r(\tau)).
\]

The response equation requires the nonzero and simple-multiplier conditions.
One algebraic derivative identity is valid even at degenerate values because
Lean totalizes division; it is not used to claim a realizable nonzero effect at
those values.

When `s = 0`, all branch-valid points on the path have the same scale. When
`t = 0`, all branch-valid points have the same `U`. These are finite equalities
on the entire supplied time set. Separately, `scale_level_iff_norm` identifies
scale levels with fixed multiplier modulus, and `turn_level_iff_radial`
identifies turn levels with the positive radial ratio
`|m(d)|/|m(c)|`. Thus the two contour families are polynomial images of
multiplier-circle arcs and radial segments, restricted to the marked domain.

## Mechanical metric

Let `G` be a symmetric positive-definite matrix in the same Cartesian parameter
coordinates. The mechanical pairing is `vᵀGw`. The covectors remain the rows
`s` and `t`, and Lean proves the exact kernel lines

\[
\ker DS=\operatorname{span}(t),\qquad
\ker DT=\operatorname{span}(s).
\]

Raising a response covector `q` gives its metric gradient `G⁻¹q`, characterized
by `⟨G⁻¹q,v⟩_G=qᵀv`. Its normalized steepest heading is

\[
\frac{G^{-1}q}{\sqrt{q^{\mathsf T}G^{-1}q}}.
\]

For nonzero `q`, this vector has intrinsic norm one and attains the maximum
signed response on the intrinsic unit ball. Such unconstrained steepest
increase can mix the two effects; pure-effect headings remain the contour
kernel directions.

For any symmetric `G` and nonzero `g`, the effect pair is `G`-orthogonal if and
only if both axes are eigenvectors of `G`. The equivalence does not need
positive definiteness, although the mechanical interpretation does. In
particular, every positive conformal metric `G = κ I` preserves the angle.
For an anisotropic metric, the pair must be aligned with its principal axes.

For prescribed rates `r`, the unique velocity is still `A⁻¹r`. Its exact
intrinsic squared speed is

\[
v^{\mathsf T}Gv=r^{\mathsf T}Hr,
\qquad H=A^{-\mathsf T}GA^{-1}.
\]

Lean checks the actual matrix congruence, positive definiteness of `H`, and
equivalence of the velocity and rate budgets. For a positive speed budget, the
boundary of this positive quadratic region is an ellipse. In the conformal
case the checked specialization is

\[
H=\frac{\kappa}{|g|^2}I,\qquad
s^2+t^2\le\frac{V^2|g|^2}{\kappa}.
\]

This is a filled circular budget, with a circle as its boundary when `V > 0`.
At `V = 0`, the admissible rates reduce to the origin. The conic terminology
describes the proved positive quadratic form; no separate conic datatype is
introduced. Finite-coordinate proofs use explicit dot products rather than
assuming that the default norm on `Fin 2 → ℝ` is Euclidean.

## The global branch obstruction

The branch cut is also supported by a checked topological obstruction. For
nonzero `s`, consider

\[
c(\tau)=\frac{1-s^2e^{2\pi i\tau}}4,
\qquad m(\tau)=1-se^{\pi i\tau}.
\]

The parameter loop closes between times zero and one and avoids `1/4`. The
continuous multiplier continuation satisfies `P(m(τ))=c(τ)` throughout, but its
endpoints are `1-s` and `1+s`, which are distinct. Using connectedness of
continuous square-root choices along this loop, Lean proves that there is no
continuous single-valued multiplier selection on all of
`ℂ \ {1/4}`. The analogous impossibility for selecting a fixed point is a
corollary. These statements concern the full punctured plane; they do not
assert a branch swap for a path contained in the selected slit domain.

## Checked modules and verification

| Module | Theorems | Principal exported results |
| --- | ---: | --- |
| [JuliaEffectSpectrum](../../formal/FractalSync/JuliaEffectSpectrum.lean) | 31 | `centered_inverseLog_derivative`, the four sensitivity eigen-equations, `response_gram`, unit headings, `no_real_eigenvector` |
| [JuliaMarkedBranch](../../formal/FractalSync/JuliaMarkedBranch.lean) | 37 | `branch_correspondence`, `response_differentials`, `localTurn_exp`, `isOpen_repellingDomain`, competing branch |
| [JuliaEffectContours](../../formal/FractalSync/JuliaEffectContours.lean) | 20 | Exact finite observable laws, `hasDerivAt_centeredLog_parameterPath`, whole-path level preservation, circle/radial characterization |
| [JuliaEffectMetric](../../formal/FractalSync/JuliaEffectMetric.lean) | 35 | `metric_axes_orthogonal_iff_principal`, metric-gradient kernels, `steepestHeading_max`, `rateMetric_posDef`, cost and budget equivalences |
| [JuliaBranchMonodromy](../../formal/FractalSync/JuliaBranchMonodromy.lean) | 13 | Explicit loop and continuation, `no_continuous_global_multiplier`, `no_continuous_global_fixedPoint` |
| **Total** | **136** | Counts include private helper theorems |

The environment uses Lean `4.24.0` and the committed Mathlib revision
`f897ebcf72cd16f89ab4577d0c826cd14afaafc7`. On 2026-12-02, the complete package
passed `lake build --wfail` (2,936 jobs), followed by an axiom audit of all
4,475 project declarations. The audit reported exactly `propext`,
`Classical.choice`, and `Quot.sound`. Reproduce from `formal/`:

```sh
lake build --wfail
lake env lean Audit.lean
```

All five modules are imported by `FractalSync.lean`, so the existing transitive
audit includes their definitions, theorems and generated helpers. Its allowlist
is unchanged: `propext`, `Classical.choice`, and `Quot.sound`.

## Interpretation and remaining implementation work

The result formalizes exact inverse-return observables for one marked fixed
point. The [eye-center study](258-julia-spiral-eye-centers.md) and
[apparent-rotation study](259-julia-apparent-rotation.md) concern different
rendered measurements. No theorem here equates a finite-depth spiral arm,
aperture centroid, image fit or screen-space contour angle with the analytic
observable. Numerical branch masks, interpolation and floating-point error
also require separate evidence.

Rust remains runtime authority. This increment changes no runtime, browser,
training, provider, dependency pin or proof-audit policy. The mathematics uses
complex differentiation, elementary spectral and positive-form algebra, and
the classical branch-exchange obstruction. The added value is explicit,
kernel-checked coverage in FractalSync; no publication-level novelty claim is
made.
