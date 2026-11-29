# Tracking Julia points of interest through a deep zoom

The Lateralus choreography in [PR #287](https://github.com/rhythmatician/FractalSync/pull/287)
raises three separate questions: which mathematical point corresponds to an eye,
how that point moves when the Julia parameter changes, and whether keeping it
centered also preserves its surrounding appearance. This development answers
the positional question for simple periodic points and noncritical preimages,
including an explicit finite certificate near the rehearsal's period-two
anchor. It also proves obstructions to a universal tracking rate and to freezing
local dynamics by moving the camera.

For a camera with parameter-to-landmark gain bounded by $K$, staleness $h$,
parameter speed bounded by $V$, and initial world-coordinate error $e$, the
certified screen-error envelope is

$$
E_{\rm px}\leq \frac{NZ}{B}(e+KVh).
$$

Here $N$ is the minimum viewport dimension in pixels, $Z$ is zoom, and $B$ is
the complex-plane span at zoom one. Exact synchronous recentering has zero
positional error regardless of parameter speed. The finite-rate restriction
comes from staleness, approximation, and the domain on which the landmark
remains identified. It is not an intrinsic speed limit imposed by zoom alone.

## 1. Which point is being followed?

Write $f_c(z)=z^2+c$. The parameter $c$ selects the map; the point $z$ is a
location in its dynamical plane. A reproducible anchor needs an identity such
as a marked solution of $f_c^n(p)=p$, or a specified preimage of another
identified anchor. An aperture centroid, an apparent winding center, and a
periodic point are different observables. The existing
[eye-center investigation](258-julia-spiral-eye-centers.md) already demonstrates
that distinction at a different parameter.

The [full rehearsal](../../runtime-core/examples/rehearse_lateralus_full.rs)
uses $c_0=-0.745+0.113i$ and the following authored positions:

| Role in the example | Complex position |
| --- | --- |
| Parent spiral center | $-0.73254+0.24301i$ |
| Smaller eye on an outer arm | $-0.73730+0.23969i$ |
| Nested eye | $-0.73695348+0.23992303i$ |

It also computes the local period-two root
$p(c)=-(1+\sqrt{-3-4c})/2$, adds an offset toward the selected smaller eye,
and later transitions toward the nested-eye coordinates. Thus the choreography
already contains a useful mathematical anchor and an artistic framing rule.
The proofs below certify the root's motion. They do not establish that a fixed
offset from that root transports the same visible eye as $c$ changes.

The numerical diagnostic places the root at approximately
$-0.7324979197513622383+0.2430129269991842948i$. The authored parent is about
$4.2182\times10^{-5}$ away; the smaller and nested eyes are about $0.005840$
and $0.005422$ away. Their nonzero period-two residuals do not identify them
as period-two roots. They could have other dynamical descriptions, but those
have not been established. A nearest-looking candidate is not yet a certified
identity for a rendered feature.

## 2. Continuation and sensitivity at arbitrary period

[JuliaPeriodicContinuation.lean](../../formal/FractalSync/JuliaPeriodicContinuation.lean)
defines the actual orbit and its two sensitivities recursively:

$$
\begin{aligned}
z_0&=z,&z_{k+1}&=z_k^2+c,\\
A_0&=1,&A_{k+1}&=2z_kA_k,\\
B_0&=0,&B_{k+1}&=2z_kB_k+1.
\end{aligned}
$$

Lean proves that $A_n=\partial_z f_c^n(z)$ and
$B_n=\partial_c f_c^n(z)$, including their joint differential.
In particular, $A_n=\prod_{k=0}^{n-1}2z_k$ is the return multiplier.
At a periodic root with $A_n\ne1$, the analytic implicit-function theorem
gives a locally unique analytic branch. Its derivative is

$$
p'(c)=\frac{B_n(c,p(c))}{1-A_n(c,p(c))},\qquad
\left|\frac{d}{dt}p(c(t))\right|
=\frac{|B_n|}{|1-A_n|}|\dot c(t)|.
$$

These are derivatives of the actual iterate, not assumptions attached to a
named sensitivity. Any strict upper bound on the displayed susceptibility is
a Lipschitz bound on some neighborhood. That theorem supplies an existential
neighborhood; it does not compute an arbitrary-period chart radius. The
equation means period dividing $n$, so the general theorem also does not
assert least period $n$.

The relevant denominator is $|1-A_n|$, not $|1-|A_n||$. A multiplier of
$-1$ has unit modulus while remaining two units from $1$; neutrality alone
does not make that fixed-point equation singular. Small $|1-A_n|$ can cause
poor conditioning, while the numerator also matters.

For a marked preimage $q(c)$ satisfying $f_c^n(q(c))=p(c)$, the same module
proves local analytic existence and uniqueness when $A_n(c,q)\ne0$, and

$$
q'(c)=\frac{p'(c)-B_n(c,q(c))}{A_n(c,q(c))}.
$$

It also proves that $A_n=0$ exactly when one of the first $n$ orbit positions
is the critical point $0$. This gives a second useful anchor family and a
precise boundary for the simple-root theorem: it ceases to apply at critical
preimages. Specially structured branches can still persist when this
hypothesis fails. A periodic label or inverse address must be retained during
continuation; repeatedly choosing a root from an unordered list does not
supply that identity.

## 3. A finite certificate at the Lateralus seed

Local existence alone does not provide an operational error budget.
[JuliaRootCertificate.lean](../../formal/FractalSync/JuliaRootCertificate.lean)
therefore supplies a finite Banach contraction certificate. For
$P(z)=z^2+az+b$ and approximate center $p_0$, write
$d=2p_0+a$, $e=P(p_0)$, and $z=p_0+w$. The correction map is

$$
T(w)=-\frac{e+w^2}{d}.
$$

If $r\ge0$, $2r<|d|$, and $|e|+r^2\le |d|r$, Lean proves there is exactly
one root in $|z-p_0|\le r$. The residual is part of the certificate, so the
center need not already be an exact root. A shared isolating ball also gives
finite root-displacement and predictor-remainder bounds.

[JuliaRehearsalCertificate.lean](../../formal/FractalSync/JuliaRehearsalCertificate.lean)
instantiates this with exact rational decimals

$$
\begin{aligned}
c_0&=-0.745+0.113i,\\
p_0&=-0.7324979197513622+0.2430129269991843i,\\
|c-c_0|&\le 0.0005,\qquad |p(c)-p_0|\le0.001.
\end{aligned}
$$

Every parameter in that closed disk has exactly one root of
$p^2+p+c+1=0$ in the stated point disk. The rational center has residual at
most $4\times10^{-17}$ at $c_0$ and lies within $10^{-16}$ of its exact root.
For any two certified roots, the finite bound is

$$
|p(c_2)-p(c_1)|\le\frac32|c_2-c_1|.
$$

The disk excludes $c=-3/4$, so these roots have genuine period two. Their
return multiplier is $\lambda(c)=4(c+1)$, and the whole disk satisfies
$|\lambda(c)|\ge509/500>1$. Periodicity, repulsion, existence, uniqueness,
and the stated error bounds are proved in Lean. A definition of the full
Julia set and a theorem placing these points in it are outside this
development.

The diagnostic value $|p'(c_0)|\approx1.486683145$ is useful for comparison;
the certified uniform bound is $K=1.5$. The whole-disk result comes from
exact inequalities in Lean, independently of the diagnostic's finite samples.
The selected root is an exact-real mathematical branch, not executable GPU
root-finding code.

## 4. What rate is tolerable at a given zoom?

The [shader](../../shared/shaders/julia.frag) divides pixel coordinates by
$N=\min(\text{width},\text{height})$ and multiplies them by
$B/\max(Z,10^{-6})$.
[JuliaRenderer](../../frontend/src/lib/juliaRenderer.ts) supplies $B=2.7$.
Above the zoom clamp, a world-coordinate displacement has pixel norm
$\alpha|\Delta z|$, where $\alpha=NZ/B$. Camera rotations preserve this norm;
[JuliaTracking.lean](../../formal/FractalSync/JuliaTracking.lean) proves the
corresponding isometry statement.

Suppose the displayed parameter is $c(t+h)$ but the camera is still centered
at an approximation to $p(c(t))$ with error at most $e$. If the actual
parameter path has speed at most $V$ and its landmark derivative has norm at
most $K$ throughout the interval, the chain rule and mean-value bound give

$$
|p(c(t+h))-p(c(t))|\le KVh,\qquad
E_{\rm px}\le\alpha(e+KVh).
$$

For positive $\alpha,K,h$, satisfying this envelope at tolerance $\tau$ is
equivalent to

$$
V\le\frac{\tau/\alpha-e}{Kh}.
$$

If $e>\tau/\alpha$, the localization error has already exhausted the budget.
The equivalence concerns the sufficient envelope; particular trajectories
can have smaller errors through cancellation or lower actual sensitivity.
Changing zoom can be handled by evaluating the bound at each displayed
scale, or using the largest scale during the interval.

For $N=1080$, $K=1.5$, $h=1/60$ second, $e=0$, and $\tau=1$ pixel,
$\alpha=400Z$ and the sufficient rate is $V\le1/(10Z)$:

| Zoom | Pixels per complex unit | Parameter speed, units/s | Parameter displacement over $1/60$ s | Point error budget |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 40,000 | $10^{-3}$ | $1.6667\times10^{-5}$ | $2.5\times10^{-5}$ |
| 1,000 | 400,000 | $10^{-4}$ | $1.6667\times10^{-6}$ | $2.5\times10^{-6}$ |
| 13,500 | 5,400,000 | $7.4074\times10^{-6}$ | $1.2346\times10^{-7}$ | $1.8519\times10^{-7}$ |
| 1,000,000 | 400,000,000 | $10^{-7}$ | $1.6667\times10^{-9}$ | $2.5\times10^{-9}$ |

These rows require the certified branch and parameter region. The rehearsal's
deepest authored zoom is 13,500; the million-fold row illustrates scaling.
The table assumes an old camera while $c$ advances. A 60 Hz renderer does not
automatically have $1/60$ second of camera staleness: if each frame uses
matching $c$ and exact $p(c)$, its anchor is exactly centered. Temporal
appearance, exposure, and sampling introduce other questions.

## 5. Prediction changes the error order

If the new parameter displacement $\delta c$ is known, use
$\widehat p_{\rm next}=\widehat p+\widehat D\,\delta c$.
The general Lean predictor theorem assumes an actual derivative field whose
variation along the segment is bounded by $L$ times distance. With point
error $e_p$ and derivative operator-norm error $e_D$, it proves

$$
E_{\rm px}\le\alpha\left(e_p+e_D|\delta c|+
\frac L2|\delta c|^2\right).
$$

The quadratic claim therefore includes explicit hypotheses and uncertainty
terms. It does not predict an unknown future parameter or discard rounding
error.

For the certified period-two roots, a polynomial identity gives a concrete
bound without assuming a numerical Hessian estimate:

$$
\left|p(c_2)-\left(p(c_1)-\frac{c_2-c_1}{2p(c_1)+1}\right)\right|
\le\frac{27}{8}|c_2-c_1|^2.
$$

At 1080 pixels this is $E_{\rm px}\le1350Z|\delta c|^2$. For a one-pixel
budget at zoom 13,500, the sufficient ideal predictor step is approximately
$2.3424\times10^{-4}$, provided both roots belong to the certified region.
This is much larger than the held-center step in the table. The comparison
uses an exact initial root and derivative; implementation uncertainties
consume part of the same pixel budget. In general the ideal predictor step
scales as $Z^{-1/2}$, whereas the held-center step scales as $Z^{-1}$.

## 6. Why there is no universal rate or global root label

[JuliaTrackingObstructions.lean](../../formal/FractalSync/JuliaTrackingObstructions.lean)
completes the fixed-point equation to obtain

$$
(p-\tfrac12)^2=\tfrac14-c,\qquad
|p-\tfrac12|=\sqrt{|c-\tfrac14|}.
$$

At the parabolic collision $c=1/4$, displacement follows a square-root law.
The explicit repelling branch $c(t)=1/4-t^2$, $p(t)=1/2+t$ disproves every
proposed finite uniform Lipschitz gain in arbitrarily small neighborhoods.
No holomorphic fixed-point branch passes through the collision. A
differentiable time path through it must have $\dot c=0$ there, but suitable
slowing can still make the point path differentiable. For a camera held at
the collision point, a positional budget instead requires
$|\delta c|\le(\tau/\alpha)^2$.

Global identity has a separate obstruction. The module constructs

$$
p(t)=\tfrac12+2e^{i\pi t},\qquad
c(t)=\tfrac14-4e^{2i\pi t}.
$$

The parameter returns to its starting value at $t=1$, but the continuously
marked fixed point switches to the other root. The entire path has multiplier
norm at least three, so this example does not cross a nonrepelling point.
Lean proves no function of the current parameter alone represents that
marked path. This is a concrete monodromy obstruction, not a claim that every
parameter loop swaps every landmark. A tracker needs branch or path state.

## 7. Recentring cannot freeze the local dynamics

[JuliaLocalShape.lean](../../formal/FractalSync/JuliaLocalShape.lean) uses a
nonzero complex scale $a$ to include zoom and rotation. For a fixed point,
the exact centered map in screen coordinates is

$$
a\bigl(f_c(p+u/a)-p\bigr)=2pu+u^2/a.
$$

Two such maps at a common scale differ by $2(q-p)u$. Increasing zoom does
not suppress that change in their linear coefficient. More generally,
similarity recentering preserves the derivative at the centered point.

For a period-two point, the centered second return is exactly

$$
\lambda(c)u+(4p^2+2f_c(p))\frac{u^2}{a}
+4p\frac{u^3}{a^2}+\frac{u^4}{a^3},\qquad \lambda(c)=4(c+1).
$$

If two such centered return maps agree in a neighborhood, even with
different nonzero scales, Lean proves their parameters are equal. Therefore
camera translation, rotation, and zoom cannot make different parameters'
complete local return dynamics identical. This is a statement about maps
and multipliers. It does not quantify changes in rendered arms, color,
perceived rotation, or recognizability of a hurricane.

## 8. Implementation implications and remaining work

A practical tracker can retain an anchor equation, period or inverse address,
last certified root, and validity region. For a proposed parameter move it
can predict the root, correct it with a root solver, check the residual and
isolation conditions, then publish the parameter and camera together. The
pixel budget can determine an acceptable correction error or a smaller
parameter step. On leaving a certified region it needs a new certificate or
an explicit transition to another anchor. This is a design consequence of
the proofs; this change does not add runtime tracking.

Four questions remain outside the certificates. The selected small and
nested eyes need independent image measurements and candidate dynamical
identities. Family-wide shape and perceptual continuity need observables
beyond a single position. Arbitrary-period continuation needs computable
finite regions and robust branch bookkeeping. Finally, CPU/GPU precision,
uniform upload, iteration truncation, and the renderer's feature extraction
need their own error measurements or proofs. The exact rational decimals
used by Lean do not certify their binary floating-point implementations.

## Proof map and reproduction

| Module | Main contribution |
| --- | --- |
| `JuliaPeriodicContinuation` | Actual iterate derivatives; local analytic periodic and preimage branches; time sensitivity; local Lipschitz existence |
| `JuliaRootCertificate` | Finite contraction existence/uniqueness; root secants; exact quadratic predictor remainder |
| `JuliaRehearsalCertificate` | Rational whole-disk Lateralus certificate; genuine period two; repulsion; uniform motion and prediction bounds |
| `JuliaTracking` | Rotation-invariant pixel error; derivative-to-finite-motion bound; staleness and uncertainty budgets |
| `JuliaTrackingObstructions` | Parabolic square-root law; failure of universal conditioning; repelling branch monodromy |
| `JuliaLocalShape` | Centered map expansions; multiplier invariance; obstruction to equal period-two local dynamics |

The package pins Lean **4.24.0** and mathlib commit
`f897ebcf72cd16f89ab4577d0c826cd14afaafc7` in
[`lean-toolchain`](../../formal/lean-toolchain) and
[`lake-manifest.json`](../../formal/lake-manifest.json). With Elan installed,
run from `formal/`:

```sh
lake exe cache get
lake build --wfail
lake env lean Audit.lean
```

Verification on 2026-11-29 passed `lake build --wfail` (2,933 build jobs)
and the unchanged transitive axiom audit over 4,415 project declarations.
The only transitive axioms were `propext`, `Classical.choice`, and `Quot.sound`.
The six new modules contain 97 explicit proved theorem/lemma declarations,
including private helpers; none uses a placeholder or native-evaluation axiom.
Dependency pins and runtime behavior are unchanged.

The [independent diagnostic](../../formal/checks/check_julia_poi_tracking.py)
uses `mpmath==1.3.0` with 80 decimal digits. From the repository root, in an
environment containing that dependency:

```sh
python formal/checks/check_julia_poi_tracking.py --output /tmp/julia_poi_tracking_results.json
```

The [recorded JSON](../../formal/checks/julia_poi_tracking_results.json)
contains directional finite differences, 257 parameter samples, 32,896
sampled secants, authored-coordinate comparisons, and the camera table.
Tenfold reductions in parameter step produce approximately tenfold held
position error reductions and hundredfold predictor error reductions. These
are numerical diagnostics, not proofs for the unsampled disk. The Lean
certificate establishes that separate universal claim.

The mathematical tools are conventional. Local continuation uses mathlib's
[analytic inverse-function theorem](https://github.com/leanprover-community/mathlib4/blob/f897ebcf72cd16f89ab4577d0c826cd14afaafc7/Mathlib/Analysis/Calculus/InverseFunctionTheorem/ContDiff.lean),
and finite isolation uses its
[contraction theorem](https://github.com/leanprover-community/mathlib4/blob/f897ebcf72cd16f89ab4577d0c826cd14afaafc7/Mathlib/Topology/MetricSpace/Contracting.lean).
For broader holomorphic-motion derivative estimates near boundary parameters,
see Chen and Kawahira,
[“Simple Proofs for the Derivative Estimates of the Holomorphic Motion near Two Boundary Points of the Mandelbrot Set”](https://www1.econ.hit-u.ac.jp/kawahira/works/ChenKawahira_DerivativeEstimates.pdf).
Those broader results are context, not additional claims formalized here.
