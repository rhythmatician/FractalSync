# A smooth quartic response field through the real Shore endpoint

Research for [#342](https://github.com/rhythmatician/FractalSync/issues/342), building
on merged [PR #346](https://github.com/rhythmatician/FractalSync/pull/346). This selects a
first experimental operational field for comparison near \(c=-2\). It does not
adopt a new live Physics profile or extend the atlas's whole-Julia sensitivity
certificate through the Shore. The arguments below are conventional proofs;
the implementation and interval arithmetic are tested, not verified in Lean.
Measured field and trajectory experiments belong in the
[round-3 report](342-sensitivity-atlas-round3.md).

## The analytic quantity that survives the singularity

The exterior atlas uses the marked preimage response

\[
d=\sqrt{1-4c},\qquad p=\frac{1+d}{2},\qquad
q=A^2=-p-c,\qquad B=A'=\frac{q'}{2\sqrt q}.
\]

The point \(A\) follows the orbit \(A\mapsto-p\mapsto p\). At \(c=-2\),
\(A=0\) is critical, so \(B\) is singular. Instead of evaluating \(B\) there,
use the squared reciprocal response

\[
Z(c)=\frac{1}{B(c)^2}=\frac{4q(c)}{q'(c)^2}.
\]

On the original branch the squared reciprocal ruler is
\(\rho_B^2=|B|^{-2}=|Z|\). The expression for \(Z\) itself extends
holomorphically through \(-2\).

This continuation has a convenient domain: \(\Re c<0\). There,
\(\Re(1-4c)>1\), and the principal square root has \(\Re d>1\). Thus
\(p+1\ne0\) and \(q'=d^{-1}-1\ne0\). No inverse-Julia contraction assumption
is needed to define this particular analytic expression. A separate certificate
is still required to compare it with the maximum response over the Julia set.

The runtime evaluates the equivalent identity

\[
q=-\frac{(c+2)p}{p+1},
\]

which follows from \(c=p-p^2\). It avoids subtracting the nearly equal values
\(-p\) and \(c\) near \(-2\), and retains the zero exactly at that parameter.

For \(t=q'\), \(u=q''\), \(v=q'''\), and \(w=q''''\),

\[
t=d^{-1}-1,\qquad u=2d^{-3},\qquad v=12d^{-5},\qquad w=120d^{-7},
\]

\[
Z'=4t^{-1}-8qu t^{-3},
\]

\[
Z''=-12ut^{-2}-8qvt^{-3}+24qu^2t^{-4},
\]

\[
Z'''=-20vt^{-2}+48u^2t^{-3}-8qwt^{-3}
       +72quvt^{-4}-96qu^3t^{-5}.
\]

In particular,

\[
Z(-2)=0,\qquad Z'(-2)=-6,\qquad Z''(-2)=-2,\qquad Z'''(-2)=-28/9.
\]

The point \(-2\) is the real endpoint of the Mandelbrot set, with a strictly
preperiodic critical orbit \(0\mapsto-2\mapsto2\mapsto2\). It is not a
parabolic parameter. The continuation above has a zero at this endpoint; it is
not a detector for all other Shore components or bifurcations.

## Why the quadratic floor is insufficient here

Applying the original quadratic reciprocal floor to this factor gives

\[
h_{2,\varepsilon}
=\log K_{2,\varepsilon}
=-\frac12\log\bigl(|Z|+\varepsilon^2\bigr),\qquad \varepsilon>0.
\]

This caps the gain, but it retains the modulus singularity. Put \(c=-2+x\)
on the real axis. The simple zero of \(Z\) gives

\[
|Z(-2+x)|=6|x|+O(x^2),\qquad
h_{2,\varepsilon}(-2+x)
=-\log\varepsilon-\frac{3|x|}{\varepsilon^2}+O(x^2).
\]

The left and right derivatives are respectively
\(+3/\varepsilon^2\) and \(-3/\varepsilon^2\). Therefore even this one
analytic response factor has no \(C^1\) quadratic-floor extension across the
endpoint. Finite positive gain does not imply a continuous connection or smooth
executed motion. This is a counterexample for the chosen factor, without any
assumption about how the maximum Julia sensitivity behaves at the Shore.

The obstruction is already present when approaching only from the exterior.
For a fixed direction \(v\) with \(\Re v<0\), the parameters \(-2+rv\),
\(r>0\), lie outside the Map and on the original preimage branch for small \(r\).
Their first-order expansion is

\[
h_{2,\varepsilon}(-2+rv)
=-\log\varepsilon-\frac{3r|v|}{\varepsilon^2}+O(r^2).
\]

A differentiable extension would therefore have to assign the directional
derivative \(-3|v|/\varepsilon^2\) throughout this left-pointing cone. This is
not linear: the values for \(v=-1+i\) and \(v=-1-i\) sum to
\(-6\sqrt2/\varepsilon^2\), whereas the value for their sum \(-2\) is
\(-6/\varepsilon^2\). No choice of interior continuation repairs this exterior
obstruction while retaining the original quadratic-floor field there.

## The selected candidate

Use a quartic reciprocal floor:

\[
Q(c)=|Z(c)|^2=\rho_B(c)^4,\qquad
\rho_{4,\varepsilon}=(Q+\varepsilon^4)^{1/4},
\]

\[
K_{4,\varepsilon}=(Q+\varepsilon^4)^{-1/4},\qquad
h_{4,\varepsilon}=-\frac14\log(Q+\varepsilon^4),\qquad
G_{4,\varepsilon}=(Q+\varepsilon^4)^{-1/2}I.
\]

Because \(Z\) is holomorphic on \(\Re c<0\), \(Q=|Z|^2\) is real-analytic
there. For every fixed \(\varepsilon>0\), the denominator is strictly positive.
The gain, metric, and their spatial derivatives are consequently real-analytic
through \(-2\). The same conclusion holds jointly in \((c,\varepsilon)\) on
\(\Re c<0\), \(\varepsilon>0\).

The candidate has a positive metric and the exact gain cap

\[
0<K_{4,\varepsilon}(c)\le1/\varepsilon,
\qquad K_{4,\varepsilon}(-2)=1/\varepsilon.
\]

It is a specified smooth operational continuation. Its existence does not assert
a common Julia motion through the Shore or smoothness of the supremum defining
the natural gain.

### Coherent spatial jets and conditioning

All derivatives come from the same scalar \(h=h_{4,\varepsilon}\). Writing
\(D=Q+\varepsilon^4\),

\[
\nabla h=-\frac{\nabla Q}{4D},\qquad
Hh=-\frac{HQ}{4D}+\frac{\nabla Q\nabla Q^{\mathsf T}}{4D^2}.
\]

The holomorphic invariant supplies the real derivatives:

\[
\nabla Q=2\bigl(\Re(\overline Z Z'),-\Im(\overline Z Z')\bigr),
\]

\[
HQ=2|Z'|^2 I+
2\begin{pmatrix}
\Re(\overline Z Z'')&-\Im(\overline Z Z'')\\
-\Im(\overline Z Z'')&-\Re(\overline Z Z'')
\end{pmatrix}.
\]

Since \(Q(-2+\zeta)=36|\zeta|^2+O(|\zeta|^3)\), the exact endpoint jets are

\[
h(-2)=-\log\varepsilon,\qquad
\nabla h(-2)=0,\qquad Hh(-2)=-\frac{18}{\varepsilon^4}I.
\]

Smoothness does not make a low floor numerically easy. The local transition width
is approximately \(\varepsilon^2/6\) in parameter distance, obtained by balancing
\(36|c+2|^2\) with \(\varepsilon^4\). The endpoint Hessian grows as
\(\varepsilon^{-4}\), so reducing the floor creates a narrower and more strongly
curved field even though all derivatives remain finite at each positive floor.

For the conformal metric \(G=e^{2h}I\), Gaussian curvature is
\(\mathcal K=-e^{-2h}\Delta h\). Direct differentiation gives

\[
\mathcal K(c)=
\frac{\varepsilon^4|Z'(c)|^2}
{\bigl(|Z(c)|^2+\varepsilon^4\bigr)^{3/2}}\ge0,
\qquad \mathcal K(-2)=\frac{36}{\varepsilon^2}.
\]

### Bounds over an entire rectangle

The offline routine `quartic_field_bounds` first encloses \(Z,Z',Z'',Z'''\)
over a closed rectangle strictly inside \(\Re c<0\), using the existing outward
rational interval operations. Let \(M_j\) be the resulting upper bound for
\(|Z^{(j)}|\), \(j=1,2,3\).

For \(f(z)=-\tfrac14\log(|z|^2+\varepsilon^4)\), Euclidean multilinear operator
norms satisfy

\[
\|Df\|\le\frac1{4\varepsilon^2},\qquad
\|D^2f\|\le\frac1{2\varepsilon^4},\qquad
\|D^3f\|\le\frac2{\varepsilon^6}.
\]

The first estimate follows by maximizing \(r/[2(r^2+\varepsilon^4)]\).
The radial and tangential eigenvalues give the second. The third derivative
tensor is a sum of three terms bounded by \(r/(r^2+\varepsilon^4)^2\) and one
term bounded by \(4r^3/(r^2+\varepsilon^4)^3\); the displayed bound follows from
\(r/(r^2+\varepsilon^4)\le1/(2\varepsilon^2)\).

The real chain rule for \(h=f\circ Z\) now gives

\[
\|\nabla h\|\le\frac{M_1}{4\varepsilon^2},
\]

\[
\|Hh\|\le\frac{M_1^2}{2\varepsilon^4}+\frac{M_2}{4\varepsilon^2},
\]

\[
\|D^3h\|\le
\frac{2M_1^3}{\varepsilon^6}
+\frac{3M_1M_2}{2\varepsilon^4}
+\frac{M_3}{4\varepsilon^2}.
\]

Convexity of the rectangle makes the last expression a Hessian Lipschitz bound.
The routine also encloses the positive metric coefficient and returns the
curvature upper bound \(M_1^2/\varepsilon^2\). These are bounds on the candidate
itself. They do not measure the difference between its derivatives and those of
maximum Julia sensitivity. An interval computation that cannot exclude a
denominator zero refuses; analytic existence alone does not force an interval
enclosure to succeed at arbitrary box size or fixed precision.

## How much the floor law changes

Where the original factor \(b=|B|\) is defined, the two effective gains are

\[
K_{2,\varepsilon}=\frac b{\sqrt{1+(\varepsilon b)^2}},\qquad
K_{4,\varepsilon}=\frac b{\bigl(1+(\varepsilon b)^4\bigr)^{1/4}}.
\]

For \(r=\varepsilon b\ge0\),

\[
1\le\frac{K_{4,\varepsilon}}{K_{2,\varepsilon}}
=\frac{\sqrt{1+r^2}}{(1+r^4)^{1/4}}
\le2^{1/4}.
\]

The upper bound is equivalent to \((1-r^2)^2\ge0\), with equality at \(r=1\).
Thus the quartic candidate has at most about 18.92% greater gain, or \(\sqrt2\)
times the metric coefficient, than the quadratic candidate at the same factor
and floor. Both have the same peak gain and far-field limit. For small \(r\),
quartic attenuation starts at order \(r^4\), whereas quadratic attenuation
starts at order \(r^2\). Their transition profiles and resulting Physics are
different, which requires an explicit comparison.

Existing value certificates remain useful on their original domains. If
\(b\le k\le Fb\), monotonicity of
\(T_4(x)=x/(1+\varepsilon^4x^4)^{1/4}\) gives

\[
T_4(b)\le T_4(k)\le F\,T_4(b).
\]

The last inequality follows directly from the formula, or from
\(d\log T_4/d\log x=1/(1+\varepsilon^4x^4)\le1\). This transfers a value
envelope on a certified exterior tile, without supplying a derivative-fidelity
certificate or a through-Shore natural-gain reference.

### Why this is the first candidate

An independent smoothing width is possible, for example

\[
h_{\varepsilon,\eta}
=-\frac12\log\left(\varepsilon^2+
\sqrt{|Z|^2+\eta^4}\right),\qquad \eta>0.
\]

It is smooth, but its endpoint gain is
\(1/\sqrt{\varepsilon^2+\eta^2}\). Therefore \(\eta\) changes both smoothing
width and the effective gain ceiling. Subtracting \(\eta^2\) inside the outer
logarithm preserves the ceiling but changes the far-field offset and can raise
gain above the unregularized factor when the parameters are chosen independently.

The quartic law is the smaller first experiment: one strictly positive parameter,
the requested peak \(1/\varepsilon\), an analytic extension, and a quantified
change from the quadratic law. Its smoothing width remains coupled to its floor.
An additional parameter is justified later only if measured conditioning and
expressive requirements need that extra freedom.

## Prescribed floor changes

At fixed \(c\),

\[
\frac{\partial h}{\partial\varepsilon}
=-\frac{\varepsilon^3}{Q+\varepsilon^4},\qquad
\frac{\partial h}{\partial\log\varepsilon}
=-\frac{\varepsilon^4}{Q+\varepsilon^4}\in[-1,0].
\]

For a prescribed positive \(\varepsilon(t)\),

\[
\frac{G_t}{G}=2h_t
=-\frac{2\varepsilon^3\dot\varepsilon}{Q+\varepsilon^4},\qquad
\left|\frac{G_t}{G}\right|
\le2\frac{|\dot\varepsilon|}{\varepsilon}.
\]

For the logarithmic command mapping in #342, this upper bound becomes
\(2\log(\varepsilon_{\max}/\varepsilon_{\min})|\dot u|\).
These are coefficient derivatives, not a modulation controller or an energy
ledger. Time-dependent Physics must still include the explicit metric-rate
force and metric/potential work terms from #342. A lower instantaneous gain
does not by itself prove that a driven trajectory crosses sooner.

## Relation to the earlier quartic Poincare ruler

The [quartic Poincare construction](184-shore-floor-gluing.md) uses a different
natural ruler. Its reciprocal density scales like Shore distance, so its fourth
power vanishes to fourth order and has zero first and second derivatives on the
Shore. That yields zero Gaussian curvature there after its floor is applied.

The response ruler here behaves as
\(\rho_B\sim\sqrt{6|c+2|}\). Its fourth power vanishes only to second order.
The positive curvature \(36/\varepsilon^2\) at \(-2\) is consequently expected.
The shared word "quartic" does not make the two fields or their curvature
conclusions interchangeable.

## Executable scope

The opt-in Rust implementation is
[`sensitivity_atlas/shore_field.rs`](../../runtime-core/src/sensitivity_atlas/shore_field.rs):

- `reciprocal_square_jet(c)` returns \(Z,Z',Z'',Z'''\).
- `quartic_preimage_jet(c, epsilon)` returns the coherent Cartesian log-gain jet.
- `quartic_log_gain_epsilon_derivative(c, epsilon)` returns the fixed-position
  partial derivative used above.

[`sensitivity_atlas/shore_bounds.rs`](../../runtime-core/src/sensitivity_atlas/shore_bounds.rs)
provides the whole-rectangle derivative enclosures and candidate bounds.
The runtime uses stable algebra, logarithmic evaluation, and finite-result
guards; the exact mathematical envelopes do not include its IEEE evaluation
error. Tests check exact endpoint identities, scalar finite differences on both
sides and at the endpoint, the exterior-factor relation, conjugation, the
independent curvature identity, floor derivatives, and domain refusals.

This field leaves the signed Shore authority and logarithmic exterior bowl
separate. Its local smoothness addresses one necessary condition for the C3
executed-motion contract. Full integration, control schedules, potentials,
provider transitions, visual fidelity, and behavior at other Shore parameters
remain distinct validation requirements.
