# Cauchy enclosures toward the real exterior Shore

This extends the [analytic-factor atlas](342-sensitivity-factor-atlas.md) with
`EnclosureMethod::CauchyBox` and `MotionDomainGuard::TrappingDisks`.
The new mode supplies whole-address value enclosures on small open parameter
patches closer to \(c=-2\). It preserves the original `Box` and `CenteredTaylor`
algorithms and their stronger Euclidean contraction premises.

These are conventional mathematical arguments with tested rational interval
arithmetic. They are not new Lean proofs or a formally verified implementation.

## Why the previous cutoff was artificial

For \(f_c(z)=z^2+c\), put

\[
C=|c|,\qquad R(C)=\frac{1+\sqrt{1+4C}}2.
\]

Every bounded orbit lies in \(|z|\le R(C)\). The original response cap used
the Euclidean inverse-derivative estimate

\[
q=\frac1{2\sqrt{C-R(C)}}<1.
\]

On the negative real axis this sufficient condition requires
\(C>5/4+\sqrt5/2\), approximately \(2.368\). Its failure does not imply that
holomorphic Julia motion ceases there. A strict trapping disk gives another
contraction argument all the way along the real exterior \(c<-2\), while still
refusing the endpoint \(-2\).

## Trapping disks and a common holomorphic family

For a compact parameter rectangle let \(C_{\max}\) bound \(|c|\), and suppose

\[
R(C_{\max})<x_{\min},\qquad x_{\min}=-\max\Re c.
\]

Choose any \(R_w\) strictly between these two quantities. For every parameter
in the rectangle, the inverse branches

\[
g_{c,\pm}(z)=\pm\sqrt{z-c}
\]

use the same principal square root on \(D_{R_w}\), because
\(\Re(z-c)>x_{\min}-R_w>0\). Their images satisfy

\[
|g_{c,\pm}(z)|\le r:=\sqrt{C_{\max}+R_w}<R_w.
\]

Schwarz-Pick for \(D_{R_w}\to D_r\), followed by inclusion into \(D_{R_w}\),
bounds the hyperbolic derivative by \(r/R_w<1\). For completeness, the ratio
of the disk densities under inclusion is

\[
\frac{\rho_{R_w}(u)}{\rho_r(u)}
=\frac{R_w(r^2-|u|^2)}{r(R_w^2-|u|^2)}
\le\frac r{R_w}.
\]

The full open disk has infinite hyperbolic diameter. The first images lie in
the compact subdisk \(\overline D_r\), which has finite diameter; subsequent
iterations contract that diameter geometrically. Thus finite inverse words
converge uniformly to address limits. Strict inequalities also hold on a
parameter neighborhood, so the finite compositions are holomorphic there and
their limits are locally uniformly holomorphic.

Every bounded orbit has an inverse address. Conversely, each address limit has
a bounded forward orbit. The two inverse images are disjoint, and their
cylinder diameters shrink to zero, so the bounded-orbit set is a Cantor set.
It has empty interior, hence it equals the Julia set. This replaces the old
Euclidean-expansion argument for identifying all coded points with Julia points.

For the whole-tile maximum-modulus premise, a single disk need not work across
the entire tile. Write \(x=-\Re c\). For \(x>2\),

\[
x>R(|c|)\quad\Longleftrightarrow\quad x^3(x-2)>(\Im c)^2.
\]

`TrappingDisks` checks the strict endpoint inequalities
\(x_{\min}>2\) and \(x_{\min}^3(x_{\min}-2)>y_{\max}^2\).
At each parameter these leave room for a local common trapping disk. Local
holomorphic families agree on overlaps: they are limits of the same finite
principal-root compositions with a fixed sign word and seed zero. This gives
the consistent labelled family needed by maximum modulus over the tile.
The arithmetic prefix certifier still establishes its own common trapping
neighborhood for each parameter box it encloses.

## An explicit parameter collar gives finite response bounds

Let \(Q\) be the requested rectangle. First adjoin the vertical segments from
its points to the real axis, giving a rectangle \(Q_0\). This does not change
\(\max|\Im c|\), the upper bound on \(|c|\), or the initial escape radius.

The implementation starts with

\[
\eta=\tfrac12\bigl(x_{\min}-R_Q\bigr)>0,
\]

where \(R_Q\) is an outward upper escape-radius bound. It expands both
coordinate intervals of \(Q_0\) by \(\eta\), computes an outward upper radius
\(R_+\), and checks

\[
R_+<-\max\Re Q_+.
\]

If needed it halves \(\eta\) exactly, with a finite attempt limit. Failure to
establish a strict collar is an explicit refusal. All certificate arithmetic
uses the existing 80-bit outward dyadic intervals.

Every radius-\(\eta\) complex disk centered in \(Q_0\) lies inside \(Q_+\).
The strict guard gives a holomorphic neighborhood even when a Cauchy circle
touches the closed expanded rectangle. Each Julia address limit is bounded by
\(R_+\), so Cauchy's formula gives the uniform finite cap

\[
|V_\omega(c)|=|\partial_c H(c,\omega)|\le M_1:=R_+/\eta
\qquad(c\in Q_0).
\]

Higher Cauchy caps \(j!R_+/\eta^j\) are available mathematically, but the new
mode uses direct value enclosures and does not propagate a Taylor remainder.
In particular, it never substitutes a Euclidean \(q\ge1\) into the original
formulas involving \((1-q)^{-1}\).

## Near-real state support and safe tightening

At a real parameter, the inverse maps preserve real points. Uniqueness of the
address limit therefore makes \(H(x,\omega)\) real. Integration along the
vertical segment, entirely contained in \(Q_0\), gives

\[
|\Im H(x+iy,\omega)|\le M_1|y|.
\]

Together with the escape disk, this supplies the rectangular state support

\[
|\Re H|\le R_Q,\qquad
|\Im H|\le\min(R_Q,M_1\max_Q|\Im c|).
\]

Every intermediate genuine inverse-address point satisfies the same support,
so interval propagation can intersect with it after each inverse step.
This is particularly useful for narrow complex patches close to the real axis.

The inverse-response recurrence and normalization are unchanged:

\[
V_{\rm new}=\frac{V_{\rm tail}-1}{2z_{\rm new}},\qquad
W=V/B.
\]

Before removing any prefix from the search heap, its current complete-cover
upper bound \(U\) already bounds every \(|W|\) on \(Q\). Previously pruned
prefixes are still covered because their upper bounds were below a monotonically
increasing witness floor. Consequently the search may tighten the normalized
response cap to \(U\), and the response cap on \(Q\) to

\[
\min(M_1,U\sup_Q|B|).
\]

The requested tolerance is never assumed as a cap. The new bound comes from a
previous complete address cover, before the next prefix is removed.

There is an essential distinction for horizontal atlas edges. An off-axis edge
does not contain its vertical anchoring segment. A tighter response bound on
that edge alone cannot tighten the integral along the omitted segment. Such
boxes retain the original collar-derived imaginary support. The imaginary
support may tighten from \(U\) only when the original box itself contains
\(\Im c=0\), so every anchoring segment lies inside it. A focused regression
checks this restriction as well as conjugate horizontal-edge certificates.

## Acceptance and scope

The solver still encloses every infinite inverse address. It accepts only when
the absolute residual upper bound is at most the configured \(1+\delta\).
A genuine finite-preimage response above the target remains a distinct
counterexample; prefix/depth exhaustion remains unresolved. The original
analytic factor is not assumed to be exactly maximal near the Shore.

The new guard permits an open complex neighborhood around each real \(c<-2\).
The measured certificates are isolated finite two-dimensional patches; they do
not imply a continuously covered corridor reaching \(-2\). The guard refuses
\(-2\), boxes touching it, and unsupported root-sheet configurations.

The resulting value bounds do not certify derivatives of the maximum sensitivity
field. They also do not establish perceptual equivalence, Shore crossings, or
smooth runtime handoffs. The same coherent analytic operational jet is evaluated
on accepted tiles, with binary64 evaluation error outside the exact mathematical
value enclosure.
