# Experimental sensitivity factor atlas

Research/prototype for [#342](https://github.com/rhythmatician/FractalSync/issues/342),
with #145, #150, #161 and #271. This implements the first tier of the proposed
four-part cache: an analytic response factor, dynamical coordinate charts,
adaptive inverse-address enclosures, and complete boundary certificates.

**Status:** opt-in Rust prototype. It approximates maximum labelled Julia-point
response on explicitly certified exterior patches. It is not a global
Map Surface, a signed Shore-distance provider, a perceptual metric, or an adopted
Physics profile. The mathematical arguments below are conventional; this change
adds no Lean declarations. Exact rational interval code is tested, not formally
verified. The earlier #334/#341 formal results do not by themselves certify this
new exterior construction or its executable arithmetic.

The [round-2 report](342-sensitivity-atlas-round2.md) records the certified
exterior corridor. The [round-3 report](342-sensitivity-atlas-round3.md) adds
narrow two-dimensional patches approaching the real Shore endpoint and selects
a separate smooth operational continuation. Its
[Cauchy construction](342-cauchy-sensitivity-enclosures.md) removes the old
one-step Euclidean contraction cutoff; its
[quartic field](342-quartic-response-field.md) corrects a smoothness obstruction
in the original quadratic floor. Neither extends the natural-gain certificate
through the Shore.

## What is cached

For a common holomorphic Julia motion, let

\[
k(c)=\sup_\omega |\partial_c H(c,\omega)|.
\]

Use the marked repelling fixed point and its second preimage

\[
p(c)=\frac{1+\sqrt{1-4c}}2,\qquad
A(c)=\sqrt{-p(c)-c},\qquad B(c)=A'(c).
\]

On the supported left-exterior branch, both roots have positive real part and
the orbit is \(A\mapsto-p\mapsto p\). In particular, \(B\) is the response of an
actual Julia point. Differentiating gives

\[
B=\frac{-p'-1}{2A}=\frac{1-p}{(2p-1)A}.
\]

The common domain excludes the possible zeros and singularities in this
expression. Therefore the residual

\[
F(c)=k(c)/|B(c)|
\]

is at least one. The builder accepts a tile only after establishing

\[
1\le F(c)\le1+\delta\quad\hbox{throughout the tile}.
\]

An accepted tile evaluates the analytic approximation \(\widehat k=|B|\).
The residual approximation in this first tier is exactly one, so there are no
spline coefficients. Its error obeys

\[
0\le k-\widehat k\le\delta\widehat k,\qquad
0\le1-\widehat k/k\le\delta/(1+\delta).
\]

Tiles where this approximation cannot meet the requested tolerance remain
unresolved. Refining the parameter domain can reduce interval overestimation;
it cannot make an actually inadequate factor accurate. A genuine competing
Julia response exceeding the target is a distinct failure reason.

The test at \(c=-5+5i\) matters: this factor is almost exact in many far-exterior
locations, but another preimage exceeds it there by more than 0.001. A tightly
resolved supremum does not imply an accurate baseline. Acceptance uses the
absolute residual upper limit \(1+\delta\), never just a small upper/lower search
gap.

## The four mechanisms in executable form

| Mechanism | Implementation | Role |
| --- | --- | --- |
| Analytic factor | `sensitivity_atlas/field.rs` | Evaluate \(\log|B|\), its Cartesian gradient and Hessian from one analytic expression. |
| Parameter charts | `sensitivity_atlas/membership.rs` and exact polynomial images in `mod.rs` | Build rectangular tiles in Cartesian \(c\) or marked multiplier \(m\) coordinates, with \(c=m(2-m)/4\). |
| Adaptive address bounds | `sensitivity_atlas/interval.rs`, `certificate.rs` | Enclose all Julia addresses with direct boxes, centered Taylor bounds, or trapping-disk/Cauchy bounds in 80-bit outward dyadic rational arithmetic, retaining complete prefix coverage and explicit budget outcomes. |
| Boundary-to-interior certificates | `sensitivity_atlas/domain.rs`, `mod.rs`, `refinement.rs` | Cover every edge continuously with parameter boxes, apply maximum modulus under a whole-tile motion-domain guard, and allocate the tile-refinement budget deterministically. |

Both the builder and runtime evaluator are Rust-owned under ADR 0001. Construction
is offline. A prepared query performs chart membership, tree lookup and an
analytic jet evaluation. It performs no address search, fitting, arbitrary
precision arithmetic, or cache mutation.

This is a deliberately narrow first tier of a residual atlas. Nonconstant
residual fits, multiple response factors, and smooth transitions between
different factors are not implemented. The structure provides a concrete place
to add them when measured value and derivative requirements justify them.

### Coordinate choice

The first two charts are Cartesian and the marked multiplier
\(m=1-\sqrt{1-4c}\), restricted to \(\Re m<1\). The polynomial inverse is injective
there: if \(P(m_1)=P(m_2)\) with different inputs, then \(m_1+m_2=2\), which is
impossible in that half-plane.

Multiplier coordinates allow exact interval polynomial images of entire edges.
Scale/Twist \(m=e^{-S-iT}\), log-polar and local parabolic charts remain candidates
for later builders. This change does not claim they have been implemented or that
one chart is globally optimal. In particular, \(S=0\) is only the main-cardioid
boundary, not the entire Shore. Canonical state remains Cartesian \(c\).

Runtime multiplier lookup does not assume an error bound for the library complex
square root. For a computed estimate \(q\), the forward polynomial residual gives

\[
|m(c)-q|\le\frac{4|P(q)-c|}{2-\Re q},\qquad \Re c<0,\ \Re q<1.
\]

Outward basic binary64 arithmetic bounds this residual and its denominator.
The resulting coordinate box must be covered by the union of accepted leaves.
If it straddles several accepted tiles, the query returns the largest applicable
value bound. If any intersected region is unresolved or outside the root domain,
the query refuses. No arbitrary coordinate epsilon widens the proved domain.
This enclosure relies on ordinary IEEE round-to-nearest basic arithmetic; it is
not a machine-checked floating-point implementation proof.

## Mathematical premises for whole-set coverage

For one parameter put \(C=|c|\) and

\[
R=\frac{1+\sqrt{1+4C}}2,\quad a=\sqrt{C-R},\quad
q=\frac1{2a},\quad M=\frac q{1-q}.
\]

For \(C>5/4+\sqrt5/2\), one has \(C>R\) and \(q<1\). Every bounded orbit lies
in \(|z|\le R\): outside this disk, \(|f_c(z)|\ge |z|^2-C>|z|\), and a finite
limit of the increasing norms would contradict the same strict inequality.
Every bounded point also satisfies \(|z|\ge a\), by
\(|z|^2=|f_c(z)-c|\ge C-R\).

The two inverse roots preserve the disk, exhaust all preimages and have disjoint
images. Their spatial derivatives have modulus at most \(q\). Uniform contraction
therefore gives unique address limits, and every bounded orbit has an address.
The filled set has empty interior: on a hypothetical interior disk, bounded
iterates would have uniformly bounded derivatives by Cauchy's estimate, whereas
\(|(f_c^n)'|\ge(2a)^n\). Thus \(K_c=J_c\). A consistent root sheet and uniform
contraction on a parameter neighborhood give locally uniform holomorphic address
limits and actual parameter derivatives. Differentiated conjugacy gives

\[
V(g_s(z))=\frac{V(z)-1}{2g_s(z)},\qquad |V|\le M.
\]

### Original Euclidean-contraction domain guards

Both guards use outward bounds \(C_{\min},C_{\max}\) for \(|c|\) on a compact
parameter rectangle and \(R_{\max}=R(C_{\max})\). The original `CommonDisk` guard
requires

\[
-\max\Re c>R_{\max},\qquad C_{\min}-R_{\max}>1/4.
\]

The first condition fixes the principal inverse square root over one disk
\(|z|\le R_{\max}\) for every parameter in the rectangle. That disk is invariant
because \(R_{\max}^2=R_{\max}+C_{\max}\); the second condition gives a uniform
contraction factor
\(q=[2\sqrt{C_{\min}-R_{\max}}]^{-1}<1\). This stronger guard remains mandatory
for interval prefix searches, including the Taylor method below. Those searches
combine a whole parameter box with an independent whole-tail enclosure, so a
pointwise disk argument alone would not justify their interval propagation.

The round-2 `PointwiseDisks` guard is sufficient for the whole-tile holomorphic
motion needed by maximum modulus. It allows the invariant disk to vary with
the parameter: \(|z|\le R(|c|)\). Put \(x=-\Re c\), and let \(x_{\min}\) be its
lower bound and \(y_{\max}=\max|\Im c|\). The executable conditions are

\[
x_{\min}>2,\qquad
x_{\min}^3(x_{\min}-2)>y_{\max}^2,\qquad
C_{\min}-R(C_{\min})>1/4.
\]

For \(x>2\), the root-sheet condition \(x>R(|c|)\) is equivalent to
\(x^3(x-2)>(\Im c)^2\). Its left side increases with \(x\), so the displayed
endpoint test proves the same principal inverse-root choice throughout the
rectangle. Also, \(C-R(C)\) increases here. Its value at \(C_{\min}\) therefore
gives a uniform \(q<1\) on all the varying disks. Finite inverse compositions
with one fixed address are holomorphic on a common parameter neighborhood;
successive compositions differ by at most \(2R_{\max}q^n\). Their locally uniform
limits give the required common labelled Julia motion. One invariant disk shared
by every parameter is unnecessary for this conclusion.

All these inequalities are strict, so compactness supplies a neighborhood of the
closed tile. They remain sufficient far-exterior conditions, not a classification
of hyperbolic parameters. Unsupported near-Shore tiles are reported explicitly,
including the vicinity of \(c=-2\). A tile passing `PointwiseDisks` can still need
edge subdivision before its parameter boxes pass `CommonDisk` and admit interval
certificates. The weaker whole-tile test never bypasses that arithmetic guard.

Round 3 adds `TrappingDisks`, which keeps the first two strict inequalities but
replaces the Euclidean contraction premise with a Schwarz-Pick argument on
strictly trapping disks. Its `CauchyBox` enclosure mode establishes a common
expanded parameter neighborhood and obtains a finite response cap by Cauchy's
formula. It does not use the old formulas involving \((1-q)^{-1}\) when
\(q\ge1\). The [separate proof note](342-cauchy-sensitivity-enclosures.md)
details the complete-address argument, real-axis anchoring, and safe cap
tightening. Existing `Box` and `CenteredTaylor` algorithms retain the premises
and arithmetic described in the following sections.

### Exact arithmetic and adaptive address search

For a finite inverse prefix, begin with the whole tail support
\(|z|\le R_{\max}\), \(|V|\le M\), and propagate it through the prefix in reverse
order. With \(W=V/B\), the recurrence is

\[
W_{\rm new}=\frac{W_{\rm tail}-1/B}{2z_{\rm new}}.
\]

A finite pullback of the repelling fixed point is a genuine lower witness.
The reference \(A\) independently establishes \(F\ge1\). Starting with one outer
sign covers both response magnitudes by symmetry. Splitting a prefix appends
both possible tail signs. A prefix can be pruned only if its uniform upper bound
cannot beat a genuine uniform lower witness. The remaining prefix cover bounds
every infinite address, not just sampled points.

Every interval operation rounds outwards onto an 80-bit dyadic grid using
`BigRational`/`BigInt`; square roots use integer floor square roots. Ordinary
floating-point arithmetic does not decide certificate acceptance. Global spatial
and response squares can be intersected with intermediate boxes because they
contain every genuine state. Box dependency still causes overestimation.

Node/depth caps retain an enclosure and an unresolved result. The caps are work
budgets; neither an exhausted search nor a small search gap becomes an accepted
analytic tile.

### Centered Taylor value certificates

Direct boxes lose the dependence between \(V(c)\) and \(B(c)\) as the parameter
varies. The `CenteredTaylor` method retains the original direct upper bound and
intersects it with a centered expansion of each normalized holomorphic branch.
It uses derivatives to certify values of \(F\); it does not infer derivatives of
the supremum from a value bound.

For each address write \(V_j=\partial_c^j z\), \(j=1,2,3\). Differentiating
\(z_{\rm tail}=z_{\rm new}^2+c\) gives

\[
V_{1,\rm new}=\frac{V_{1,\rm tail}-1}{2z_{\rm new}},\qquad
V_{2,\rm new}=\frac{V_{2,\rm tail}-2V_{1,\rm new}^2}{2z_{\rm new}},
\]

\[
V_{3,\rm new}=
\frac{V_{3,\rm tail}-6V_{1,\rm new}V_{2,\rm new}}{2z_{\rm new}}.
\]

With the common-disk contraction factor \(q\), uniform derivative caps are

\[
M_1=\frac q{1-q},\qquad
M_2=\frac{2qM_1^2}{1-q},\qquad
M_3=\frac{6qM_1M_2}{1-q}.
\]

The derivative suprema are finite before rearranging these recurrence
inequalities: the common holomorphic-motion neighborhood and uniform spatial
bound supply uniform Cauchy estimates. Starting each prefix with the complete
tail supports \(|z|\le R_{\max}\), \(|V_j|\le M_j\), the implementation propagates
all three recurrences with outward arithmetic. Intersections with the global
support squares retain every genuine tail. These are parameter derivatives of
actual address points, not derivatives of interval endpoints.

Normalization uses derivatives of the same analytic factor \(B=A'\):

\[
p'=\frac1{1-2p},\quad p''=2(p')^3,\quad p'''=12(p')^5,
\]

\[
B=\frac{-p'-1}{2A},\qquad
B'=\frac{-p''-2B^2}{2A},\qquad
B''=\frac{-p'''-6BB'}{2A}.
\]

Thus for \(W=V_1/B\),

\[
W'=\frac{V_2-WB'}B,\qquad
W''=\frac{V_3-2W'B'-WB''}B.
\]

Let \(c_0\) be the exact midpoint of the parameter rectangle and
\(\Delta=c-c_0\). Convexity keeps the whole segment from \(c_0\) to \(c\) inside
the rectangle, so

\[
W(c)=W(c_0)+\Delta W'(c_0)+\mathcal R(c),\qquad
|\mathcal R(c)|\le\frac{|\Delta|^2}{2}
\sup_{\text{whole parameter box}}|W''|.
\]

The center enclosures contain \(W(c_0)\) and \(W'(c_0)\) for every tail of the
prefix. If rounding widens the exact midpoint to an interval, that interval still
contains \(c_0\) and stays inside the original box; the outward difference box
contains every \(c-c_0\). A center-only bound on \(W''\) would be insufficient.
The remainder always uses derivatives enclosed over the whole parameter box.

A cheap address-independent remainder bound follows from
\(b=\inf|B|>0\), \(b_1=\sup|B'|\), and \(b_2=\sup|B''|\), all on that box:

\[
\sup|W''|\le
\frac{M_3}{b}+\frac{2M_2b_1}{b^2}
+\frac{M_1b_2}{b^2}+\frac{2M_1b_1^2}{b^3}.
\]

When this remainder prevents acceptance but the linear Taylor part is below the
target, the implementation also computes a prefix-specific whole-box \(W''\)
enclosure. Each prefix retains the minimum of its direct upper bound and the
available valid Taylor upper bounds. Acceptance still requires a complete
address-cover upper bound at most \(1+\delta\).

The search can tighten derivative caps without assuming its desired conclusion.
Before removing a prefix from the heap, let

\[
H=\max(\text{current uniform lower witness},\ \text{active heap maximum}).
\]

This is already an upper bound for every address on the whole parameter box:
active prefixes remain covered by the heap, and previously pruned prefixes had
upper bounds below a lower witness that can only increase. Consequently,

\[
\widetilde M_1=\min\!\left(M_1,\ H\sup_{\text{box}}|B|\right)
\]

is a valid new cap on \(|V_1|\). Substituting it into the displayed \(M_2,M_3\)
formulas gives new valid derivative caps. Both children use this same pre-removal
complete-cover bound; older heap bounds remain valid even if looser. The target
\(1+\delta\), a sampled maximum, and a center-only response bound never enter
this bootstrap as assumed whole-box bounds.

### Complete boundary coverage

For each address, \(V_\omega(c)/B(c)\) is holomorphic on the common parameter
neighborhood. Maximum modulus gives

\[
\sup_{c\in\Omega}\sup_\omega |V_\omega(c)/B(c)|
\le\sup_{c\in\partial\Omega}\sup_\omega |V_\omega(c)/B(c)|.
\]

For multiplier tiles, apply the same argument to the holomorphic composition
with \(P(m)\). The builder first validates the entire image rectangle using its
configured motion-domain guard, then recursively encloses whole edge segments
until each passes its selected enclosure's arithmetic-domain guard and meets the value target. Corner
sampling would not suffice. If boundary refinement exhausts its budget, the
builder can subdivide the parameter tile within a separate leaf/depth budget.

By default, new builds allocate tile-refinement work by largest chart area first.
Equal midpoint quadtree subdivision makes a depth-\(d\) tile's area exactly \(4^{-d}\)
times the root area, so increasing depth gives this ordering without a
floating-point area comparison; node identity breaks ties deterministically.
This allocates work across pending tiles under a fixed budget. It does not change
the acceptance test, fill unresolved regions, or rank tiles by area in another
coordinate chart. The original depth-first order remains selectable for
controlled comparisons.

The artifact records every accepted segment and its exact rational upper bound.
`verify_and_load` checks tree topology, complete edge coverage, common motion
domains and replays each segment's address bound. Replay uses the original
configured target, enclosure method and search budget, then independently checks
that the recomputed upper bound does not exceed the segment's recorded bound.
Using the recorded bound as the search target could change the target-dependent
Taylor work and subsequent prefix order. Serialized acceptance flags alone are
never sufficient. Tile midpoints must be exactly representable in binary64, so
the runtime partition matches the rational domain. Residual upper bounds are
rounded upward when preparing the compact runtime representation.

Version-3 artifacts add the selectable `CauchyBox` and `TrappingDisks` policies.
Version-2 artifacts persist `enclosure_method`, `refinement_order` and
`motion_domain`, and cannot opt into those newer proof premises. Fresh build
defaults remain `CenteredTaylor`, `LargestAreaFirst`
and `PointwiseDisks`. Missing policy fields deserialize to `Box`, `DepthFirst`
and `CommonDisk`, preserving version-1 evidence semantics. Version-1 artifacts
are accepted only with those original policies; they still undergo boundary
coverage checks and certificate replay, as do version-2 files. This compatibility does not upgrade old
coverage claims to the new algorithms' results.

## Coherent jets, seams and regularization

Let \(h=\log|B|\), \(L=B'/B\), and \(L'=B''/B-L^2\). The evaluator returns

\[
\nabla h=(\Re L,-\Im L),\qquad
Hh=\begin{pmatrix}\Re L'&-\Im L'\\-\Im L'&-\Re L'\end{pmatrix}.
\]

The unregularized Hessian has zero trace. All accepted tiles evaluate this same
function, so tile boundaries introduce no different polynomial fits or derivative
blending. Availability can still end at an unresolved region; a flight provider
needs an explicit smooth handoff before adopting this field.

For a spatially constant reciprocal-gain floor,

\[
h_\epsilon=h-\tfrac12\log(1+\epsilon^2e^{2h}),\qquad
\alpha=(1+\epsilon^2e^{2h})^{-1},
\]

\[
\nabla h_\epsilon=\alpha\nabla h,\qquad
Hh_\epsilon=\alpha Hh-2\alpha(1-\alpha)\nabla h\nabla h^\mathsf T.
\]

The implementation evaluates these stably in the log domain. Epsilon is not part
of the stored natural-field certificate; changing it does not rebuild the
atlas. This original method supplies spatial jets for a specified floor, with
no actuation law or Shore potential. A positive floor alone does not smooth
ridges of the true supremum.

Round 3 also shows that this quadratic floor retains a cusp even for the single
factor \(B\) at \(c=-2\). The new, explicitly selected `shore_field` API instead
uses \(Z=1/B^2\) and
\(h_{4,\epsilon}=-\tfrac14\log(|Z|^2+\epsilon^4)\), which is real analytic
on \(\Re c<0\) at every positive floor. `shore_bounds` encloses its spatial
derivatives over whole rectangles. The
[operational-field note](342-quartic-response-field.md) proves these statements;
the [round-3 experiment](342-sensitivity-atlas-round3.md) records real-axis
crossings and time-dependent metric work in a zero-force, zero-potential model.
That experimental continuation is separate from the atlas's natural-value
availability and from an adopted Physics profile.

**Derivative fidelity remains unproved.** These are coherent derivatives of the
analytic operational approximation. A small value residual does not bound the
true sensitivity Hessian, which may not exist at maximizer switches. The
mathematical value envelope also does not include binary64 analytic-evaluation
rounding error. No `GeometryJet.d` slot is repurposed: signed Shore/realm
authority, the current log bowl, controller versions and existing replay
semantics remain separate.

## Independent real-axis reference

For \(c=-C\), \(C\ge45/16\), let \(r=R(C)\), \(t=r-1\),
\(a=\sqrt{C-r}=\sqrt{t^2-1}\), \(b=1/(2t+1)\). The conventional invariant from
the preceding research increment gives

\[
k(-C)=\frac{bt}{a}=\frac{1-b}{2a}=\frac{da}{dC}.
\]

For positive magnitudes \(x\in[a,r]\) and their \(C\)-derivatives \(u\),
the interval \(bx/r\le u\le bt/a\) is invariant under
\(x=\sqrt{C+s y}\), \(u_x=(1+s u_y)/(2x)\), \(s=\pm1\).
The seed \((r,b)\) belongs to it. The negative-tail lower inequality reduces to
\(a\ge2-t\), valid for \(t\ge5/4\). The positive-tail upper inequality follows
from \(2\sqrt{C+a}\ge1+(2+1/t)a\); its squared difference is
\(2+4/t+1/t^2-2a/t>0\). The negative-tail upper function
\((1-by/r)/(2\sqrt{C-y})\) increases on \([a,r]\), and at \(r\) equals \(bt/a\).
The remaining positive-tail lower bound reduces to \(x^2\le r^2\).
Uniform holomorphic convergence passes these finite-preimage inequalities to
all Julia addresses, and \(a\mapsto-r\mapsto r\) attains the upper bound.

This supplies the \(c=-10\) test fixture. It proves neither a transverse jet of
the supremum nor exact dominance on a complex neighborhood. The interval builder
does not assume exact dominance when accepting two-dimensional tiles.

## Reproduction and adoption boundary

### Recorded round-1 baseline

The checked-in [report](342-sensitivity-atlas/report.json) and its three evidence
artifacts retain the complete successful and unsuccessful round-1 results, using
direct boxes, depth-first refinement and the common-disk whole-tile guard. The
measurements below remain that baseline; the
[round-2 results note](342-sensitivity-atlas-round2.md) records comparisons for
the revised construction. This baseline run used native
x86-64 Linux, Rust 1.100.1, release optimization, seven batches of 10,000 varying
warm queries, and the budgets recorded in each artifact.

| Fixture | Requested residual tolerance | Accepted / unresolved leaves | Covered chart area | Construction | Prepared tile data |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cartesian \([-10.125,-9.875]\times[-0.125,0.125]\) | 1% | 1 / 0 | 100% | 5.97 s | 96 bytes |
| Multiplier \([-5.5,-5.25]\times[-0.03125,0.03125]\) | 1% | 10 / 0 | 100% | 53.19 s | 960 bytes |
| Cartesian corridor \([-12,-3]\times[-0.25,0.25]\) | 2% | 4 / 12 | 0.390625% | 49.70 s | 1,536 bytes |

The local Cartesian tile has the uniform residual bound
\(F\le1.0084517534184836\), rounded upward. Its runtime metadata is 96 bytes;
its separate, replayable proof transcript is 27,944 bytes. Those sizes exclude
shared executable code and allocator overhead, and are not a global memory
comparison against a raster. The multiplier fixture contains different physical
parameters, so its larger construction cost does not establish a general chart
ranking.

The round-1 corridor result is a construction failure at the stated budget,
including an unresolved \(c=-10\) query in that particular artifact. The small independent
Cartesian artifact does cover \(-10\). The broad artifact uses only 16 leaves
and 64 attempted boundary segments per tile; conservative box dependency and
depth-first allocation exhaust these budgets. No unresolved region is silently
filled. Broad coverage requires better enclosures and/or refinement allocation,
not a faster query evaluator alone.

| Warm native operation | Median per query |
| --- | ---: |
| Analytic logarithmic gain jet alone | 94 ns |
| Cartesian atlas lookup and jet | 107 ns |
| Multiplier atlas lookup and jet | 212 ns |
| Cartesian atlas, floor, conformal metric and connection | 151 ns |
| Multiplier atlas, floor, conformal metric and connection | 257 ns |
| Existing SDF bridge jet | 575 ns |

Atlas timings use a small neighborhood of \(-10\). SDF timings use
\(0.4+0.1i\), within its supported provider domain; all 101 distinct checked
queries report `Regular`. These are different scalar fields and domains, and
the full integration/potential/rendering paths were not benchmarked. In
particular, this does not compare against the log bowl's analytic exterior
handoff at \(-10\).

The actionable round-1 result is local: prepared analytic-factor queries are
inexpensive, and one shared analytic formula removes tile-fit seams. The limiting work in this
prototype is constructing useful certified coverage. Derivative fidelity and
near-Shore behavior remain separate unresolved requirements.

### Commands

```sh
cargo test --locked -p runtime_core --release --features experimental-sensitivity-atlas --lib sensitivity_atlas
cargo run --locked -p runtime_core --release --features experimental-sensitivity-atlas --example sensitivity_atlas_probe -- tmp/sensitivity-atlas
```

The original probe explicitly selects `Box`, `DepthFirst` and `CommonDisk` to
retain the round-1 algorithm and budget choices despite the revised defaults.
See the [round-2 results note](342-sensitivity-atlas-round2.md) for the new
construction comparisons and their reproduction commands. The original probe
writes versioned evidence artifacts and a report of construction work,
accepted/unresolved coverage, runtime storage and native query timings. Runtime
timings exclude construction and certificate replay. The SDF comparison runs the
actual raster bridge on its supported domain; it is a cost comparison between
different fields and regions, not an accuracy-equivalent replacement benchmark
or a full Physics speedup measurement.

Tests cover arithmetic enclosure, true competing responses, budget exhaustion,
domain refusal, coherent analytic derivatives, floor limits, chart membership,
complete boundary coverage, artifact replay/tampering, and queries across
accepted/unresolved leaf boundaries. The experiment has no browser binding or
flight-controller path. The current default pipeline is unaffected, so it does
not require a controller/feature-version or golden-vector change.

Round 3 selects and tests one smooth operational candidate through \(-2\), while
leaving whole-Julia derivative fidelity unproved. Before adoption: establish
useful regional coverage near other Shore components, add residual/factor
transitions where this baseline fails, and compare whole Physics trajectories
and canonical renders. The four-part cache is now executable, but those are
distinct requirements for replacing the existing Map Surface.
