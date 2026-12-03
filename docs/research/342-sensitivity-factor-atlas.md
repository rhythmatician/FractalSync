# Experimental sensitivity factor atlas

Research/prototype for [#342](https://github.com/rhythmatician/FractalSync/issues/342),
with #145, #150, #161 and #271. This implements the first tier of the proposed
four-part cache: an analytic response factor, dynamical coordinate charts,
adaptive inverse-address enclosures, and complete boundary certificates.

**Status:** opt-in Rust prototype. It approximates maximum labelled Julia-point
response on explicitly certified far-exterior patches. It is not a global
Map Surface, a signed Shore-distance provider, a perceptual metric, or an adopted
Physics profile. The mathematical arguments below are conventional; this change
adds no Lean declarations. Exact rational interval code is tested, not formally
verified. The earlier #334/#341 formal results do not by themselves certify this
new exterior construction or its executable arithmetic.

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
| Adaptive address bounds | `sensitivity_atlas/interval.rs`, `certificate.rs` | Enclose all Julia addresses with 80-bit outward dyadic rational arithmetic, retaining complete prefix coverage and explicit budget outcomes. |
| Boundary-to-interior certificates | `sensitivity_atlas/mod.rs` | Cover every edge continuously with parameter boxes, then apply maximum modulus under a whole-tile motion-domain guard. |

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
\(|(f_c^n)'|\ge(2a)^n\). Thus \(K_c=J_c\). Choosing a common disk and root sheet on
a parameter neighborhood gives locally uniform holomorphic address limits and
actual parameter derivatives. Differentiated conjugacy gives

\[
V(g_s(z))=\frac{V(z)-1}{2g_s(z)},\qquad |V|\le M.
\]

The executable guard for a compact parameter rectangle uses its outward bounds
\(C_{\min},C_{\max}\), \(R_{\max}=R(C_{\max})\), and requires

\[
-\max\Re c>R_{\max},\qquad C_{\min}-R_{\max}>1/4.
\]

The first condition fixes the principal inverse square root over the common disk;
the second supplies strict contraction. Strict inequalities give a neighborhood
of the closed tile. They are sufficient far-exterior conditions, not a global
classification of hyperbolic parameters. Unsupported near-Shore tiles are
reported explicitly, including the vicinity of \(c=-2\).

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

### Complete boundary coverage

For each address, \(V_\omega(c)/B(c)\) is holomorphic on the common parameter
neighborhood. Maximum modulus gives

\[
\sup_{c\in\Omega}\sup_\omega |V_\omega(c)/B(c)|
\le\sup_{c\in\partial\Omega}\sup_\omega |V_\omega(c)/B(c)|.
\]

For multiplier tiles, apply the same argument to the holomorphic composition
with \(P(m)\). The builder first validates the entire image rectangle, then
recursively encloses whole edge segments until each meets the target. Corner
sampling would not suffice. If boundary refinement exhausts its budget, the
builder can subdivide the parameter tile within a separate leaf/depth budget.

The artifact records every accepted segment and its exact rational upper bound.
`verify_and_load` checks tree topology, complete edge coverage, common motion
domains and replays each segment's address bound. It does not trust serialized
acceptance flags. Tile midpoints must be exactly representable in binary64,
so the runtime partition matches the rational domain. Residual upper bounds are
rounded upward when preparing the compact runtime representation.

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
atlas. This method supplies spatial jets for a specified floor. It does not
implement the time-dependent work terms, actuation law, Shore potential or
crossing experiments in #342. A positive floor alone does not smooth ridges of
the true supremum.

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

### Recorded prototype run

The checked-in [report](342-sensitivity-atlas/report.json) and its three evidence
artifacts retain the complete successful and unsuccessful results. This run used
native x86-64 Linux, Rust 1.100.1, release optimization, seven batches of 10,000
varying warm queries, and the budgets recorded in each artifact.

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

The corridor result is a construction failure at the stated budget, including
an unresolved \(c=-10\) query in that particular artifact. The small independent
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

The actionable result is local: prepared analytic-factor queries are inexpensive,
and one shared analytic formula removes tile-fit seams. The limiting work in this
prototype is constructing useful certified coverage. Derivative fidelity and
near-Shore behavior remain separate unresolved requirements.

### Commands

```sh
cargo test --locked -p runtime_core --release --features experimental-sensitivity-atlas --lib sensitivity_atlas
cargo run --locked -p runtime_core --release --features experimental-sensitivity-atlas --example sensitivity_atlas_probe -- tmp/sensitivity-atlas
```

The probe writes versioned evidence artifacts and a report of construction work,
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

Before adoption: establish useful coverage near the Shore, choose the intended
smooth operational field and quantify derivative fidelity, add residual/factor
transitions where this baseline fails, and compare whole Physics trajectories
and canonical renders. The four-part cache is now executable, but those are
distinct requirements for replacing the existing Map Surface.
