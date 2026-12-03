# Sensitivity atlas, round 3: approach to the Shore and a smooth response field

Research for [#342](https://github.com/rhythmatician/FractalSync/issues/342), building
on the atlas foundation in merged
[PR #346](https://github.com/rhythmatician/FractalSync/pull/346).
The [Cauchy enclosure note](342-cauchy-sensitivity-enclosures.md) and
[quartic field note](342-quartic-response-field.md) contain the conventional
arguments. This report records the implementation decision and measured results.
Neither the new arguments nor the executable interval arithmetic are Lean proofs.

## Result and decision

The exterior certifier now reaches small complex patches centered as close as
\(c=-2-2^{-20}\), retaining a 2% residual target for the maximum labelled
Julia-point response. These are disjoint two-dimensional patches. They do not
extend the previously certified corridor continuously to the Shore, and the
certifier still refuses the endpoint and boxes that cross it.

For a smooth operational field, the first candidate is the quartic reciprocal
floor of the marked preimage response. It has coherent analytic spatial jets
through \(-2\), a controllable peak gain, and explicit regional derivative bounds.
The quadratic reciprocal floor caps the gain but leaves a spatial cusp there.
The chosen field passes the saved differential checks and a real-axis crossing
diagnostic with fixed and prescribed time-dependent floors.

This selects an experimental field for further Physics integration. The current
signed Shore provider, log-bowl potential, flight profiles, and renderer are not
replaced by this work. The field's smooth continuation through \(-2\) is not a
certificate of fidelity to whole-Julia sensitivity through the Shore.

## Extending the exterior certificate

The earlier sufficient inverse-derivative condition was

\[
\frac{1}{2\sqrt{|c|-R(|c|)}}<1,\qquad
R(C)=\frac{1+\sqrt{1+4C}}2.
\]

On the negative real axis this requires
\(|c|>5/4+\sqrt5/2\approx2.368\). It is a limitation of that Euclidean
contraction argument. The new `CauchyBox` enclosure uses strict trapping disks,
hyperbolic contraction, and a parameter collar on which every inverse-address
limit is holomorphic. Cauchy's estimate supplies a finite response cap from the
collar radius. Near-real state support and complete-cover response tightening
then reduce interval overestimation. No formula with a negative \((1-q)^{-1}\)
is used after the old contraction condition fails.

The whole-tile `TrappingDisks` guard checks a consistent labelled family on
overlapping local neighborhoods. Its strict geometric condition is

\[
x_{\min}>2,\qquad x_{\min}^3(x_{\min}-2)>y_{\max}^2,
\]

where \(x_{\min}=-\max\Re c\) and \(y_{\max}=\max|\Im c|\).
Boundary maximum modulus still transfers the continuous edge enclosures to
the entire accepted tile. The proof and the distinction between whole-tile
guards and individual Cauchy collars are in the Cauchy note.

The [domain report](342-sensitivity-atlas/round3/domain-report.json) contains
11 patches with center \(-2-\delta\) and coordinate halfwidth \(\delta/4096\).
Each search allows 2,047 evaluated prefixes and address depth 24. Selected
whole-box results follow; the displayed bounds retain their upward binary64 values.

| Real center | Halfwidth in each coordinate | Evaluated prefixes | Residual upper bound |
| --- | ---: | ---: | ---: |
| \(-2.5\) | \(2^{-13}\) | 41 | 1.0172587103428126 |
| \(-2.25\) | \(2^{-14}\) | 63 | 1.0115183585795242 |
| \(-2.125\) | \(2^{-15}\) | 81 | 1.0198050741557307 |
| \(-2-2^{-8}\) | \(2^{-20}\) | 283 | 1.018853067661801 |
| \(-2-2^{-16}\) | \(2^{-28}\) | 637 | 1.0190346611317627 |
| \(-2-2^{-20}\) | \(2^{-32}\) | 775 | 1.0190350700995916 |

Here the residual is \(k(c)/|B(c)|\), with \(k\) the maximum labelled
Julia-point parameter response and \(B=A'\) the marked preimage response.
These are whole-address enclosures over the requested boxes, not a finite
sample of Julia points. Prefix counts increase near the endpoint; the nearest
whole-box search took 2.9282 s in this run.

The separate [saved atlas](342-sensitivity-atlas/round3/near-shore.atlas.json)
certifies the nearest patch using four continuous edges. Its full width is
\(2^{-31}\) in each coordinate, with one accepted leaf and no unresolved leaves.
Its slightly different edge-based residual upper bound is **1.01903428642911**.
Construction took **12.2697 s**, and complete evidence replay took **12.5570 s**.
The prepared tile data occupy **96 bytes**; the evidence JSON occupies
**2,953 bytes**, excluding shared code and allocator overhead. Serialization
round-trip and all nine corner/edge/center query diagnostics pass; a query one
binary64 ULP outside the tile is refused.

These are single native release-run construction timings, not repeated runtime
benchmarks. The report retains refusals at \(-2\), for a touching box, and for a
crossing box. A one-prefix budget terminates unresolved with `NodeBudget`.

Chen and Kawahira already establish the real-exterior derivative estimate
\(O((-2-c)^{-1/2})\) as \(c\uparrow-2\); see their
[paper](https://arxiv.org/pdf/1808.08335), Theorem 1.3 and Remark 1.4.
The exponent is not a new discovery here. This work contributes explicit finite
patch certificates and an operational regularization experiment for this project.

## Why the floor changes order

With \(p=(1+\sqrt{1-4c})/2\), define the analytic invariant

\[
q=-\frac{(c+2)p}{p+1},\qquad Z=\frac{4q}{(q')^2}=\frac1{B^2}.
\]

The stable expression for \(q\) avoids cancellation near \(-2\).
The function \(Z\) is holomorphic on \(\Re c<0\), with
\(Z(-2)=0\), \(Z'(-2)=-6\), and \(|B|^{-2}=|Z|\) on the original branch.
The quadratic floor therefore gives

\[
h_2=-\tfrac12\log(\epsilon^2+|Z|)
=-\log\epsilon-3|c+2|/\epsilon^2+O(|c+2|^2).
\]

Its real-axis left and right derivatives at the endpoint are
\(+3/\epsilon^2\) and \(-3/\epsilon^2\). Exterior directional derivatives
also obstruct any differentiable extension agreeing with that exterior formula.
The positive floor bounds the value but does not supply the spatial smoothness
required for a coherent gradient and Hessian.

The selected candidate instead uses

\[
h=h_4=-\tfrac14\log(|Z|^2+\epsilon^4),\qquad
K=e^h,\qquad G=e^{2h}I,\qquad \epsilon>0.
\]

It is real analytic throughout \(\Re c<0\), including \(-2\), with exact jets

\[
K(-2)=\epsilon^{-1},\quad \nabla h(-2)=0,\quad
Hh(-2)=-18\epsilon^{-4}I,\quad
\mathcal K(-2)=36\epsilon^{-2}.
\]

The leading transition width is \(\epsilon^2/6\). Quartic and quadratic floors
have the same peak gain and far-field limit, and
\(1\le K_4/K_2\le2^{1/4}\). Quartic regularization attenuates the far-field
response less, but changes the transition profile. It is the first candidate
because one parameter provides the required smoothness and exact ceiling.
An independent smoothing width remains possible if trajectory evidence warrants
the additional control; it is not needed to repair this cusp.

![Quartic gain, smooth gradient, quadratic cusp, and conditioning](342-sensitivity-atlas/round3/shore-field.svg)

## Conditioning and cache implications

Smoothness does not remove the cost of a small floor. The following bounds
apply on the whole rectangle \([-2.125,-1.875]\times[-0.125,0.125]\).
Endpoint quantities are exact formulas; regional bounds are rounded upward here
for display. Exact rational bounds are retained in the
[field report](342-sensitivity-atlas/round3/field-report.json).

| \(\epsilon\) | Peak gain | Leading width | Endpoint \(\|Hh\|\) | Regional \(\|Hh\|\) upper | Hessian Lipschitz upper |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.125 | 8 | 0.00260417 | 73,728 | 107,552 | 199,524,809 |
| 0.25 | 4 | 0.0104167 | 4,608 | 6,734 | 3,125,970 |
| 0.5 | 2 | 0.0416667 | 288 | 424 | 49,374 |

The bounds use Euclidean induced vector and multilinear operator norms.
`shore_bounds.rs` encloses \(Z,Z',Z'',Z'''\) with outward rational intervals,
then bounds the chain-rule derivatives of the specified operational field.
The third-derivative bound controls Hessian variation on the convex rectangle.
It does not certify derivatives of the maximum natural sensitivity, nor does
it include binary64 evaluator error. These are inputs for a later integrator
and horizon policy, not an already certified integration step size.

The exterior atlas evidence and analytic invariant remain independent of
\(\epsilon\). Modulating the floor does not rebuild that cache. Bounds and
operational jets must use the current floor, however; decreasing it sharply
increases conditioning demands. Unlike the older
[Poincare quartic construction](184-shore-floor-gluing.md), the response's
fourth reciprocal power vanishes quadratically here, so endpoint curvature is
positive rather than zero. The two quartic constructions regularize different rulers.

## Metric-only crossing experiment

The research ODE uses \(G=e^{2h}I\), with no force or potential:

\[
\dot c=v,\qquad
\dot v=-2(\nabla h\cdot v)v+|v|^2\nabla h-2h_t v.
\]

It runs along the real axis from \(-2.125\) to \(-1.875\) and in reverse.
Fixed-floor cases match initial kinetic energy \(E_0=1/2\); their Cartesian
initial velocities consequently differ. Independent scalar quadrature supplies
the expected travel duration \(T=\int_{-2.125}^{-1.875}K(x)\,dx\).
RK4 runs use 128, 256, 512, and 1,024 steps. Finest-run error maxima below
combine both directions and are rounded upward for display.

| \(\epsilon\) | Quadrature travel time | Endpoint error | Energy residual | Last-pair state difference |
| ---: | ---: | ---: | ---: | ---: |
| 0.125 | 0.5273894672 | \(2.61\times10^{-11}\) | \(1.85\times10^{-10}\) | \(2.48\times10^{-9}\) |
| 0.25 | 0.4777805732 | \(1.77\times10^{-12}\) | \(7.97\times10^{-12}\) | \(1.14\times10^{-10}\) |
| 0.5 | 0.3828067586 | \(9.31\times10^{-14}\) | \(2.40\times10^{-13}\) | \(4.57\times10^{-12}\) |

All six trajectories cross the endpoint. Raising the floor reduces the metric
length of this path at the matched energy. These are arbitrary ODE time units,
not seconds of playback or FPS. The result is not a crossing-probability claim.

The prescribed pulse uses duration \(T_p=0.5\), \(s=t/T_p\), and

\[
\epsilon(t)=0.125\exp\!\left(\log4\;256s^4(1-s)^4\right),
\quad 0\le s\le1,
\]

with constant 0.125 outside that interval. It reaches 0.5 at the midpoint and
has \(C^3\) joins. Correct and negative-control runs start at the same position
and velocity under the same initial metric. For
\(E=\tfrac12e^{2h}|v|^2\), the required work equation is

\[
\dot E=-2h_tE,\qquad
h_t=-\frac{\epsilon^3\dot\epsilon}{|Z|^2+\epsilon^4}.
\]

At 1,024 steps, the correct pulse ends at \(c\approx-1.587085456\), with
\(E\approx1.062719109\) and accumulated metric work \(0.562719109\).
Its maximum work-ledger residual is **\(7.4168\times10^{-11}\)**, and its
last-pair state difference is \(1.3106\times10^{-9}\).
Omitting \(-2h_t v\) produces a converged but inconsistent trajectory:
the residual remains **0.5819488545**, despite a last-pair difference of
\(1.2884\times10^{-10}\). A stationary endpoint state stays stationary through
the pulse. Modulation can exchange energy with existing motion; this model
does not create motion from rest.

Event timestamps use linear interpolation inside an RK4 step, so their error
is separate and generally second order. The report does not claim high-precision
crossing times, a certified integrator error, or adopted \(C^3\) presentation
interpolation. The pulse schedule's \(C^3\) joins do not establish those properties.

## Validation and reproduction

On the updated base, the full Rust library suite passes **225 tests**; all four
atlas examples build. The architecture and canonical-surface gates pass.
The field probe enforces quadrature-pair difference \(\le10^{-10}\), finest
endpoint and work-ledger errors \(\le10^{-7}\), and last-pair state difference
\(\le10^{-7}\). Its omitted-term control must retain residual \(\ge10^{-3}\).
These are numerical acceptance gates, not formal integration bounds.

From the repository root, regenerate the saved measurements and figure with:

```bash
cargo run --locked -p runtime_core --release --features experimental-sensitivity-atlas --example sensitivity_shore_domain_probe -- docs/research/342-sensitivity-atlas/round3
cargo run --locked -p runtime_core --release --features experimental-sensitivity-atlas,experimental-operational-field --example sensitivity_shore_field_probe -- docs/research/342-sensitivity-atlas/round3/field-report.json
.venv/bin/python docs/research/342-sensitivity-atlas/round3/plot_shore.py
```

The plot requires Matplotlib and NumPy. In the research workspace, plotting used
`PYTHONPATH=/opt/codex/runtimes/codex-primary-runtime/dependencies/python/lib/python3.12/site-packages`
with the project venv. Validation commands are:

```bash
cargo test --locked -p runtime_core --release --features experimental-sensitivity-atlas,experimental-operational-field --lib
cargo build --locked -p runtime_core --release --features experimental-sensitivity-atlas,experimental-operational-field --example sensitivity_atlas_probe --example sensitivity_atlas_refinement --example sensitivity_shore_domain_probe --example sensitivity_shore_field_probe
.venv/bin/python scripts/architecture_guardrail.py
.venv/bin/python scripts/canonical_surfaces_gate.py
```

The next integration decision is how this operational metric combines with the
signed Shore semantics, log-bowl potential, and time-varying energy ledger in a
complete Physics profile. Wider near-Shore coverage also needs adaptive tiles
and further evidence. The current results establish a local smooth candidate
and tested work accounting, while retaining explicit gaps in natural-sensitivity
coverage, perceptual validation, and complete-profile performance.
