# Observable complexity and laptop deployment

Research for [issue #283](https://github.com/rhythmatician/FractalSync/issues/283),
extending [draft PR #284](https://github.com/rhythmatician/FractalSync/pull/284).
The objective is to make rendering work depend on the detail that needs to be
resolved in the current view, while preserving authoritative choreography.
This is development-time exact mathematics; the integrated-graphics performance
targets are still unmeasured engineering goals.

This increment adds **68 explicit proved theorem/lemma declarations in
eight modules**, published in verified checkpoints. Counts include helper lemmas. The exact inventory lives in
[formal/README.md](../../formal/README.md).

## What has been checked

| Module | Result | Important premise or boundary |
| --- | --- | --- |
| `RecursiveVisibility` | A single conservative half-space test excludes every point of an infinite recursive subtree; ball certificates imply the perspective domain | The ball must enclose the actual geometry, including primitive thickness. Frustum exclusion does not prove occlusion. |
| `RecursiveVisibilityMotion` | A cached plane decision remains valid while a quantified geometry/camera/rotation budget fits its margin | The radius, plane norm and motion bounds must hold throughout any claimed reuse interval. |
| `AdaptiveLODCompleteness` | Sufficient integer work/fuel/capacity budgets make the existing scheduler emit only accepted nodes; this implies whole-frontier Hausdorff fidelity | A positive work potential must decrease at each unsuccessful acceptance test. Callback cost and GPU time are separate. |
| `ObservableTraversal` | At most `2L-R` inspections for a returned frontier of size `L` from `R` roots, when each expanded node has at least two children | Unary chains violate any output-cardinality-only work bound. The frontier includes retained/culling certificates, not only drawn geometry. |
| `TemporalLOD` | Actual first/second derivatives of matched geometric interpolation, plus position, velocity, acceleration and projected-error bounds | Coarse/fine points must correspond to the same reference point. This does not establish continuity of rasterized colors or visibility. |
| `TemporalLODHysteresis` | Noise-adjusted switch dwell time and finite-window count; actual reversals cannot accumulate in finite time | The true error signal must have the supplied Lipschitz bound and the hysteresis gap must exceed twice the noise. |
| `RenderBudgetIndependence` | Arbitrary presentation interleavings preserve the entire canonical-tick state/output history and exact sample clock | The deterministic tick transition contains all authority, including policy memory and seeds. The renderer can read authority but returns only presentation state. |
| `RenderBudgetFeedback` | Compositional observation/policy/Physics error accumulates along actual trajectories; a concrete persistent bias produces unbounded drift | Small render-dependent observation error alone does not imply long-run choreography equivalence. |

## Conservative visibility from the recursive generator

For a common contraction bound `0 <= s < 1`, seed `x0`, and generator seed
displacement at most `B`, the prior proof encloses the infinite set in the ball
of radius `B/(1-s)` about `x0`. A prefix of length `n` therefore encloses its
entire infinite subtree in

\[
\overline B\left(T_{a_0}\circ\cdots\circ T_{a_{n-1}}(x_0),
                 s^n\frac{B}{1-s}\right).
\]

`prefix_recursiveLimitSet_subset_closedBall` derives this statement from the
actual recursive maps. It does not require generating the descendants.

Represent a view volume as inward closed half-spaces `threshold_j <= L_j(x)`.
For a ball with center `c` and radius `r`, the one-plane test

\[
L_j(c)+\|L_j\|r<\mathrm{threshold}_j
\]

proves the entire ball, and any certified subtree inside it, disjoint from the
view volume. Strict separation matters because the view half-spaces are closed.
The result applies to arbitrary bounded linear plane functionals; normalized
frustum planes are a specialization.

For contractive camera coordinate maps `H` and `Z` acting on camera-relative
positions, a common ball enclosing both
reference and approximation supplies

\[
\delta=Z(c)-r>0,\qquad M=\|H(c)\|+r.
\]

If both directions of the geometric matching have error at most `eta`, their
projected sets have Hausdorff error at most

\[
\left(\frac{|f|}{\delta}+\frac{|f|M}{\delta^2}\right)\eta.
\]

The positive near-plane certificate is derived from `r < Z(c)`, rather than
assumed separately for every generated point. Approaching the near plane makes
the bound deteriorate; bounded branching and contraction do not remove this
camera-domain condition. These are geometric projected-set statements, not a
bound on pixel color, shading, visibility changes or antialiasing error.

### Reusing a visibility decision over time

`RecursiveVisibilityMotion` includes changing camera position and orientation.
Let `Vc` and `Vq` bound subtree-center and camera speeds, `W` bound the view-plane
normal's rate in operator norm, and `U` bound its offset rate. Suppose the plane
norm is at most `K`, the subtree stays within a radius `r`, and its sampled
camera-relative center has norm at most `R`. The cached plane test stays valid
for times within `Delta t` of the sample if its separation margin exceeds

\[
\bigl[K(V_c+V_q)+WR+U\bigr]\Delta t.
\]

The `WR` term charges camera rotation at the relevant distance. Omitting it
would make a cached cull unsafe during a fast camera turn. The final theorem
combines this margin with generator-level ball invariance to exclude every
recursive descendant at a queried time. To reuse it over an interval, all
enclosure and norm premises must hold uniformly on that interval.

## When bounded refinement actually meets the tolerance

The existing scheduler retains a parent whenever it runs out of fuel or cannot
afford a split. That preserves semantic coverage but does not establish the
requested approximation tolerance.

Assign each pending node a positive integer potential `w(node)`. Require that
an unaccepted node satisfies

\[
1+\sum_{c\in\mathrm{children}(node)}w(c)\le w(node).
\]

For pending nodes `P` and already accepted emitted nodes `E`, it suffices that

\[
\mathrm{fuel}\ge\sum_{p\in P}w(p),\qquad
\mathrm{capacity}\ge |E|+\sum_{p\in P}w(p).
\]

`schedule_complete_of_work` proves this for the actual executable scheduler.
Each inspection spends at least one unit of potential, and the same potential
dominates the number of live references. Consequently no required split is
capacity-blocked and no unaccepted pending node survives fuel exhaustion.

`schedule_hausdorff_of_work` composes that acceptance proof with the existing
local approximation contracts and exact child coverage. It proves that the
whole returned geometry meets tolerance without assuming the final frontier
has already passed an acceptance test. This is a sufficient bound. A useful
renderer still needs a cheap way to estimate its potential or a more economical
resource certificate.

### What can actually be bounded by the active frontier

`ObservableTraversal` uses the exact scheduler accounting identity. With `R`
initial roots, `L` final frontier references, `E` expansions, `G` generated child
references and `I` inspections, it proves

\[
E+R\le L,\qquad I+R\le2L,\qquad G+2R\le2L,
\]

provided every expanded node has at least two children. A single root gives
`I <= 2L-1`, independent of the world's implicit depth. For supplied operation
costs `c_inspect`, `c_child` and `c_output`, the charged cost is at most
`(2 c_inspect + 2 c_child + c_output)L`.

This counts logical inspections and generated references. The literal scheduler
uses list length and append operations, so constant-cost inspection is not an
unconditional implementation claim. A production queue/stack needs its own
representation/cost evidence. Likewise, culled/retained nodes still count as
frontier references; this is not a bound solely by the number of drawn objects.

The unary-chain counterexample is exact: with `children(n)=[n+1]`, capacity one
and no accepted node, the final frontier always has one entry but `fuel` nodes
are inspected and expanded. Every proposed output-only bound can be exceeded.
A useful hierarchy must either retain branching in this accounting, compress
unary paths, or charge their depth separately.

## LOD transitions have a calculable motion cost

For corresponding coarse and fine points `x(t)` and `y(t)`, use

\[
z(t)=(1-\alpha(t))x(t)+\alpha(t)y(t),\qquad 0\le\alpha\le1.
\]

The checked actual derivatives are

\[
\dot z=(1-\alpha)\dot x+\alpha\dot y+\dot\alpha(y-x),
\]

\[
\ddot z=(1-\alpha)\ddot x+\alpha\ddot y
       +2\dot\alpha(\dot y-\dot x)+\ddot\alpha(y-x).
\]

The module constructs a `MotionCurve` carrying these derivatives. If both
endpoint representations approximate the same reference point, the position
error stays within their convexly weighted error budget. The additional
velocity is bounded by `|alpha'|` times their position mismatch; acceleration
also depends on the velocity mismatch and `|alpha''|`.

A transition can therefore preserve a small position error while producing
noticeable artificial motion if it happens too quickly. Positive endpoint
camera depths imply positive blend depth, and the same projected-error bound
applies throughout the transition. The actual optical derivative is also
checked. Mesh connectivity, silhouette changes, shadows, material filtering
and occlusion need separate treatment.

### Hysteresis with noise and finite-time switch counts

The checked two-state rule refines at error `high` and coarsens at error `low`.
Between the thresholds it keeps the previous state. If the true error signal
is `L`-Lipschitz and each measured value has error at most `eta`, successive
opposite switches must satisfy

\[
\mathrm{high}-\mathrm{low}-2\eta\le L\,\Delta t.
\]

For `L>0` and a positive noise-adjusted gap `g=high-low-2eta`, the dwell time is
at least `g/L`. A window of duration `T` contains at most `1+LT/g` switch events
in the real-valued upper-bound sense; `n+1` switches have `n` intervals. The
formal trace theorem composes the actual state updates and proves that an
infinite sequence of reversals cannot accumulate in finite time. The proof
also handles `L=0` without dividing by zero. It supplies no empirical bound
on a renderer's measured error signal.

## Rendering cannot alter authority in the checked execution model

The formal execution has two event types: canonical input ticks and
presentation requests. A tick updates a complete deterministic authority and
emits authoritative outputs. A presentation request can read authority and
arbitrarily update renderer-owned state, including quality, caches,
interpolation history and measured frame times.

`run_erasure` proves that erasing all presentation events leaves exactly the
same canonical-tick execution and complete ordered state/output ledger.
`run_noninterference` permits different renderer implementations, request types,
presentation states and interleavings. Equal initial authority and ordered
canonical inputs imply equal authoritative histories.

The module also checks batching, causal history prefixes, insertion/removal of
arbitrary presentation bursts, authority-derived observations, and an exact
integer sample clock with possibly variable per-input increments. A concrete
observation -> stateful policy -> world-update assembly keeps policy memory
inside authority. Seeds must be included there if subsequent ticks depend on
them. The history is a proof ledger, not a live-memory requirement.

This specification rules out render-derived observations feeding the policy
unless separately proved presentation-independent. It does not show that the
Rust/browser implementation follows the specification, that no canonical ticks
are dropped in practice, or that a resource-constrained machine meets deadlines.

### Why approximate observation independence needs a stability contract

`RenderBudgetFeedback` models an alternative in which render-dependent
measurements enter the policy. If state-to-next-state sensitivity is `A`,
action-to-next-state sensitivity `B`, policy sensitivity `P`, observation
state-sensitivity `O`, and same-state render-induced observation error `epsilon`,
the actual composed update has

\[
K=A+BPO,\qquad\delta=BP\epsilon.
\]

For the actual recursively defined trajectories under two budget sequences,

\[
d_n\le K^n d_0+\delta\sum_{j=0}^{n-1}K^j.
\]

No contractivity is silently assumed. At `K=1`, the error can grow as
`d0+n delta`; with a common initial state and `0<=K<1`, the uniform bound is
`delta/(1-K)`. The explicit additive-bias system attains `n|bias|` exactly and
exceeds every finite tolerance for any nonzero persistent bias. These are
conditional sensitivity theorems, not measured constants for a learned VJ.
They explain why making observations merely similar across quality tiers is
weaker than constructing authority independent of those tiers.

## Relation to established rendering work

View-frustum and screen-space refinement, incremental coarsening, and geometric
transitions are established techniques. Hugues Hoppe's
[view-dependent progressive-mesh work](https://hhoppe.com/proj/vdrpm/)
provides a primary reference; its [published erratum](https://hhoppe.com/vdrpm.errata.html)
corrects two trigonometric expressions in the screen-space discussion. The
present proofs derive their own pinhole estimates and do not copy those formulas.
The contribution here is the checked connection to FractalSync's recursive
generator, authoritative tick semantics and quantitative transition contracts.
No mathematical novelty claim is made.

## Deployment boundary

These proofs do not select a rendering API, identify the actual performance
laptop, validate perceptual tolerances, establish a solid Romanesco construction,
or prove 1080p30/60 frame pacing. Mesh/instance counts, overdraw, shader cost,
shared-memory bandwidth, thermal throttling, audio latency and sustained
three-hour behavior require implementation evidence and actual measurements.
The current 2D runtime and training roadmap remain unchanged.
