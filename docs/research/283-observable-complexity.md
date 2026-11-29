# Observable complexity and laptop deployment

Research for [issue #283](https://github.com/rhythmatician/FractalSync/issues/283),
extending [draft PR #284](https://github.com/rhythmatician/FractalSync/pull/284).
The objective is to make rendering work depend on the detail that needs to be
resolved in the current view, while preserving authoritative choreography.
This is development-time exact mathematics; the integrated-graphics performance
targets are still unmeasured engineering goals.

This increment adds **167 explicit proved theorem/lemma declarations in
seventeen modules**, published in verified checkpoints. Counts include helper lemmas. The exact inventory lives in
[formal/README.md](../../formal/README.md).

## What has been checked

| Module | Result | Important premise or boundary |
| --- | --- | --- |
| `RecursiveVisibility` | A single conservative half-space test excludes every point of an infinite recursive subtree; ball certificates imply the perspective domain | The ball must enclose the actual geometry, including primitive thickness. Frustum exclusion does not prove occlusion. |
| `RecursiveVisibilityMotion` | A cached plane decision remains valid while a quantified geometry/camera/rotation budget fits its margin | The radius, plane norm and motion bounds must hold throughout any claimed reuse interval. |
| `RecursiveLocalProjection` | An explicit scalar radius threshold certifies a complete infinite subtree against its projected center | Camera center depth is positive; the certificate itself implies the required near-plane gap. |
| `AdaptiveLODCompleteness` | Sufficient integer work/fuel/capacity budgets make the existing scheduler emit only accepted nodes; this implies whole-frontier Hausdorff fidelity | A positive work potential must decrease at each unsuccessful acceptance test. Callback cost and GPU time are separate. |
| `DepthCertifiedLOD`, `GeometricWorkScaling` | The least natural tolerance depth constructs a sufficient scheduler budget, bounded by a power of inverse tolerance | This is a full-tree worst case, not a minimal adaptive frontier or an asserted Hausdorff dimension. |
| `ObservableTraversal` | At most `2L-R` inspections for a returned frontier of size `L` from `R` roots, when each expanded node has at least two children | Unary chains violate any output-cardinality-only work bound. The frontier includes retained/culling certificates, not only drawn geometry. |
| `ScreenCovering` | One actual point per occupied screen cell gives an internal cover; separated samples force a lower bound on every finite cover | Occupancy discovery is noncomputable in this construction. The screen metric is explicitly the coordinatewise maximum metric. |
| `RecursiveMotionLimit`, fixture | Actual first/second derivatives of infinite recursive geometry and geometric truncation bounds; nonconstant analytic fixture | Linear generator parts and address are fixed. Time-dependent rotations/scales and topology changes are not covered. |
| `TemporalLOD` | Actual first/second derivatives of matched geometric interpolation, plus position, velocity, acceleration and projected-error bounds | Coarse/fine points must correspond to the same reference point. This does not establish continuity of rasterized colors or visibility. |
| `TemporalLODHysteresis` | Noise-adjusted switch dwell time and finite-window count; actual reversals cannot accumulate in finite time | The true error signal must have the supplied Lipschitz bound and the hysteresis gap must exceed twice the noise. |
| `TemporalLODTransition` | A held quintic schedule is globally C², with explicit motion-error budgets and exact feasibility of sufficient speed/dwell constraints | Coarse/fine curves need continuous acceleration for a C² blend. Mismatch bounds must hold throughout the interval. |
| `RenderBudgetIndependence` | Arbitrary presentation interleavings preserve the entire canonical-tick state/output history and exact sample clock | The deterministic tick transition contains all authority, including policy memory and seeds. The renderer can read authority but returns only presentation state. |
| `RenderBudgetFeedback` | Compositional observation/policy/Physics error accumulates along actual trajectories; a concrete persistent bias produces unbounded drift | Small render-dependent observation error alone does not imply long-run choreography equivalence. |
| `OcclusionStability` | A strict depth gap preserves the winning layer; arbitrarily small labeled geometric errors can otherwise cause a fixed visible color jump | An idealized one-ray opaque renderer, with fixed per-layer material, explicitly separates geometric coverage from color fidelity. |
| `FilteredLOD` | Conserving total weight and material summaries controls actual additive filtered observations without a descendant-count factor | The weights are nonnegative and the observation/kernel is Lipschitz. Opaque visibility and nonlinear compositing are outside this model. |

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

### A directly testable local radius threshold

Using the subtree's own center improves the bound. Write `z=Z(c)>0`,
`m=||H(c)||`, and `r` for its radius. `RecursiveLocalProjection` proves the
centered screen-radius bound

\[
E(r)=\frac{|f|r(z+m)}{z(z-r)},\qquad 0\le r<z.
\]

For positive focal scale `f` and nonnegative tolerance `epsilon`, this
conservative bound satisfies `E(r)<=epsilon` exactly when

\[
r\le\frac{\epsilon z^2}{f(z+m)+\epsilon z}.
\]

The right side is strictly smaller than `z`, so a passing radius test also
supplies the positive-depth domain. The equivalence is for this conservative
bound, not a necessary test for the actual geometry's screen error.

`projected_recursive_subtree_tolerance` substitutes the inherited radius
`s^n B/(1-s)` and proves a two-sided Hausdorff certificate for the actual
infinite subtree against its projected prefix-center proxy. Completeness
constructs a real tail point for the reverse match; nonemptiness is not hidden.
The singleton proxy is a geometric representative, not a solid mesh or a
claim of preserved silhouettes and shading.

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

### Constructing the potential and quantifying tolerance scaling

`DepthCertifiedLOD` removes the need to supply an unexplained integer potential.
If children increase depth by one, each node has at most `b` children, and every
node at depth at least `N` is accepted, define

\[
W_b(0)=1,\qquad W_b(n+1)=1+bW_b(n),\qquad
w(node)=W_b(N-\operatorname{depth}(node)),
\]

where natural subtraction is truncated at zero. This is a proved decreasing
potential for every unaccepted node. Giving the actual scheduler fuel and
capacity at least `W_b(N-depth(root))` therefore suffices for acceptance.

For an error envelope `e(node)<=C r^{depth(node)}`, with `C>0`, `0<r<1`, and
positive tolerance `epsilon`, Lean constructs

\[
N=\left\lceil\log_r(\epsilon/C)\right\rceil_+.
\]

It proves the exact equivalence `N<=n` iff `C r^n<=epsilon`. Thus this is the
least natural depth for the scalar envelope, including `N=0` when the root
already meets it. The theorem then connects this computed cutoff to actual
scheduler acceptance, through the hierarchy's child-depth and branching facts.

For `b>=2` and `0<epsilon<=C`, `GeometricWorkScaling` proves

\[
W_b(N)<2b\left(\frac C\epsilon\right)^d,\qquad
d=\frac{\log b}{-\log r}>0.
\]

The integer rounding costs at most one branching factor. This makes the
tradeoff between contraction and requested tolerance explicit, independently
of any larger implicit depth. It is a worst-case budget. The exponent is a
branching/contraction exponent; without separation assumptions it is not
asserted to equal Hausdorff dimension or projected covering dimension.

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

## A precise geometric notion of observable complexity

`ScreenCovering` works in a bounded screen rectangle `[0,W] x [0,H]` with the
product maximum metric: distance at most `epsilon` means each screen coordinate
changes by at most `epsilon`. It is not the Euclidean metric.

Partition the screen by the exact indices
`(floor(x/epsilon), floor(y/epsilon))`. For `epsilon>0`, any two points in one
cell are less than `epsilon` apart in this metric. The closed upper edges are
included, and the finite index rectangle contains

\[
\left(\left\lfloor W/\epsilon\right\rfloor+1\right)
\left(\left\lfloor H/\epsilon\right\rfloor+1\right)
\]

cells. Choose one actual projected point from each occupied cell. The theorem
constructs a finite representative set contained in the original set, with
cardinality at most the number of occupied cells and two-sided Hausdorff error
at most `epsilon`. The reverse match is exact because representatives belong
to the source. The empty source set is handled without inventing a point.

Conversely, `M` projected samples with pairwise distances strictly greater than
`2epsilon` require at least `M` representatives in every finite `epsilon` cover.
Two such samples cannot share one representative by the triangle inequality.
The upper and lower bounds are combined in `screen_cover_card_sandwich`.

This establishes finite geometric information at a finite screen tolerance.
It does not establish cheap discovery of occupied cells. The construction uses
classical witness selection over an arbitrary set, and a recursive hierarchy
can have overlapping or poorly organized nodes. Connecting an efficiently
discovered frontier to these covering bounds requires further structural
assumptions. Neither point-set coverage nor framebuffer dimensions alone bound
overdraw, material detail, lighting or color error.

In particular, the traversal theorem and screen-cover theorem do not yet prove
that the scheduler discovers a frontier comparable in size to an optimal cover
or to the occupied-cell cover. The sufficient full-tree resource budget can be
much larger. There is no unconditional `O(pixels)` renderer guarantee here.

## Differentiating the actual infinite architecture

`RecursiveMotionLimit` closes the earlier infinite-derivative boundary for the
explicit subclass

\[
T_i(t,x)=A_i x+b_i(t),\qquad \|A_i\|\le s<1,
\]

with fixed linear maps `A_i` and a fixed address. Finite geometry is the literal
composition of these maps from seed zero. Its actual derivative is the same
recursive composition with `b_i'(t)` replacing `b_i(t)` and zero derivative seed.

If translation positions obey a bound `B(t)` at each time and velocities obey
one uniform-in-time bound `D`, the proof constructs the position and velocity
limits. The velocity prefixes converge uniformly, so Mathlib's theorem on
uniform derivative limits proves that the latter is the actual derivative of
the infinite geometry. A uniform second-derivative bound `F` repeats the argument
and gives the actual second derivative. In particular,

\[
\|X_N-X\|\le\frac{B(t)s^N}{1-s},\qquad
\|\dot X_N-\dot X\|\le\frac{Ds^N}{1-s},\qquad
\|\ddot X_N-\ddot X\|\le\frac{Fs^N}{1-s}.
\]

These are bounds on actual derivatives, not merely on a declared velocity
sequence. `infiniteAffineMotion` packages the limit and its certified jets as
a `MotionCurve`, so the matched-transition theorems can consume it directly.
Changing any fixed seed has the same limiting geometry. Position bounds may
depend on time; the derivative bounds used for uniform convergence do not.
Each bound is uniform across all generator indices, and the derivative witnesses
and bounds quantify over all real times. A bound known only at samples or only
on a finite performance interval does not directly discharge these premises.
Twice differentiability here does not by itself assert continuity of the second
derivative without additional translation regularity.

Time-dependent linear maps introduce additional product-rule terms and are
outside this theorem. It also does not establish topological safety, clearance,
or derivative bounds for a chosen production generator automatically.

### Nonconstant exact fixture

`RecursiveMotionLimitFixture` uses the one-dimensional generator
`T_t(x)=x/2+sin(t)`. Lean checks the operator norm `1/2`, translation position,
velocity and acceleration bounds all equal to one, and the literal infinite
motion

\[
X(t)=2\sin t,\quad \dot X(t)=2\cos t,\quad\ddot X(t)=-2\sin t.
\]

The velocity at `t=0` is exactly two. All three truncation errors are at most
`2(1/2)^N`. This discharges the analytic premises for a moving example; it is
not a visual richness or 3D performance benchmark. Its one-generator attractor
is a moving singleton, so it demonstrates the analytic mechanism rather than
geometric complexity.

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

### A concrete finite-duration schedule, including its joins

`TemporalLODTransition` constructs the actual held quintic

\[
a(u)=\begin{cases}
0,&u\le0,\\
6u^5-15u^4+10u^3,&0<u\le1,\\
1,&u>1.
\end{cases}
\]

Lean proves its first and second derivatives at both joins, continuity of the
second derivative, and global `ContDiff ℝ 2`. With `u=(t-start)/T`, `T>0`,

\[
0\le\alpha(t)\le1,\qquad
|\dot\alpha(t)|\le\frac{15}{8T},\qquad
|\ddot\alpha(t)|\le\frac{15}{T^2}.
\]

The speed constant `15/8` is attained at the midpoint; `15` is a conservative
acceleration constant. The blend agrees exactly with the coarse curve through
acceleration before the transition, and with the fine curve through acceleration
afterward. If both source curves have continuous acceleration, the complete
blend is globally C².

If the source velocity errors are at most `V`, the source acceleration errors
are at most `A`, their corresponding positions differ by at most `d`, and their
velocities differ by at most `dv`, the actual blended errors satisfy

\[
\|\dot z-\dot z_*\|\le V+\frac{15d}{8T},\qquad
\|\ddot z-\ddot z_*\|\le A+\frac{15d_v}{4T}+\frac{15d}{T^2}.
\]

To apply these throughout a transition, the mismatch bounds must hold throughout
that interval, not just when it starts. The proofs require matched points and
do not construct mesh correspondence, preserve topology, or establish collision
clearance through a nonconvex region.

### A checked occlusion obstruction

`OcclusionStability` defines an idealized one-ray renderer that returns the
material of the nearest of two positive-depth layers. If the true depth gap
exceeds the sum of the two depth-error allowances, the selected layer remains
unchanged. A uniform allowance `delta` gives the familiar sufficient gap `2delta`.

The counterexample has fixed, different per-layer material values and depths
`1` and `1+epsilon`. Swap the two depths. Each labeled layer moves exactly
`epsilon`, both scenes remain strictly in front of the camera and tie-free,
and their uncolored world point sets and projected point sets are identical.
The visible value nevertheless changes by one.

The proof also lets positive `epsilon` tend to zero. No uniform color-error
modulus tending to zero can follow from this labeled geometric error across
all positive-depth, tie-free scenes without a uniform separation condition.
Projected Hausdorff distance alone cannot provide such a color modulus at all:
it is exactly zero in the example. This does not contradict local stability
for a fixed scene with a positive depth gap. It makes the missing visibility
condition explicit instead of promoting geometric LOD fidelity into image fidelity.

### A positive result for filtered recursive detail

`FilteredLOD` defines the actual finite additive observation

\[
F=\sum_i w_i\,\phi(p_i),\qquad w_i\ge0,\qquad M=\sum_i w_i.
\]

If every `p_i` is within radius `r` of a representative `c` and `phi` is
`K`-Lipschitz, replacing the descendants with their conserved total weight at
`c` satisfies

\[
\|F-M\phi(c)\|\le MKr.
\]

For normalized weights `M=1`, the error is at most `Kr`, independent of the
number of represented samples. Preserving total weight is essential to this
statement. If each descendant instead contributes unit weight, `M` grows with
their count; the theorem does not make that cost disappear.

For a scalar spatial kernel `k` and vector material attributes `a_i`, preserve
the weighted attribute sum `S=Σ_i w_i a_i`. Lean proves

\[
\left\|\sum_i w_i k(p_i)a_i-k(c)S\right\|
\le Kr\sum_iw_i\|a_i\|.
\]

If the stored summary approximates `S` with error `e_S`, the bound acquires the
separate term `|k(c)|e_S`. This makes a useful procedural summary explicit:
conserved weight or weighted material, a representative, and a certified radius.
It is a theorem about an additive filtered field. It does not establish opaque
depth selection, alpha compositing, shadows, arbitrary material filtering, or
cheap construction and maintenance of those summaries.
Cross-level mass conservation and infinite-field summability need separate
contracts. A whole-image claim also needs the kernel constants to hold uniformly
over the queried pixels, or a suitable image-space norm.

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

The explicit transition can be connected to this state update. If `LT<=g`, an
actual opposite switch cannot occur before the transition finishes. For strictly
positive mismatch bound `d`, added-speed allowance `J`, and signal-rate bound `L`,
Lean proves

\[
\exists T>0:\quad\frac{15d}{8T}\le J\ \land\ LT\le g
\quad\Longleftrightarrow\quad
\frac{15}{8}dL\le Jg.
\]

This is exact feasibility for the proved sufficient quintic-speed and
hysteresis-dwell budgets. It contains no acceleration constraint, excludes the
zero cases from this particular equivalence, and does not claim optimality
over all interpolation schemes. The reversal theorem concerns the specified
binary state updates; arbitrary retargeting or transition restarts require
their own policy.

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

## A concrete prototype contract to test next

The results suggest the following prototype, without claiming that its
implementation or combined resource bound has already been verified.

| Component | Proposed use of the checked mathematics | Evidence still needed |
| --- | --- | --- |
| Authoritative update | Consume canonical sample-indexed inputs in Rust; include policy memory and random state in authority; present snapshots at independent quality levels | Trace comparison across quality schedules and actual runtime conformance |
| Recursive instance hierarchy | Store inherited transforms and generator-derived center/radius certificates; reuse the prior subtree-deformation and coordinate-frame results | A visually useful generator, bounded certificate update cost and conservative primitive thickness |
| View traversal | Reject entire subtrees by plane certificates; reuse cached tests only within their motion margin; accept detail using projected-radius tests | A queue/stack with measured operation costs, and evidence relating the discovered frontier to screen complexity |
| Smooth detail changes | Use matched curves, actual derivative tails, the held quintic, and compatible hysteresis thresholds | Point correspondence, estimator-rate/noise bounds and chosen visual/motion tolerances |
| Filtered distant detail | Preserve weight or weighted material summaries where an additive filtered observation is appropriate | Kernel regularity, summary construction and visual evaluation against the desired rendering model |
| Laptop execution | Benchmark procedural instancing and conventional rasterization, with adaptive resolution and reduced rendering expense | Measurements on the selected laptop; proofs alone do not choose an API or establish throughput |

The proposed research gate remains a visually rich prototype with stable
1080p30 output on integrated graphics, 1080p60 as a desired target, and at least
three hours of sustained operation. Report frame-time percentiles and worst
stalls, CPU/GPU timing, thermal behavior, memory pressure, audio latency and
authoritative trace agreement across rendering budgets. Output resolution and
adaptive internal resolution should be recorded separately. Ray marching needs
a comparative benchmark before becoming the default. These are experiment
requirements, not measurements obtained by this proof increment.

## Deployment boundary

These proofs do not select a rendering API, identify the actual performance
laptop, validate perceptual tolerances, establish a solid Romanesco construction,
or prove 1080p30/60 frame pacing. Mesh/instance counts, overdraw, shader cost,
shared-memory bandwidth, thermal throttling, audio latency and sustained
three-hour behavior require implementation evidence and actual measurements.
The current 2D runtime and training roadmap remain unchanged.

## Verification record

The complete increment passed `lake build --wfail` (2,976 jobs) in the unchanged
Lean 4.24.0 / pinned Mathlib environment. `lake env lean Audit.lean` passed for
5,304 project declarations, with transitive axioms exactly `propext`,
`Classical.choice`, and `Quot.sound`. All seventeen new modules are imported
by the umbrella. The package now contains 2,318 explicit theorem/lemma
declarations; the larger audit count also includes definitions and generated
helpers. No audit-allowlist or dependency-pin change was made.

Independent semantic reviews checked the theorem hypotheses and their stated
applications, including the nonunary frontier condition, maximum screen metric,
uniform derivative convergence, transition endpoints, mass dependence and
occlusion counterexample. `git diff --check` passed. These checks certify this
Lean increment and its documented mathematical scope, not runtime conformance
or hardware performance.
