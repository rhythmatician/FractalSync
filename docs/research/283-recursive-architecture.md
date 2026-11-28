# Recursive architecture and flight: mathematical research for #283

Status: development-time Lean research for the candidate architecture in
[issue #283](https://github.com/rhythmatician/FractalSync/issues/283). These
results do not select a generator or change the current FractalSync roadmap.

## Uniform recursion and finite geometry

Let `T i` be a family of maps on a complete metric space, all Lipschitz with
the same constant `s`, where `0 ≤ s < 1`. Fix a seed `x₀`, and assume every
generator moves that seed by at most `B`. For an infinite address `a`, define

\[
X_N(a)=T_{a_0}\circ\cdots\circ T_{a_{N-1}}(x_0).
\]

`RecursiveContraction.lean` proves that the prefix map is `s^N`-Lipschitz,
that successive prefixes satisfy `dist(X_N,X_{N+1}) ≤ B s^N`, and that
there is an actual limit `X(a)` with

\[
\operatorname{dist}(X_N(a),X(a))\le\frac{B s^N}{1-s}
\quad\text{for every }N.
\]

The limit is constructed using completeness; its existence is not an input
assumption. Neither finite branching nor compactness is needed for this
pointwise result. If the generators and displacement bound are uniform over
morphological parameters, the same constants work throughout that parameter
region. This gives a geometric depth certificate before a renderer exists.

`RecursiveFiniteGeometry.lean` identifies each prefix with an actual finite
word of generators. When the alphabet has `b` elements, `F_N` is finite and
has at most `b^N` distinct points. Coincident addresses may reduce this count.
Finite depth alone does not imply a finite point set for an infinite alphabet.

The set results now go further: the address-generated limit set is independent
of the seed, satisfies the actual fixed-set identity `F = ⋃ᵢ Tᵢ(F)`, lies in
the seed ball of radius `B/(1-s)`, and obeys

\[
d_H(F,F_N)\le\frac{B s^N}{1-s}\longrightarrow0.
\]

The proof first constructs point matches in both directions and a finite
extended Hausdorff-distance bound. This avoids relying on the real-valued
Hausdorff distance's convention at infinite distance. Thickening both sets by
the same offset set `K` preserves the same bound. A fixed-radius closed ball
is one useful choice; arbitrary depth-dependent tubes or meshing rules need
additional approximation evidence.

## Parameter changes

If `T` is uniformly `s`-contractive and a comparison family `U` preserves a
region `S`, it suffices to bound `dist(T_i(x), U_i(x)) ≤ δ` for `x ∈ S`.
`RecursiveParameterStability.lean` derives the depth-independent bound
`δ/(1-s)` for matching finite addresses and their actual limits. The region
restriction matters: changing a rotation need not have bounded displacement
on the whole unbounded ambient space.

For generators whose parameter displacement is bounded by `L dist(p,q)` on
that invariant region, the actual matching-address map is Lipschitz with
constant `L/(1-s)`. The whole family has the corresponding Hausdorff bound.
Thus a time-Lipschitz morphology control supplies a geometric motion bound.
The denominator also exposes deterioration near the noncontractive limit
`s = 1`; uniform smooth control should not be inferred there.

## Hereditary and temporal clearance

For a root ball `B(c,r)`, the check

\[
s_i r+\operatorname{dist}(T_i(c),c)\le r
\]

proves that every generator preserves the ball. Every finite recursive word,
and the closure of all recursive seed images, remains enclosed. Separation
`dist(c,q) ≥ r+R+m` then proves clearance `R+m` from the camera for every
descendant. Seed bounds must include primitive thickness.

The swept envelope is the actual union of closed camera balls over the
planned times. A positive clearance margin proves disjointness from this
union. For Lipschitz subtree-center and camera motion with speed bounds
`V_c` and `V_q`, checking both ends of a time cell of width `Δt` with the
extra buffer `(V_c+V_q)Δt/2` certifies clearance at every intermediate time.
Subtree and camera radii must be valid throughout the cell.

## Constructive opening and shape preservation

Let a subtree be enclosed by `B(q+d u,r)`, where the camera is at `q`, `d ≥ 0`,
and `u` is a unit vector. To provide camera radius `R` and margin `m`, set

\[
a=\max(0,r+R+m-d)
\]

and translate the whole subtree by `a u`. Every enclosed point then has the
required clearance. Its displacement is exactly `a`. A nonnegative budget
`B_move` permits this construction exactly when

\[
r+R+m\le d+B_{\mathrm{move}}.
\]

Among translations satisfying this **bounding-ball separation certificate**,
the shift is minimal. It need not be minimal for sparse true geometry inside
the ball. Conjugating the recursive generators by the translation moves
every descendant by the same amount, preserves their contraction constants,
and preserves all pairwise distances, even between different depths.

This opens one certified subtree relative to the camera. It does not guarantee
clearance from other moved subtrees, preserve a connected junction to an
unmoved parent, or establish that a desired opening fits a global control
budget. Those constraints require their own certificates.

## Projection and rebasing

The pinhole model is `π_f(u,z)=(f/z)u`, with transverse coordinates `u` in a
real normed space. Taking a two-dimensional Euclidean transverse space gives
an ordinary 3D camera. Simultaneously scaling camera-relative coordinates
and depth preserves projection, and common scene/camera translations cancel.

For `z,w ≥ d>0` and `‖v‖ ≤ M`, Lean proves

\[
\|\pi_f(u,z)-\pi_f(v,w)\|
\le |f|\left(\frac{\|u-v\|}{d}
+\frac{M|z-w|}{d^2}\right).
\]

It also constructs arbitrarily large projection amplification when only
positive depth is assumed. A geometric recursion bound therefore needs a
uniform near plane to become a screen-space bound. Visibility and occlusion
remain separate from this point-correspondence estimate.

`RecursiveRendering.lean` transfers the two-sided matches between the actual
recursive sets through the actual camera projection. If both sets remain
within a common transverse bound `M` and beyond a common near plane `d`,
their projected Hausdorff distance is bounded by

\[
d_H(\pi_f F,\pi_f F_N)
\le\left(\frac{|f|}{d}+\frac{|f|M}{d^2}\right)
\frac{B s^N}{1-s}.
\]

The coordinate maps have operator norm at most one. Uniform camera bounds
over the approximations give actual convergence of this projected Hausdorff
distance to zero. This does not assert image, shading or occlusion convergence.

The actual projected derivative is checked as

\[
\dot\pi_f=\frac fz\dot u-\frac{f\dot z}{z^2}u.
\]

For a time-varying scale `s(t)`, rebased velocity contains the additional term
`s' x`. The proof retains that term and derives its exact cancellation from
the projected derivative. The transverse `v/d` proxy has the same covariance
when the transverse projection annihilates the viewing ray. Camera rotation
is outside this identity.

For the candidate squared flight speed `‖v‖²/(D²+ε²)`, exact scale covariance
requires scaling `ε` with the world. Keeping `ε` fixed introduces the proved
defect

\[
\frac{\|v\|^2\epsilon^2(s^2-1)}
{(s^2D^2+\epsilon^2)(D^2+\epsilon^2)}.
\]

With nonzero velocity and regularizer, equality holds exactly when `s²=1`.
For a positive world scale, this means `s=1`. The regularizer is therefore
part of the rebasing contract, not an irrelevant numerical constant.

## Three-dimensional heading and phase

`RecursiveFlightGesture.lean` proves that no real linear map `J` on an
odd-dimensional space satisfies `J² = -I`. Taking determinants would require
a real square to equal `-1`. Thus the existing surface quarter-turn cannot
act on all three flight directions in the same way.

A selected unit heading `n` supplies an actual two-dimensional perpendicular
plane. On that plane, `J(v) = n × v` has square `-I`, preserves Euclidean
squared length, and remains perpendicular to `n`; it annihilates the axial
direction. The full Rodrigues map

\[
v\mapsto a v+b(n\times v)+(1-a)(n\cdot v)n,
\qquad a^2+b^2=1,
\]

preserves both Euclidean squared speed and the axial component. This supplies
a precise selected-plane extension of phase control. It does not choose a
global heading/frame transport law or rule out musical phase in 3D.

## Bounded-work frontier scheduling

`RecursiveLOD.lean` defines an executable mathematical scheduler with two
independent limits: an inspection budget `Q` and live-frontier capacity `K`.
It inspects a pending node, retains it if accepted, otherwise expands it only
if the children fit within capacity. A failed expansion retains the parent;
fuel exhaustion emits the remaining pending frontier.

If the starting frontier fits and each node has at most `b` children, the
actual program satisfies

\[
N_{\mathrm{inspect}}\le Q,\qquad
N_{\mathrm{expand}}\le Q,\qquad
N_{\mathrm{children}}\le bQ,\qquad
|\mathrm{frontier}|\le K.
\]

It also checks the exact accounting identity
`final_size + expansions = initial_size + generated_children`. If each child
family covers its parent's semantic geometry, the output covers exactly the
same geometry, including every budget-stop branch.

This distinction is essential: semantic coverage is preserved by retaining
coarse representatives; a requested error tolerance need not be met when a
budget stops refinement. These counts do not bound callback evaluation cost,
list traversal, draw overdraw, driver scheduling, or GPU wall-clock time.
An implementation must assign costs to those operations and retain coarse
fallback assets; a count of accepted mesh instances alone is insufficient.

`RecursiveLODCertificates.lean` makes both boundaries explicit. If **every**
output node passes a two-sided geometric approximation test with error `e`,
the union of rendered node geometry has Hausdorff error at most `e` relative
to the original semantic geometry. There is no assumed automatic acceptance:
an over-capacity root split remains rejected no matter how much inspection
fuel is supplied.

For explicit operation costs `c_inspect`, `c_child`, and `c_output`, the actual
scheduler's accounting gives

\[
C\le(c_{\mathrm{inspect}}+b c_{\mathrm{child}})Q+c_{\mathrm{output}}K.
\]

The inspection unit must cover predicate evaluation, child lookup, the
capacity test and other inspection work, including rejected expansions.
It may itself depend on `K` and `b`. Assigning correct implementation costs
and translating them into wall-clock measurements remains separate work.

## Checked scope at the fourth checkpoint

| Module | Exact checked content |
| --- | --- |
| `RecursiveContraction` | Address convergence; two-sided and Hausdorff truncation; seed independence; root-ball enclosure; fixed-set identity; common-offset solid approximation |
| `RecursiveFiniteGeometry` | Finite-word representation; finiteness under a finite alphabet; cardinality at most `b^N` |
| `RecursiveParameterStability` | Invariant-prefix membership; finite and limiting parameter perturbations; parameter-Lipschitz address maps; whole-family Hausdorff stability |
| `RecursiveClearance` | Recursive enclosure and clearance; actual swept-envelope containment/disjointness; movement inflation; between-sample temporal clearance |
| `ClearanceDeformation` | Minimal rigid opening for the ball certificate; exact budget feasibility; generator conjugation and shape preservation |
| `RecursiveFlightProjection` | Projection error and actual derivative; near-plane counterexample; moving rebases; flow/metric covariance; fixed-epsilon defect; world-error adapter |
| `RecursiveRendering` | Actual projected-set Hausdorff bound from the recursive tail and convergence under uniform camera bounds |
| `RecursiveFlightGesture` | Odd-dimensional obstruction; actual heading plane and quarter-turn; full Rodrigues speed and axial-component preservation |
| `RecursiveLOD` | Literal scheduler; coverage preservation; exact accounting; bounded capacity, inspections, expansions and child production |
| `RecursiveLODCertificates` | Whole-frontier fidelity under actual acceptance; operation-cost bound; insufficient-capacity obstruction |

Smooth opening, recursion-level derivative budgets, moving-clearance control,
and the binary generator's structural and metric specialization are being
developed separately. These checkpoints do not certify a particular generator's
passage connectivity, rendered appearance, or frame time.

## Verification boundary

The package pins Lean 4.24.0 and Mathlib
`f897ebcf72cd16f89ab4577d0c826cd14afaafc7`. Accepted modules are imported by
`formal/FractalSync.lean`; `formal/Audit.lean` rejects `sorryAx`, custom axioms,
and native-evaluation axioms. Statements concern mathematical metric spaces
and exact real numbers. Floating-point and renderer correspondence remain
separate evidence obligations.
