# Recursive architecture and flight: mathematical research for #283

Follow-up: [observable complexity and laptop deployment](283-observable-complexity.md)
extends these results with certified visibility, sufficient refinement resources,
temporal LOD, rendering noninterference and actual infinite-address derivatives
for fixed linear generators with moving translations. The counts and scope below
describe the original #284 increment.

Status: development-time Lean research for the candidate architecture in
[issue #283](https://github.com/rhythmatician/FractalSync/issues/283). These
results do not select a generator or change the current FractalSync roadmap.

This increment adds **250 explicit proved theorem/lemma declarations across
28 modules**. Counts include helper lemmas, not independent research results.
The [formal inventory](../../formal/README.md) records the exact module counts.

## What the seven research directions now have

| Issue direction | Checked result | Remaining boundary |
| --- | --- | --- |
| Hereditary clearance | Generator-level ball certificates imply all-descendant enclosure, swept-envelope exclusion and continuous-time finite-address clearance | Primitive bounds and actual generator/camera motion evidence must be supplied |
| Clearance-preserving deformation | Minimal rigid ball opening, smooth opening costs, local control feasibility, coherent ambient inverse and explicit localized yielding | Topology changes, global actuator limits and discrete control execution need separate work |
| Contractivity and truncation | Constructed address limits, fixed-set identity, Hausdorff tail, finite-alphabet cardinality, common solid offsets and projected convergence | Actual meshing/thickening rules and near-plane domain must meet the contract |
| Scale invariance | Perspective and relative-flow covariance, full similarity-frame observation continuity and the required regularizer scaling | Neighboring assets, clipping and finite-precision root transitions are not implemented |
| Motion across recursion | Actual finite-word first/second derivatives, depth-independent motion bounds and derived between-sample clearance | No derivative of an infinite recursive limit is inferred |
| Bounded-work LOD | Executable frontier scheduler, exact semantic preservation, acceptance-conditioned fidelity and explicit abstract cost | Capacity may prevent tolerance acceptance; GPU frame time requires measurements |
| Structural maps and gestures | Exact binary connectedness locus, derived uniform-address metric, metric boundary barrier and precise 3D quarter-turn obstruction/heading-plane construction | Solid passage topology, a specific Romanesco design and perceptual validity remain open |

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
`δ/(1-s)` for matching finite addresses. The limiting comparison assumes that
both address limits exist; closeness and invariance of `U` alone do not
construct its limit. The region restriction matters: changing a rotation
need not have bounded displacement on the whole unbounded ambient space.

For a uniformly contractive parameter family whose generator displacement is
bounded by `L dist(p,q)` on that invariant region, the constructed actual
matching-address map is Lipschitz with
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

### Smooth opening with an explicit cost

For gap `g = r+R+m-d`, replace the nonsmooth positive part by

\[
a_\epsilon(g)=\frac{g+\sqrt{g^2+\epsilon^2}}2,\qquad\epsilon>0.
\]

`SmoothClearanceOpening.lean` proves

\[
\max(0,g)\le a_\epsilon(g)\le\max(0,g)+\epsilon/2,
\qquad 0\le a_\epsilon'(g)\le1,
\qquad 0\le a_\epsilon''(g)\le\frac1{2\epsilon}.
\]

It composes the actual derivatives with a time-varying gap and proves the
clearance of the translated subtree enclosure. For a fixed unit opening
axis, the translation speed is at most `|g'|`, and its acceleration is at most
`|g''|+(g')²/(2ε)`. Reserving `ε/2` beyond the minimal rigid shift suffices for
the displacement budget. Smaller smoothing width reduces excess displacement
but increases the worst-case acceleration bound. Moving opening axes require
their own derivative terms.

### Globally coherent flexible deformation

`GlobalDeformation.lean` constructs the ambient map `φ(x)=x+u(x)` for a
displacement field with Lipschitz constant `L_u<1`. On a complete normed
additive space this is an actual homeomorphism, with inverse obtained from
the contraction `x↦y−u(x)`. The inverse iteration has an explicit geometric
error bound. Pairwise distances satisfy

\[
(1-L_u)d(x,y)\le d(\phi x,\phi y)\le(1+L_u)d(x,y).
\]

Applying the same field to every subtree preserves nonintersection. Original
clearance `R` transfers to clearance `(1−L_u)R` between the transformed solid
and transformed camera. If `u(q)=0`, this is a certificate relative to the
unchanged camera location `q`.

The transformed free space is exactly the image of the original complement;
existence of a route between corresponding free-space points is equivalent
before and after deformation. A coherent deformation of this kind can widen
an existing route but cannot create a topologically new connection. Tearing,
carving or another topology-changing rule would require separate treatment.

Conjugating every generator by `φ` transforms each finite recursive word
exactly. In the ordinary ambient norm, its Lipschitz bound becomes

\[
s\frac{1+L_u}{1-L_u}.
\]

Thus `s(1+L_u)<1−L_u` is a sufficient condition to retain uniform contraction
after flexible deformation. This separates global topological safety from
the stronger ordinary-norm contraction budget.

`LocalizedDeformation.lean` supplies an explicit spatial construction. For
gain `κ>0`, core radius `r_core` and shift `w`, define

\[
\chi(x)=\max\!\left(0,\min\!\left(1,
1-\kappa(d(x,c)-r_{\mathrm{core}})\right)\right),
\qquad \phi(x)=x+\chi(x)w.
\]

The cutoff is `κ`-Lipschitz and lies in `[0,1]`. The core ball translates
rigidly, points outside radius `r_core+1/κ` stay fixed, and no point moves
more than `‖w‖`. If `κ‖w‖<1`, Lean constructs the full ambient homeomorphism
with all these properties. The translation must therefore be shorter than
the transition width. The cutoff has corners at its transition boundaries;
it is Lipschitz, not asserted to be spatially differentiable there.

The fixed-camera limitation is also proved explicitly: if `χ(q)=0`, then
`q∈φ(W)` exactly when `q∈W`. This construction cannot rescue a fixed camera
that already lies inside the solid. Anticipatory yielding and carving through
a sealed wall require different mathematical contracts.

## Actual motion through recursive generations

`RecursiveMotionBounds.lean` transports a seed curve through literal finite
compositions of affine generators `T_i(t,x)=A_i(t)x+b_i(t)`. Each generator
carries its actual first and second derivatives. The proof identifies the
carried jets with the actual derivatives of the composed geometry, including
the two mixed terms `A_i' x'` in acceleration.

Suppose throughout the interval the operator/translation bounds are

\[
\|A_i\|\le s<1,\quad\|A_i'\|\le L,\quad\|A_i''\|\le M,
\quad\|b_i\|\le B,\quad\|b_i'\|\le D,\quad\|b_i''\|\le F.
\]

Choose a position radius `R_tree` with `s R_tree+B≤R_tree`. Then every finite
word, at every depth, preserves the budgets

\[
V=\frac{L R_{\mathrm{tree}}+D}{1-s},\qquad
A=\frac{M R_{\mathrm{tree}}+2LV+F}{1-s},
\]

provided the seed's position/velocity/acceleration lie in those budgets.
A separate static-seed theorem discharges both seed derivative conditions
from the nonnegative generator bounds. These are actual finite-recursion
derivatives, not just a formal scalar recurrence. Differentiating an infinite
address limit requires a further convergence argument and is not claimed.

`RecursiveMotionClearance.lean` connects these derivatives to sampled safety.
The mean-value estimate derives displacement `≤V|t−t_sample|` from actual
velocity bounds. Sampled generator-center inequalities derive the enclosure
for every finite recursive word. Adding `(V+V_camera)Δt` to the sampled
ball-separation requirement then certifies every time within `Δt` of that
sample. The final theorem assumes neither an all-word enclosure nor an
all-word velocity bound; it derives both from the generator assumptions.
Using uniform premises for every seed point extends the certificate to a
bounded seed primitive. Its thickness still belongs in the seed bounds.

## Moving-clearance control and feasibility

`MovingClearanceBarrier.lean` applies the actual Fréchet derivative of the
joint clearance field `D(x,p)` to differentiable camera and morphology paths:

\[
\dot D=D'_{(x,p)}(\dot x,0)+D'_{(x,p)}(0,\dot p).
\]

If the scalar clearance path is continuous on `[a,b]`, differentiable in
its interior, and satisfies `D'≥−k(D−R)`, then

\[
D(t)-R\ge e^{-k(t-a)}(D(a)-R).
\]

An initially nonnegative clearance margin therefore remains nonnegative.
The proof uses the integrating factor and actual derivatives. The hypothesis
does not hold automatically at nondifferentiable signed-distance locations.

At a fixed configuration, represent the morphology differential by a vector
`g` in a chosen real inner product. `ClearanceControl.lean` constructs

\[
u_* = \frac{\max(0,b_{\mathrm{rate}})}{\|g\|^2}g,
\qquad
\|u_*\|=\frac{\max(0,b_{\mathrm{rate}})}{\|g\|}
\quad(g\ne0),
\]

and proves it has minimum norm among all corrections satisfying
`g·u≥b_rate`. Applied to a proposed velocity `w`, the same construction with
`b_rate = target−g·w` makes the smallest possible velocity change.
For any nonnegative correction budget `B_control`, feasibility is exactly

\[
\exists u:\ \|u\|\le B_{\mathrm{control}},\quad g\cdot u\ge b_{\mathrm{rate}}
\quad\Longleftrightarrow\quad
b_{\mathrm{rate}}\le B_{\mathrm{control}}\|g\|.
\]

This includes the zero-gradient obstruction: positive required rate cannot
be obtained when `g=0`. A final theorem inserts the constructed command into
the actual joint clearance derivative and proves interval clearance for a
trajectory obeying that command. It assumes such a differentiable trajectory
and a nonzero gradient where the formula is used; it does not prove global
actuator feasibility, ODE existence or discrete-integrator safety.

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

`RecursiveCameraFrames.lean` handles complete similarity frame changes,
including rotation: `x↦sQx+b`, where `Q` is a linear isometry and `s≠0`.
The camera location undergoes the same map, and its coordinate maps follow
`Q⁻¹`. The map is invertible, distances scale by `|s|`, and actual projected
points are unchanged. Positive scale preserves the physical depth sign.

Because this is an exact pointwise identity, even a discontinuous selection
of root frames preserves continuity and actual derivatives of an underlying
continuous/differentiable observation. The theorem retains the complete
point/camera correspondence. It does not license discarding neighboring
geometry or imply continuity of finite assets, clipping or quantized draws.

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

## Binary spiral/axial structural regimes

`BinaryRecursiveGeometry.lean` specializes to the candidate address family

\[
X(a)=\left(\sum_{n\ge0}\epsilon_n\zeta^n,
              \sum_{n\ge0}\epsilon_n r^n\right),\qquad\epsilon_n\in\{-1,1\}.
\]

Both signed series and arbitrary typed ternary series are proved convergent
for `|r|<1` and `|ζ|<1`. The head/tail identity gives the actual binary affine
recursion. The positive-first-sign and negative-first-sign pieces intersect
**if and only if** there is one common sequence `c_n∈{−1,0,1}`, `c_0=1`, with

\[
\sum_{n\ge0}c_n r^n=0,
\qquad
\sum_{n\ge0}c_n\zeta^n=0.
\]

The coefficient sequence must be shared. Separate power series vanishing at
the two parameters do not establish overlap. This first theorem checks
overlap; the additional topology results below prove when it also
characterizes connectedness. Traversability remains separate.

For `0≤r<1`, the axial coordinate difference between any point in the positive
piece and any point in the negative piece is at least

\[
g_{\mathrm{axis}}(r)=\frac{2(1-2r)}{1-r}.
\]

This bound is positive exactly when `r<1/2`, so the first-level pieces are
disjoint there regardless of twist. Axial displacement/thickening allowances
`δ_+` and `δ_-` reduce the certified gap by at most `δ_++δ_-`. The gap theorem
uses actual axial coordinates and is independent of a choice between the
default product norm and the Euclidean norm on `ℂ×ℝ`. At or above one half,
this lower bound does not by itself establish intersection.

`BinaryRecursiveTopology.lean` proves the actual address map continuous on
the compact sign-address space. Consequently the attractor and both
first-level pieces are compact. Since the pieces are nonempty and cover the
attractor, connectedness requires overlap. Combined with the axial gap, this
proves that the unthickened attractor is topologically disconnected for
`0≤r<1/2`, rather than merely difficult for a path planner.

`RecursiveConnectedIFS.lean`, `RecursiveConnectedLimit.lean`, and
`BinaryRecursiveIFS.lean` establish full sufficiency. For the actual affine
maps `T_±(w,z)=(±1+ζw,±1+rz)`, the proof constructs the invariant cylinder

\[
K=\overline B_{\mathbb C}\!\left(0,\frac1{1-|\zeta|}\right)
\times\overline B_{\mathbb R}\!\left(0,\frac1{1-|r|}\right).
\]

It is compact and connected. Its iterates
`K_0=K`, `K_{n+1}=T_+(K_n)∪T_-(K_n)` decrease, remain compact, and, when
the invariant first-level pieces overlap, remain connected. Every point in
`K_n` has an actual match in the attractor within `s^n diam(K)`, where
`s=max(|ζ|,|r|)<1`. This identifies their intersection with the attractor.
The nested-compact-set argument then proves

\[
\text{attractor connected}
\quad\Longleftrightarrow\quad
\text{first-level pieces overlap}
\quad\Longleftrightarrow\quad
\exists P:\ P(r)=P(\zeta)=0.
\]

The series `P` has the shared typed ternary coefficients and constant term
one described above. `BinaryScaleTwist.lean` specializes the complete result
to `ζ=r exp(iθ)`, proves the actual generator gain `|r|`, and specializes the
disconnected regime to every twist. The contraction calculation uses the
standard maximum product metric; the resulting connectedness is topological.
None of these statements establishes path connectedness or navigability of
thickened solid geometry.

## Derived address-displacement metric

`RecursiveAddressMetric.lean` differentiates the actual Cartesian generation
coefficient

\[
c_n(r,\theta)=r^{n+1}
  (\cos((n+1)\theta),\sin((n+1)\theta),1).
\]

`BinaryMetricCoordinates.lean` identifies these coefficients and their full
finite signed sums with the actual complex/axial powers at `ζ=r exp(iθ)`.
It also proves `|ζ|=|r|` and explicitly identifies Euclidean coordinate energy
with `|z|²+w²`. The structural and metric calculations therefore use the same
family and normalization, without equating the product max-norm to Euclidean
length.

Generation zero is parameter-constant and contributes no derivative. Radial
and angular derivatives are orthogonal at each positive generation; their
squared Euclidean lengths are respectively
`2(n+1)²(r²)^n` and `r²(n+1)²(r²)^n`. Summing their actual tangent energies
uses the proved convergent generating series

\[
\sum_{n\ge0}(n+1)^2q^n=\frac{1+q}{(1-q)^3},\qquad |q|<1.
\]

`RecursiveUniformAddressMetric.lean` then constructs the literal sample space
of all `2^N` Boolean sign words with equal weight `2^{-N}`. A coordinate-flip
involution proves cancellation of every off-diagonal sign moment; weights
sum to one and diagonal moments are derived from the actual signs. No
external probability-moment certificate remains in the final theorem.

For actual differentiable paths `r(t)` and `θ(t)` with `|r(t)|<1`, the arithmetic
mean of squared Euclidean norms of the **actual finite-address derivatives**
converges to

\[
G_r(\dot r,\dot\theta)
=\frac{1+r^2}{(1-r^2)^3}(2\dot r^2+r^2\dot\theta^2).
\]

This is a limit of finite derivative-energy averages. It does not exchange
differentiation with an infinite random series, measure distance between
unlabelled attractors, or validate perception. Euclidean energies are explicit
dot products, not the default max-norm on a Cartesian product. The form is
strictly positive on nonzero parameter velocities for `0<r<1`; at `r=0` it
equals `2 dr²` and is insensitive to angular velocity. The origin result does
not establish a removable smooth-coordinate singularity.

### Actual path-length barrier at the contraction boundary

`RecursiveAddressLength.lean` proves a sum-of-squares residual establishing

\[
\sqrt{G_r(\dot r,\dot\theta)}
\ge\frac{|\dot r|}{1-r},\qquad0\le r<1.
\]

For an actual differentiable parameter path `q(t)=(r(t),θ(t))`, with the
metric speed and logarithmic radial derivative interval-integrable, the
chain rule for `−log(1−r(t))` and the fundamental theorem of calculus give

\[
L_G(q|_{[a,b]})\ge
\left|\log\frac{1-r(a)}{1-r(b)}\right|.
\]

In particular, a length budget `L` gives the positive boundary gap

\[
1-r(b)\ge(1-r(a))e^{-L}.
\]

If a sequence of path endpoints has radius tending to one, the actual
integrated lengths from a fixed interior start tend to infinity. The endpoint
times may even approach a finite time. This is a verified obstruction for
the stated differentiable paths and derived metric, not a construction of a
complete metric space or a claim about perceived distance.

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
`final_size + expansions = initial_size + generated_children`. If the union
of each node's child semantic regions equals the parent's region, the output
represents exactly the same semantic geometry, including every budget-stop
branch. A one-sided child cover alone would not establish this equality.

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

## Checked modules

| Module | Exact checked content |
| --- | --- |
| `RecursiveContraction` | Address convergence; two-sided and Hausdorff truncation; seed independence; root-ball enclosure; fixed-set identity; common-offset solid approximation |
| `RecursiveFiniteGeometry` | Finite-word representation; finiteness under a finite alphabet; cardinality at most `b^N` |
| `RecursiveParameterStability` | Invariant-prefix membership; finite and limiting parameter perturbations; parameter-Lipschitz address maps; whole-family Hausdorff stability |
| `RecursiveClearance` | Recursive enclosure and clearance; actual swept-envelope containment/disjointness; movement inflation; between-sample temporal clearance |
| `ClearanceDeformation` | Minimal rigid opening for the ball certificate; exact budget feasibility; generator conjugation and shape preservation |
| `SmoothClearanceOpening` | Actual smooth derivatives; explicit overhead, speed and acceleration; geometric opening clearance and budget |
| `RecursiveMotionBounds` | Actual finite affine-word derivatives; uniform depth-independent motion budgets; static-seed specialization |
| `RecursiveMotionClearance` | Actual generator derivatives and sampled child bounds imply all-time clearance for every finite word |
| `MovingClearanceBarrier` | Actual joint clearance derivative; exponential margin bound; interval invariance |
| `ClearanceControl` | Least-norm correction and least-change velocity; exact local feasibility; actual-trajectory clearance preservation |
| `GlobalDeformation` | Constructed global inverse/homeomorphism; distortion and clearance; preserved free-space routes; finite conjugacy and contraction budget |
| `LocalizedDeformation` | Explicit ball cutoff; rigid core, fixed exterior and displacement budget; actual localized homeomorphism and fixed-camera membership obstruction |
| `BinaryRecursiveGeometry` | Convergent addresses and ternary series; exact simultaneous-root overlap; actual affine recursion; positive and robust axial separation |
| `BinaryRecursiveTopology` | Continuous address map; compact actual sets; necessity of overlap for connectedness; disconnectedness below one half |
| `BinaryRecursiveIFS` | Actual affine generators and invariant cylinder; full connectedness iff overlap iff common ternary roots |
| `BinaryMetricCoordinates` | Complex powers and Cartesian coefficient/finite-address correspondence; explicit Euclidean energy and radial contraction norm |
| `BinaryScaleTwist` | Coupled scale/twist contraction, connectedness locus and disconnected regime |
| `RecursiveAddressMetric` | Actual coefficient/address derivatives; convergent Gram energies; exact finite-ensemble metric limit; positivity and origin behavior |
| `RecursiveUniformAddressMetric` | Concrete uniform sign ensemble; moment cancellation; actual arithmetic derivative-energy averages and their metric limit |
| `RecursiveAddressLength` | Actual integral length bound, exponential radial gap and divergent length at the unit-radius boundary |
| `RecursiveConnectedLimit` | Standard compactness lemmas for nested connected approximants |
| `RecursiveConnectedIFS` | Constructed two-map stages; shrinking geometric matches; invariant intersection and overlap sufficiency |
| `RecursiveFlightProjection` | Projection error and actual derivative; near-plane counterexample; moving rebases; flow/metric covariance; fixed-epsilon defect; world-error adapter |
| `RecursiveCameraFrames` | Full invertible similarity frames; corresponding camera axes; exact observation continuity and derivative preservation across frame selections |
| `RecursiveRendering` | Actual projected-set Hausdorff bound from the recursive tail and convergence under uniform camera bounds |
| `RecursiveFlightGesture` | Odd-dimensional obstruction; actual heading plane and quarter-turn; full Rodrigues speed and axial-component preservation |
| `RecursiveLOD` | Literal scheduler; coverage preservation; exact accounting; bounded capacity, inspections, expansions and child production |
| `RecursiveLODCertificates` | Whole-frontier fidelity under actual acceptance; operation-cost bound; insufficient-capacity obstruction |

## Remaining research

The proofs do not select a Romanesco construction, classify the free-space
passages of a thickened/meshed generator, or supply a topology-changing
carving rule. The binary connectedness criterion is exact but is not itself
an efficient numerical decision procedure for the whole parameter plane.
The derived metric still needs a visual/perceptual comparison before adoption.

Production geometry and controls must establish the stated radius, derivative,
near-plane, cost and approximation premises with their actual representations.
Infinite-address differentiability, discrete control execution, renderer
correspondence and IEEE error budgets remain separate. Integrated-graphics
frame pacing, audio synchronization and choreography require experiments.

The contraction, compactness, calculus, half-space projection and ambient
homeomorphism arguments use standard mathematics. The contribution here is
their explicit, connected formalization for the candidate architecture and
the resulting precise feasibility/obstruction statements. No originality or
priority claim is made.

## Verification boundary

The package pins Lean 4.24.0 and Mathlib
`f897ebcf72cd16f89ab4577d0c826cd14afaafc7`. Accepted modules are imported by
`formal/FractalSync.lean`; `formal/Audit.lean` rejects `sorryAx`, custom axioms,
and native-evaluation axioms. Statements concern mathematical metric spaces
and exact real numbers. Floating-point and renderer correspondence remain
separate evidence obligations.

The final full-package `lake build --wfail` completed successfully (2,959
jobs). `lake env lean Audit.lean` passed for 4,863 project declarations, with
transitive axioms exactly `propext`, `Classical.choice`, and `Quot.sound`.
The audit's declaration count includes definitions and generated helpers;
the 250 new theorem/lemma count does not. Dependency pins and the audit
allowlist were unchanged.
