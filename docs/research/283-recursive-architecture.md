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

## Parameter changes

If `T` is uniformly `s`-contractive and a comparison family `U` preserves a
region `S`, it suffices to bound `dist(T_i(x), U_i(x)) ≤ δ` for `x ∈ S`.
`RecursiveParameterStability.lean` derives the depth-independent bound
`δ/(1-s)` for matching finite addresses and their actual limits. The region
restriction matters: changing a rotation need not have bounded displacement
on the whole unbounded ambient space.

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

## Checked scope at the second checkpoint

| Module | Exact checked content |
| --- | --- |
| `RecursiveContraction` | Prefix Lipschitz constant; adjacent-prefix geometric bound; existence and all-depth error bound for every address limit |
| `RecursiveParameterStability` | Invariant-prefix membership; finite and limiting parameter perturbation bounds |
| `RecursiveClearance` | Recursive enclosure and clearance; actual swept-envelope containment/disjointness; movement inflation; between-sample temporal clearance |
| `RecursiveFlightProjection` | Perspective perturbation bound; conversion of geometric error; near-plane counterexample; similarity and common-camera rebase identities |

Hausdorff set approximation, constructive opening deformations, and bounded-work
frontiers are being developed separately. These checkpoints do not certify
a particular thickened mesh, passage connectivity, rendered appearance, or
frame time.

## Verification boundary

The package pins Lean 4.24.0 and Mathlib
`f897ebcf72cd16f89ab4577d0c826cd14afaafc7`. Accepted modules are imported by
`formal/FractalSync.lean`; `formal/Audit.lean` rejects `sorryAx`, custom axioms,
and native-evaluation axioms. Statements concern mathematical metric spaces
and exact real numbers. Floating-point and renderer correspondence remain
separate evidence obligations.
