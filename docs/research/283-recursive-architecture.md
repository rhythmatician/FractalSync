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

## Checked scope at the first checkpoint

| Module | Exact checked content |
| --- | --- |
| `RecursiveContraction` | Prefix Lipschitz constant; adjacent-prefix geometric bound; existence and all-depth error bound for every address limit |

Hausdorff set approximation, moving clearance, projection, and bounded-work
frontiers are being developed separately. They are not consequences claimed
by this first checkpoint. A branch-limit bound alone does not certify a
thickened mesh, passage connectivity, screen-space appearance, or frame time.

## Verification boundary

The package pins Lean 4.24.0 and Mathlib
`f897ebcf72cd16f89ab4577d0c826cd14afaafc7`. Accepted modules are imported by
`formal/FractalSync.lean`; `formal/Audit.lean` rejects `sorryAx`, custom axioms,
and native-evaluation axioms. Statements concern mathematical metric spaces
and exact real numbers. Floating-point and renderer correspondence remain
separate evidence obligations.
