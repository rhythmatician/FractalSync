# Continuous morphology and passage persistence

Issue #283, continuing merged PR #360. This extends the [finite depth-window experiment](DEPTH_WINDOW_EXPERIMENT.md).
The object of study is the zero-offset union of signed depth-11 and depth-12
pseudo-Kleinian/Menger layers, with the existing finite iteration caps and guards.
The new question is whether a camera route stays traversable as the native
scale/twist coordinates vary, and how the resulting surfaces behave in time.

## Checked passage theorem

[`PseudoKleinianPassage.lean`](../../../formal/FractalSync/PseudoKleinianPassage.lean)
adds eight proved theorems to the shared pinned Lean package. For signed fields
`F i theta x`, define the actual obstacles and admissible camera centers by

\[
 W_\theta=\bigcup_{i\in I}\{x:F_i(\theta,x)=0\},\qquad
 C_{\theta,R}=\{x:\overline B(x,R)\cap W_\theta=\varnothing\}.
\]

On specified parameter and spatial domains, assume each field is separately
uniformly Lipschitz in parameter and position, with constants `Lp i` and `Lx i`.
For both endpoints `s` of an affine edge from `a` to `b`, require

\[
 |F_i(\theta_0,s)|>
 L_{p,i}\Delta+L_{x,i}\left(R+\frac{\|a-b\|}{2}\right).
\]

The enlarged endpoint balls must lie in the spatial domain. For every admissible
parameter within distance `Delta` of `theta0`, `affine_edge_passage` then proves
`JoinedIn C a b`: the actual segment is a continuous route for the **entire
closed radius-R camera ball**. The half-edge allowance covers all points between
the endpoints, and the radius allowance covers all points of the camera.

The general finite-sample result replaces the half-edge radius by an explicit
sample-cover radius. It certifies the complete swept envelope of a supplied
trajectory and packages a continuous trajectory as a witness of connectivity.
It reuses `RecursiveArchitecture.sweptEnvelope` and
`displaced_ball_enclosure` from the separately merged recursive architecture work.

| Theorem | Exact result |
| --- | --- |
| `field_change_bound` | Derives the joint variation bound from separate local Lipschitz hypotheses. |
| `not_mem_zeroUnion_of_margin` | A strict residual budget excludes every component zero at a nearby point and parameter. |
| `closedBall_disjoint_of_margin` | The complete closed ball avoids the union. |
| `sweptEnvelope_disjoint_of_sample_cover` | Finite sample coverage and enlarged residual budgets exclude the complete swept camera envelope. |
| `joinedIn_cameraFree_of_sample_cover` | The supplied continuous path witnesses camera-center connectivity. |
| `lineMap_half_cover` | Every point of the affine edge is within half the edge length of an endpoint. |
| `affine_edge_passage` | The concrete two-endpoint certificate, including degenerate edges. |
| `window_zeroSet_eq_zeroUnion` | The existing actual `windowField` has exactly the finite union of signed depth-layer zero sets used above. |

These results need no signed-distance interpretation of the fields. The local
Lipschitz constants, domains and margins are explicit hypotheses. This theorem
does not preserve every free-space component or prove that a preset satisfies
those hypotheses; it preserves a specified route when the bounds hold.

## Numerical and renderer interpretation

The stopped inner Menger expression requires care. Its fixed-count branches are
Lipschitz, but its radius stopping rule can introduce jumps. Consequently a
global bound for one fixed-count branch cannot be assigned to the complete
variable-count field without additional analysis. A direct interval calculation
can instead enclose every feasible stopping count and exclude zeros in each.
That calculation is a separate conventional numerical argument, not an automatic
instantiation of `LayerLipschitzOn` or verification of shader floating-point code.

The experimental scripts remain offline research. Rust remains the runtime
authority. A camera residual is a field value; it is not Euclidean clearance.
Sampled paths, whole-tube enclosures, visual temporal diagnostics and Lean
theorems answer different parts of the question and must be reported separately.
