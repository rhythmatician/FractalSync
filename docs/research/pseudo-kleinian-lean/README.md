# Pseudo-Kleinian branch admissibility and native return coordinates

Research for #283, stacked on the [three-map study](../three-morphology-maps/README.md)
in draft PR #359. The result is **94 proved theorem/lemma declarations across
eight Lean modules**, plus experiments with actual wall points and the unchanged
reference shader. These are development-time mathematical contracts and offline
diagnostics. No Player, runtime, training, or renderer behavior changes.

The formalization establishes an exact fixed-branch existence test and a genuine
scale/rotation coordinate chart. It also identifies why those local coordinates
do not automatically preserve the finite rendered shell: recursive transport
changes the outer depth, and the fixed terminal offset introduces a known residual.

## Exact existence and uniqueness on all 27 fold branches

For positive fold widths `a_i`, choose each axis state `s_i` from `-1, 0, +1`.
The strict states are `x_i < -a_i`, `|x_i| < a_i`, and `x_i > a_i`. Define

    q_i = 1 if s_i = 0, otherwise -1
    t_i = 2*s_i*a_i
    y_i = q_i*x_i + t_i.

Lean proves this affine formula equals the literal fold
`2*min(a_i,max(-a_i,x_i))-x_i` throughout the selected open branch.
For the ideal active-inversion map

    T(x) = K*y/||y||² + C,       K > 0,

a regular inverted fixed point has `k = K/||y||² > 1` and

    x_i = (k*t_i + C_i)/(1-k*q_i).

Set

    A = sum of C_i² over inside axes
    B = sum of (t_i-C_i)² over reflected axes
    H(k) = A*k/(k-1)² + B*k/(k+1)²
    L = max(1,
            1+|C_i|/a_i for inside axes,
            1-s_i*C_i/a_i for reflected axes).

The scalar and geometric conditions are equivalent in both directions: the point
is a regular inverted fixed point exactly when it is the candidate above for a
scale satisfying `k > L` and `H(k) = K`. The proof includes the actual squared
radius, strict fold membership, positive radius, active inversion, and the
complete vector fixed-point equation.

**There is at most one such point on each branch. Its exact existence criterion is**

    (L = 1 and K < B/4) or (L > 1 and K < H(L)).

Only positive widths and positive `K` are assumed. The result includes degenerate
coefficients, including `A=B=0`, which admits no such point. Equality is excluded:
the statement concerns the open regular stratum.

A useful correction to the earlier general scalar discussion is now explicit:
**for genuine positive-width fold parameters, `L=1` forces `A=0`**. The abstract
`A>0, L=1` infinite endpoint cannot occur in this geometric classification.
The actual endpoint is `B/4`.

Principal results in namespace `FractalSync.PseudoKleinianBranch`:

- `regularFixed_iff_scale`
- `regularFixed_unique`
- `exists_regularFixed_iff_threshold`
- `existsUnique_regularFixed_iff_threshold`
- `folded_eq_clamp`
- `coefficientA_zero_of_threshold_one`

The coordinate vectors are `Fin 3 → ℝ`; squared Euclidean radius is explicitly
the sum of squares. The function space's default sup norm is not used as a
Euclidean radius. Numerical floor, bailout, neutral inversion, fold seams,
terminal Menger geometry and shell offset are outside this ideal regular-branch
classification.

## A global coordinate chart with smooth local inverses

Fix a single reflected axis, its translation `m=2*s_x*a_x`, and the nonzero
transverse Julia magnitude `rho>0`. Use `r=cot(theta/2)`, with continuous forward
angle `theta=pi-2*atan(r)`. The parameter map is

    Cx = m - (k+1)*rho*r/(k-1)
    K  = k*rho²*(1+r²)/(k-1)²,      k>1, r real.

Lean proves this map is globally one-to-one and every `Cx` and positive `K` has
exactly one `(k,r)` pair. This precedes the strict fold-admissibility restriction.
The literal map is smooth, and its actual Fréchet derivative has determinant

    -rho³*((k-1)²*r²+(k+1)²)/(k-1)^4 < 0.

The proof constructs a smooth local two-sided inverse using Mathlib's inverse
function theorem.

The signed inverse-return effects are

    log scale = -log(k)
    angle     = 2*atan(r)-pi,       -2*pi < angle < 0.

Their actual differential is invertible. The explicit inverse

    k = exp(-log_scale)
    r = tan((angle+pi)/2)

has checked round trips on the stated angle interval. For the expanding branch,
the inverse log scale is negative. The angle remains continuous through the
half-turn; no principal-angle cut is introduced there.

Principal chart results are `hasFDerivAt_parameterMap`,
`determinant2_fderiv_parameterMap_neg`, `parameterMap_injective`,
`existsUnique_parameter_coordinates`, `exists_smooth_local_inverse`,
`hasFDerivAt_effectMap`, `isInvertible_fderiv_effectMap`,
`effectInverse_effectMap`, and `effectMap_effectInverse`.

## The coordinates describe the actual spatial branch derivative

The spatial proof uses an ordered orthonormal pair `(e,f)` in any real
inner-product space, including a plane inside 3D. Let `e` be the reflected axis,
`-rho*f` the fixed transverse Julia component, `Q` reflection across the plane
perpendicular to `e`, and `v=rho/(k-1)`. The chart constructs

    C  = Cx*e - rho*f
    x* = (m-v*r)*e + v*f
    Q*x* + m*e = v*(r*e+f).

`PseudoKleinianMark` proves `x*` is fixed by the actual extended spatial branch
and its explicit inverse at the chart's `Cx,K`. It then proves the inverse
derivative scales **every spatial direction** by `1/k`. On the ordered plane
`(e,f)`, its actual action is

    (1/k) * rotation(2*atan(r)-pi).

The rotation matrices are derived from Mathlib's actual orthogonal reflections.
Both reflection products fix the plane's orthogonal complement, identifying the
rotation-axis direction in 3D. The geometry module independently checks forward
and inverse Fréchet derivatives and their conformal norms.

Key integration results are `chart_mark_fixed`, `chart_mark_inverse_fixed`,
`inverse_derivative_at_mark`, and `norm_inverse_derivative_at_mark` in
`FractalSync.PseudoKleinianMark`. Membership in the intended finite-width fold
branch still uses the admissibility test above. Mathlib totalizes inversion at
its center; the extended-formula inverse identities include that point, while
the regular branch and derivative statements exclude it.

## The finite shell has a separate transport law

Absorb the terminal Menger operation and its factor `1/2` into `h`. Define

    g_N(x) = h(T^N(x))/Lambda_N(x)
    F_(N,delta)(x) = g_N(x)-delta,

where `Lambda_N` is the product of local scales along the actual finite orbit.
The renderer uses the absolute value of `F`; it is a heuristic field, not a
certified distance function.

For `T(x)=z`, Lean proves

    F_(N+1,delta)(x)
      = F_(N,delta)(z)/k(x) - delta*(1-1/k(x)).

Zero-offset walls therefore transport exactly between consecutive depths. For
`delta>0` and `k(x)>1`, an exact source wall has a strictly negative target
signed-field residual. This is an obstruction to exact wall correspondence.

The proof also covers any number of additional stages. Transporting the offset
pointwise by `delta/Lambda_m(x)` restores exact correspondence. Since `Lambda_m`
varies over a patch, this is generally not one uniform offset value. It also
does not remove the depth shift. Applying the theorem to the full renderer
requires the stated stage execution; the numerical experiment checks floor
and bailout behavior explicitly.

[VISIBLE_FINDINGS.md](VISIBLE_FINDINGS.md) gives the experiment, complete source,
JSON evidence and registered shader renders. At the reference mark:

| Quantity | Measured value |
| --- | ---: |
| Forward scale `k` | 1.1268922430 |
| Inverse scale | 0.8873962938 |
| Lifted signed inverse rotation | -177.4131032 degrees |
| Admissible zero-offset wall images, depth 11 to 12 | 1,031 |
| Maximum zero-offset transported wall residual | 4.70e-16 |
| Admissible default-offset wall images | 1,269 |
| Median default-offset target field magnitude | 4.9698e-4 |
| Maximum error in the predicted default-offset identity | 4.66e-16 |

The unchanged shader shows a local tradeoff: at the selected camera, the default
offset closes small openings into broader panels. Zero offset exposes more
detail and more background. This supports investigating a shell construction
compatible with recursive transport while controlling enclosure and coverage.
It does not establish a perceptual control law, an infinite-depth limit, or a
whole-family expressiveness ranking.

## Formal inventory and verification

| Module | Proved declarations | Main result |
| --- | ---: | --- |
| `PseudoKleinianBranch` | 6 | Scalar derivative, strict monotonicity, brackets and roots |
| `PseudoKleinianEndpoint` | 4 | Finite endpoint and degenerate-coefficient cases |
| `PseudoKleinianFold` | 20 | All 27 folds, literal clamp correspondence, exact existence and uniqueness |
| `PseudoKleinianChart` | 25 | Global coordinates, actual derivatives, smooth local inverses, signed effects |
| `PseudoKleinianGeometry` | 8 | Actual branch/inverse maps, derivatives and conformal scales |
| `PseudoKleinianPlane` | 10 | Actual reflection products, signed rotation and fixed orthogonal complement |
| `PseudoKleinianMark` | 11 | Chart-constructed fixed point and actual inverse-return effects |
| `PseudoKleinianRecursion` | 10 | One/multiple-stage fields, offset obstruction and pointwise offset transport |
| **Total** | **94** | Count includes supporting lemmas |

All modules are imported by `formal/FractalSync.lean`. Verification used the
existing pins: Lean `4.24.0`, Mathlib
`f897ebcf72cd16f89ab4577d0c826cd14afaafc7`, and the committed Lake manifest.
From `formal/`:

```sh
lake exe cache get
lake build --wfail
lake env lean Audit.lean
```

The complete build passed with warnings treated as errors. The unchanged
transitive audit passed for 4,845 project declarations and found only
`propext`, `Classical.choice`, and `Quot.sound`. No placeholders, new axioms or
native-evaluation axioms were accepted. The package inventory is now 2,151
explicit proved theorem/lemma declarations across 184 result modules plus
14 analysis-support modules. These real-number proofs do not verify the
Python/GLSL floating-point implementation; the separate shader/NumPy comparison
quantifies that experiment's transcription agreement.

The checkpoint history preserves scope (`07bd805`), scalar and finite-shell
proofs plus render evidence (`de3041f`), and native derivatives (`d804237`).
The subsequent integrated checkpoint completes the branch criterion, global
chart and spatial bridge. Draft PR #360 contains the resulting commit history.

The [shell continuation](SHELL_FOLLOWUP.md) adds 27 checked declarations for a
coherent terminal-offset policy, finite inverse neighborhoods, whole-ball domain
margins and finite unions of recursive layers. It records rational reference
enclosures, the negative matched-coverage offset experiment, and the subsequent
depth-window rendering study. The combined PR has 121 proved declarations in
twelve pseudo-Kleinian modules; the inventory above records the original stage.

The [continuous-morphology continuation](MORPHOLOGY_FOLLOWUP.md) adds eight checked
declarations for passage persistence under explicit local parameter and spatial
bounds. It proves actual path connectivity for finite-radius cameras and connects
the obstacle set to the two-layer window. The combined pseudo-Kleinian work now
has 129 proved declarations in thirteen modules.

The completed continuation also contains [two eight-second morphology and
traversal movies](MOTION_EXPERIMENT.md), [sampled passage and visible-opening
tests](MORPHOLOGY_PASSAGES.md), and a [continuous interval enclosure](ENCLOSURE_EXPERIMENT.md)
of the entire 98-segment radius-0.0002 route tube throughout the modest native
ellipse. The interval program is a conventional exact-integer calculation,
separate from the conditional Lean theorem and from shader floating-point
verification. The larger rectangular sweep remains inconclusive, two selected
straight opening corridors close, and numerical rendering sensitivity remains.

The [deliberate-flight experiment](FLIGHT_EXPERIMENT.md) then selects a visible
lattice gap and renders a smooth eight-second, 30 fps flight looking along its
path. Exact rational Bezier time subdivision and the existing interval encloser
verify radius-0.0015 camera clearance throughout the synchronized morph. A
separate exact-real bracket and continuity argument establishes that frozen
morphology intersects the same-radius camera ball. The movie, matched-pose
controls, full accepted-cell enclosures and temporal refinement diagnostics are
retained; real-time performance and numerical rendering convergence remain open.
