# Pseudo-Kleinian branch and effect-coordinate proofs

Research for #283, following the [three-map study](../three-morphology-maps/README.md)
in draft PR #359. This branch records verified increments as they are completed.
Lean remains a development-time specification; these files do not change the
Player, rendering authority, runtime, or training.

## Targets and exact scope

1. Prove regular inverted fixed-branch admissibility for the ideal real map
   `T(x) = K (Q x + t) / ||Q x + t||² + C`. Each coordinate of `Q` is a fold
   reflection or identity. Strict branch membership excludes fold and inversion
   seams. Shader floor and bailout conditions are separate implementation guards.
2. Prove the native single-reflection effect chart with fixed nonzero transverse
   Julia constant. Use `r = cot(theta/2)` and `theta = pi - 2 atan(r)` to express
   the full angle interval continuously, including its passage through pi.
3. Establish what the marked return implies for recursively transported wall
   patches, and measure how the finite iteration count and terminal shell offset
   affect that relationship in the existing formula.

For `k > 1`, the fixed-branch scalar equation is

    H(k) = k * (A/(k-1)^2 + B/(k+1)^2) = K.

The proposed chart inverse is

    Cx = m - (k+1)*rho*r/(k-1)
    K  = k*rho^2*(1+r^2)/(k-1)^2,

where `rho > 0` and `m = 2*sx*ax` are fixed. Its signed inverse-return effects
are `-log(k)` and `2*atan(r)-pi`. The task includes proving the relevant
derivative and nondegeneracy statements, rather than only checking substitutions.

## Verification record

The first proof increment establishes the exact inverse of an orthogonal-affine
inversion branch, its actual Fréchet derivative and conformal scale, the finite
normalized-field recurrence, and the obstruction from a positive fixed terminal
offset. It also proves the scalar branch equation's derivative, strict
antitonicity, explicit tail bound and unique admissible scale criterion for
`L > 1`, plus an unrestricted unique root for `A > 0` and every `K > 0`.
The native parameter and effect maps now have checked actual derivatives,
invertibility of those derivatives, smooth parameterization, and exact angle
formulas. These are imported in `formal/FractalSync.lean`. The coordinatewise
fold identification, global chart bijectivity, and the link from plane matrices
to the spatial reflection operator remain in progress at this checkpoint.

The pinned environment is Lean 4.24.0 and the Mathlib revision in
`formal/lake-manifest.json`. Accepted increments run `lake build --wfail` and
the unchanged `lake env lean Audit.lean` transitive axiom audit.

| Module | Checked statements in this increment |
| --- | --- |
| `PseudoKleinianGeometry` | Two exact inverse identities of the extended formula; actual Fréchet derivatives of the forward and inverse branches off their inversion centers; exact forward conformal norm |
| `PseudoKleinianRecursion` | Finite normalized-field recurrence over one or any number of additional stages; signed-shell recurrence and inverse transport; exact wall residual; strictly negative residual for positive offset and expansion; zero-offset wall correspondence |
| `PseudoKleinianBranch` | Actual derivative and strict antitonicity of H; explicit upper bracket; unique scalar root above L>1 iff 0<K<H(L), under A,B≥0 and A+B>0; unique root above 1 for A>0,K>0 |
| `PseudoKleinianChart` | Actual parameter/effect Fréchet derivatives, exact parameter determinant and its strict negativity, invertible differentials, smooth parameterization, signed angle range and sine/cosine identities, concrete plane-matrix rotation identity |

The geometry module uses inversion radius `R`, so the shader's inversion size is
`K = R²`. Its formula is an extension of one branch; it is not a proof that a
point belongs to that branch. The recurrence module quantifies over the map,
the local scale and the terminal function, with the accumulated scale defined
along the actual finite orbit. Applying it to a shader requires the stated
execution/guard conditions, rather than a numerical field being assumed to be
a true signed distance function.

## Relationship to rendered structures

[VISIBLE_FINDINGS.md](VISIBLE_FINDINGS.md) records the targeted wall-point and
unchanged-shader experiments, complete source, JSON results and registered images.
Zero-offset walls transport exactly from depth N to N+1 on the admissible inverse
branch. A positive fixed offset introduces the predicted nonzero field residual.
The original shader also shows the associated local visual tradeoff: more small
openings at zero offset, with more background. This does not justify a global
offset policy or identify a perceptual control law.

Numerical diagnostics will remain isolated here, with explicit finite-precision
and branch-domain qualifications. They cannot establish perceptual salience,
infinite-detail rendering, or a collision/clearance certificate.
