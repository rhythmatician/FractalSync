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

Initial checkpoint: research contract and source provenance recorded. No new
Lean theorem or rendering result is claimed at this checkpoint. The pinned
environment is Lean 4.24.0 and the Mathlib revision in `formal/lake-manifest.json`.
Accepted modules must be imported by `formal/FractalSync.lean`, pass
`lake build --wfail`, and pass the unchanged transitive axiom audit.

Numerical diagnostics will remain isolated here, with explicit finite-precision
and branch-domain qualifications. They cannot establish perceptual salience,
infinite-detail rendering, or a collision/clearance certificate.
