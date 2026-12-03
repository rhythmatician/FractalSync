# A coherent terminal offset does not recover the missing detail at matched coverage

The terminal-offset change restores the exact cross-depth wall relation, but it
does **not** solve the visual problem in this preset. After matching the baseline's
approximately 90% foreground coverage, its reference render still contains the
same broad smooth panels. The zero-offset render exposes far more openings, at
the cost of approximately 30% background. This is a useful negative result:
preserving the return identity is insufficient to select a rich finite wall.

![Registered comparison of the three shell policies](evidence/shell_policy_contact_sheet.png)

## The changed expression

Let `h` be the literal finite inner Menger field, `T` the original outer map, and
`Λ_N` the product of the executed outer multipliers. The baseline unsigned field
is the absolute value of

\[
F^{\rm world}_{N,\delta}(x)
=\frac{\tfrac12 h(T^N x)}{\Lambda_N(x)}-\delta,
\qquad \delta=0.00262.
\]

The diagnostic variant changes only the placement of the offset:

\[
F^{\rm terminal}_{N,\epsilon}(x)
=\frac{\tfrac12 h(T^N x)-\epsilon}{\Lambda_N(x)}.
\]

The zero-offset control sets either offset to zero. `shell_policy.py` constructs
the modified shader in memory by replacing one return expression in the
attributed `fractal-family-screening/pseudo.glsl`; the source shader and runtime
remain unchanged. Shading, lighting, material, camera orientation, and march
settings are shared between policies within each comparison. The numerical
field explicitly retains the shader's bailout and inversion-radius floor.

For an admitted inverse step `x = G(z)` with multiplier `k(x) > 0`, and with all
required stages executed,

\[
F^{\rm terminal}_{N+1,\epsilon}(Gz)
=F^{\rm terminal}_{N,\epsilon}(z)/k(Gz).
\]

This is an instance of `normalizedField_succ` in
[`PseudoKleinianRecursion.lean`](../../../formal/FractalSync/PseudoKleinianRecursion.lean),
using terminal function `½h−ε`. It transports zero sets across **different outer
depths**. It does not assert that the rendered surface is unchanged when the
camera remains fixed and `N` increases.

## Calibration and held-out views

At 320×216, the baseline reference view covers 90.3892% of the screen with
positive-distance hits. A coarse-to-fine search evaluated 20 terminal offsets;
the full sample history is in
[`shell_policy_calibration.json`](evidence/shell_policy_calibration.json).
The rule selected the sampled offset with the smallest coverage error, with
smaller epsilon breaking ties. It did not use detail measurements or visual
selection. Eligible candidates had no zero-distance hits and at most 2%
unresolved or invalid pixels; every sampled candidate actually had zero of
those statuses.

The selected `ε = 0.009333333333333334` covers 89.9074% at calibration resolution,
an error of 0.482 percentage points. Coverage is not globally monotone in epsilon:
it reaches 100% at 0.032 through 0.128 before falling at larger values. The
refinement therefore stayed around the best sampled candidate rather than
assuming a globally monotone bisection problem.

The selected epsilon was then frozen for the following 480×320 renders. The two
camera tests translate both eye and target by 0.025 along the marked plane's
`x` or transverse direction, preserving orientation. These are additional views,
not adjustments used to improve the reference comparison.

| View | Fixed-world offset | Zero offset | Frozen terminal offset |
|---|---:|---:|---:|
| Reference, N=11 | 90.0885% | 70.1966% | 89.5879% |
| Reference, N=12 | 78.3333% | 64.8275% | 76.5514% |
| Reference, N=15 | 71.6771% | 63.0299% | 69.5026% |
| Translated along x, N=11 | 99.9479% | 90.7103% | 99.9603% |
| Translated transversely, N=11 | 99.2793% | 77.6068% | 99.2493% |

All fifteen renders have zero unresolved, nonfinite, zero-distance-hit, or
invalid-normal pixels. A positive-distance hit is a renderer status, not a
certified physical intersection.

The terminal variant exposes some additional slits at N=12 and N=15, but the
matched reference pair and both translated comparisons remain dominated by
smooth panels. The reference median depth change between fixed-world and
terminal fields is only 0.4143% on common-hit pixels. The experiment does not
establish a substantial improvement in visible recursive detail.

## Detail proxies and march sensitivity

[`shell_policy_results.json`](evidence/shell_policy_results.json) records apparent
depth and field-normal variation at horizontal and vertical lags of 1, 2, and 4
pixels. Every intervening pixel must be a valid foreground hit. The paired
comparison uses exactly the same common-foreground mask for both policies.
Depth variation is `2|t₁−t₂|/(t₁+t₂)`; normal variation is the angle between the
reported field normals. These quantities are finite image proxies, not fractal
dimension, a perceptual score, or a count of genuine geometric openings.

In the matched reference pair, one-pixel depth-variation p95 rises from 0.2094%
to 0.2200%; its median rises from 0.08329% to 0.08371%. One-pixel normal-angle p95
rises from 4.819° to 5.435°, but the median slightly falls. The small and mixed
changes are consistent with the inspected renders and do not justify calling
this a detail recovery.

A single tighter-march check changes step scale from 0.60 to 0.35, halves the
pixel-footprint hit-tolerance coefficient from 0.5 to 0.25, reduces minimum
tolerance from `1e−7` to `2.5e−8`, and raises the step budget from 768 to 1024.

| Reference pair | Standard coverage | Tighter coverage | Median common-hit depth change |
|---|---:|---:|---:|
| Fixed-world offset | 90.0885% | 89.9082% | 0.08307% |
| Terminal offset | 89.5879% | 89.3678% | 0.08460% |

The broad panels survive this refinement. Both refined renders again have zero
unresolved, invalid, or zero-distance hits. About 0.416% and 0.475% of common-hit
pixels respectively change depth by more than 1%, so occasional edge/ray
differences remain. Neither field is proven to be a conservative distance bound,
and this refinement is not a proof that the marcher cannot skip surfaces.

![Standard and tighter march settings](evidence/shell_policy_refinement.png)

## Actual wall transport succeeds

The marked-plane experiment samples a 401×401 section of half-extent 0.3 and
refines horizontal sign crossings with 42 bisection steps. All 1,706 candidate
crossings have small actual field residual; no sign jump is counted as a root.
Of these, 1,260 have an admitted inverse in the intended branch.

| Numerical check over admitted roots | Maximum absolute error |
|---|---:|
| Source N=11 signed wall residual | `5.78e−16` |
| Exact inverse followed by literal forward map | `5.88e−16` |
| Cross-depth recurrence residual | `4.25e−16` |
| Pulled N=12 signed wall residual | `4.77e−16` |

Source and target batches execute exactly 11 and 12 outer stages. Their largest
orbit infinity norm is below 2.569, compared with bailout 60; the minimum folded
radius squared exceeds 0.574, far above the `1e−30` floor. Strict fold and
active-inversion margins are recorded in
[`shell_policy_transport.json`](evidence/shell_policy_transport.json).

The nearest sampled source wall point is
`[2.0057924283078616, 0.24163345696322847, 0.9453156868089608]`.
Its distance from the numerical mark is 0.01181191, inside radius 0.04. The
retained 20-step inverse chain stays admitted and inside that ball, ending at
radius 0.00108128. Its maximum wall residual across depths 11 through 31 is
`2.25e−16`, with epsilon unchanged. This is floating-point evidence for the
concrete seed, distinct from the exact marked-point neighborhood certificate.

Keeping N=11 at the inverse points instead produces a median absolute field of
0.03245. Thus the numerical evidence explicitly distinguishes cross-depth
transport from a same-depth self-similarity claim.

![Terminal-wall roots and their admitted inverse images](evidence/shell_policy_transport.png)

An independent check at 4,096 registered points compares the modified GLSL
float32 unsigned field with NumPy float64. Maximum absolute discrepancy is
`2.33e−7`, p95 `1.13e−7`; all values are finite. These shader discrepancies are
much larger than the float64 algebra residuals and should not be conflated.

## Reproduction and scope

From the repository root:

```sh
.venv/bin/python docs/research/pseudo-kleinian-lean/shell_policy.py --stage all
```

`--stage calibrate` runs only the search; `--stage evaluate` reuses the saved
selection. The JSON records include shader hashes and the renderer identity.
This run used Mesa llvmpipe software rendering. It provides no target-GPU timing,
full-scene clearance guarantee, infinite-depth theorem, or ranking of fractal
families. The original shader and application behavior are unchanged.

The result narrows the next experiment: adding recursive layers without
thickening every terminal wall may recover foreground coverage while leaving
openings visible. The present results do not establish that this alternative
will work.
