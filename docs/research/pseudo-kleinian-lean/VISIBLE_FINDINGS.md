# Finite rendered shells and the marked return

These experiments connect the marked return to **actual finite-field wall points**.
They do not establish a perceptual control law or global exact self-similarity of
the rendered world. Source formula and attribution are inherited from
[`pseudo.glsl`](../fractal-family-screening/pseudo.glsl) and its
[`SOURCES.md`](../fractal-family-screening/SOURCES.md). The default is D's unchanged
Fragmentarium New preset from the preceding work.

## A concrete obstruction

Write the signed expression before the renderer's final absolute value as

\[
 F_{N,\delta}(x)=\frac{h(T^N x)}{2\Lambda_N(x)}-\delta,
 \qquad
 \Lambda_N(x)=\prod_{j=0}^{N-1}k(T^j x).
\]

For an admissible inverse-branch point \(x=Gz\), with \(T(x)=z\), execution of the
extra outer stage gives

\[
 F_{N+1,\delta}(Gz)
 =\frac{F_{N,\delta}(z)}{k(Gz)}
  -\delta\left(1-\frac1{k(Gz)}\right).
\]

This identity needs the actual stage execution and multiplicative normalization.
The experiments track the bailout and the numerical inversion floor. In all
accepted surface samples, the source executes exactly 11 outer stages and its
inverse image executes exactly 12. The largest orbit infinity norm is 2.568,
well below the shader bailout 60, and the smallest sampled folded radius squared
is 0.574, above the floor 1e-30.

Consequently, with zero shell offset a wall at depth N pulls back to a wall at
depth N+1. With a positive fixed offset, an inverted branch maps the wall to a
strictly negative signed-field value. The absolute value of that expression is
the renderer's distance-estimator value, not a physical distance measurement.
Even at zero offset, this law relates **different finite depths**. It is not a
self-map of the fixed-depth surface.

For repeated inverse steps with product \(\Lambda_j\), transporting the offset
pointwise as \(\delta/\Lambda_j\) restores exact shell correspondence. This is
not generally one uniform offset value for an entire patch, because the local
expansion varies over the patch. Using \(\delta/k_*^j\), where \(k_*\) is the
marked fixed-point multiplier, is a local approximation, not an exact global
repair.

## Wall-point experiment

`visible_recursion.py` samples the 0.6 by 0.6 square centered on the +X marked
fixed point in the plane spanned by X and the fixed transverse Julia direction.
This is the selected branch's rotation plane. It need not remain invariant under
other fold branches or under the terminal Menger operation. The square uses a
401 by 401 grid; every horizontal sign crossing receives 42 bisection steps.
Only inverse images meeting the actual +X/inside-YZ, inversion, guard and bailout
conditions are retained. Source-root residuals are all below 5.3e-16.

| Test | Zero offset | Default offset 0.00262 |
| --- | ---: | ---: |
| Section roots before inverse-branch filter | 1,354 | 1,622 |
| Admissible inverse images | 1,031 | 1,269 |
| Maximum transport-identity absolute error | 4.51e-16 | 4.66e-16 |
| Median absolute signed field at depth 12 | 8.71e-17 | 4.9698e-4 |
| Maximum absolute signed field at depth 12 | 4.70e-16 | 1.2055e-3 |
| Median absolute signed field if depth stays 11 | 3.2031e-2 | 2.8565e-2 |

The target-section nearest-root distances in the JSON are distances to a finite
sample cloud in this 2D section. Their sampling error is appreciable even when the
field residual is near machine precision. They are not continuum Hausdorff bounds
or 3D wall distances. The field identity is the useful evidence here.

![Transported walls and the shell-offset residual](evidence/shell_transport.png)

## The coordinates do describe local recursive motion

At the reference mark,

\[
 x_*=(1.9948712915,\;0.2405190363,\;0.9409558627),\quad
 k_*=1.1268922430,
\]

so the predicted inverse scale is 0.8873962938 and the lifted signed inverse
rotation is -177.4131032 degrees. Four independent inverse-orbit starts with
radii 0.04, 0.01, 0.0025 and 0.000625 remain on the regular marked branch for
30 steps and approach these rates. This also tests the sign and continuous angle
lift; an unsigned trace angle would discard that information.

The stronger check starts from actual depth-11 wall points: the nearest retained
root for each offset. Twenty inverse steps remain admissible, staying within the
shader's supported depth range 11 through 31. For the zero-offset wall seed, all
transported wall residuals stay at floating-point roundoff. For the default
offset seed, the fixed-offset depth-31 residual is 0.0023809025, despite the
orbit contraction and rotation approaching the predicted marked rates.
Transporting the offset pointwise reduces its depth-31 residual to 1.04e-16;
the uniform fixed-multiplier approximation gives 1.15e-6. That comparison is one
seed orbit and does not establish a globally usable offset policy.

![Wall-seed contraction, rotation and shell correspondence](evidence/wall_return_convergence.png)

## The effect is visible in the original shader

`render_visible_recursion.py` uses the existing `pseudo.glsl`, `scene.frag`, and
typed EGL renderer unchanged. The camera is 0.1 units along the rotation-plane
normal from the mark, looking at the mark, with its up direction in that plane.
All four views use the same camera, lighting, neutral material, field-of-view and
marching settings. They vary only outer depth 11/12 and shell offset 0/0.00262.
The resolution is 480 by 320, one spatial sample, 768 maximum ray steps, and the
renderer is Mesa llvmpipe. No hardware-performance inference is made.

| Offset | Depth-11 positive-distance foreground | Depth-12 foreground | Median relative depth change, common-hit pixels |
| --- | ---: | ---: | ---: |
| 0 | 70.20% | 64.83% | 52.32% |
| 0.00262 | 90.09% | 78.33% | 19.95% |

All four renders have zero recorded unresolved or nonfinite rays. A far-limit
background ray is a renderer classification, not a statement about the infinite
world. At this particular camera, the default offset closes many small openings
and leaves broader smooth panels. Zero offset exposes more small openings but
also more background. This is a useful concrete tradeoff for the requested dense,
detailed architectural environment; it is not a whole-family aesthetic ranking.

![Registered renders of the marked neighborhood](evidence/marked_neighborhood.png)

As a separate transcription check, the independent NumPy float64 field is compared
with the unchanged GLSL float32 shader at 4,096 registered points in the section.
Median absolute unsigned-field error is 3.62e-8, the 95th percentile is 1.13e-7,
and maximum is 2.38e-7; all samples are finite. This verifies the experiment's
formula transcription to that numerical accuracy. It does not verify machine
arithmetic against the real-number formalization.

## Reproduce

From the repository root, using the project Python environment with NumPy, SciPy,
Matplotlib and Pillow installed:

```sh
.venv/bin/python docs/research/pseudo-kleinian-lean/visible_recursion.py
.venv/bin/python docs/research/pseudo-kleinian-lean/render_visible_recursion.py
```

The render command additionally needs EGL/OpenGL system libraries. All code is an
offline diagnostic under ADR 0001; no runtime/training import or Player behavior
changes. JSON files record the scalar residuals, branch validation, guard traces,
actual wall-seed trajectories, shader hash and render diagnostics. The use of
exact algebra in the accompanying proof modules remains separate from these
finite numerical and visual observations.
