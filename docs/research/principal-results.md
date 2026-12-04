# Principal mathematical results

This curated starting index points to substantive results, not every supporting
lemma. The Lean statements are authoritative about hypotheses and scope. An
entry does not claim that the result is original: each originality assessment
below remains open pending a literature review. These are exact-real or complex
statements, not certificates of floating-point runtime behavior.

## Flat-Shore shortcut threshold

For the flat-Shore model, a positive floor `epsilon` and nonnegative tangential
separation `L` give Shore length `L / epsilon`. For `L ≤ π epsilon`, the
intrinsic distance equals that length; the checked result characterizes the
absolutely continuous minimizing paths, including the threshold and paths with
pauses. A shorter path exists precisely when `L > π epsilon`.

The threshold identifies when an off-Shore shortcut becomes preferable in this
model. It is not a general theorem about arbitrary Shores, represented distance
fields, or numerical path planners. See `intrinsicDistance_eq_shore_length`,
`minimizing_path_iff`, and `exists_shorter_path_iff` in
[FlatShoreThreshold.lean](../../formal/FractalSync/FlatShoreThreshold.lean).

Originality: not assessed against the literature.

## No global continuous Julia fixed-point selection

For the quadratic family `z ↦ z² + c`, there is no function selecting a fixed
point continuously over the entire complex parameter plane with `c = 1/4`
removed. A loop around that branch point exchanges the two fixed-point
multiplier branches.

This explains why a globally continuous branch choice cannot be assumed in a
Julia tracking system. The statement concerns the specified complex parameter
domain; it does not rule out continuous selections on suitable smaller
domains, nor establish numerical tracking fidelity. See
`continuedMultiplier_endpoints`, `no_continuous_global_multiplier`, and
`no_continuous_global_fixedPoint` in
[JuliaBranchMonodromy.lean](../../formal/FractalSync/JuliaBranchMonodromy.lean).

Originality: not assessed against the literature; the obstruction is a
classical kind of monodromy and is not asserted here to be new.

## Zero-floor intrinsic-distance limit

For a nonempty closed Shore in a finite-dimensional real normed space, if an
absolutely continuous path between the endpoints avoids the Shore, the
positive-floor intrinsic distances converge to the off-Shore zero-floor
distance as the positive floor tends to zero. A related result shows that,
under its connected-component and minimizer hypotheses, selected minimizers
eventually avoid the Shore and their zero-floor lengths converge.

The path and connected-component hypotheses matter: this does not identify
distances across distinct off-Shore components or establish a floating-point
runtime limit. See `intrinsicDistance_tendsto_zero_floor_of_path_nonempty` in
[ZeroFloorLimit.lean](../../formal/FractalSync/ZeroFloorLimit.lean) and
`selected_minimizer_lengths_tendsto_zero_floor` in
[ZeroFloorGeodesics.lean](../../formal/FractalSync/ZeroFloorGeodesics.lean).

Originality: not assessed against the literature.

## Julia scale and turn kernels

For a nonzero complex response parameter `g`, the parameter-velocity kernel
of the scale covector is the line spanned by the turn axis; the turn kernel is
the line spanned by the scale axis. With a positive-definite mechanical metric,
the same kernels are the metric-orthogonal complements of the corresponding
raised gradients.

The kernel lines therefore do not depend on the mechanical metric, although
metric steepest headings and costs do. These are pointwise, exact-real
statements for the specified response model; they do not certify a numerical
Julia renderer. See `scale_kernel_iff`, `turn_kernel_iff`,
`metric_scale_kernel_iff`, and `metric_turn_kernel_iff` in
[JuliaEffectMetric.lean](../../formal/FractalSync/JuliaEffectMetric.lean).

Originality: not assessed against the literature.

## Positive scale-relative metric and inverse

In a real inner-product space, for `rho > 0`, real `a`, and vector `u`, the
bilinear form

`G(v, w) = (⟪v, w⟫ + a² ⟪u, v⟫ ⟪u, w⟫) / rho²`

is positive on nonzero vectors. The accompanying rank-one inverse is exact;
its inverse-action theorem requires `rho ≠ 0`. The application takes `u` to be
the local ruler gradient, but the algebraic result itself does not establish
that a production ruler has such a gradient.

See `metric_self_pos`, `unstretch_stretch`, and `metric_inverseAction` in
[ScaleMetric.lean](../../formal/FractalSync/ScaleMetric.lean), and the
[equation catalog](../equations.md) for equation status and context.

Originality: not assessed against the literature; the module explicitly uses
the Sherman–Morrison inverse.
