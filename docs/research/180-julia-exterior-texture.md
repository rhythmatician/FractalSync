# Julia exterior texture for #180

## Resolution and superseded proposal (2026-11-30)

The reference investigation has resolved the motivating visual effect. The
[original comparison](https://commons.wikimedia.org/wiki/File:Relationship_between_Mandelbrot_sets_and_Julia_sets.PNG)
places a Mandelbrot parameter-plane zoom above a Julia view. The blue curls in
the upper panel belong to that same Mandelbrot calculation. The author's
[standalone upper image](https://commons.wikimedia.org/wiki/File:Mandel_zoom_14_satellite_julia_island.png)
has the same center and width and matches the composite's first 475 pixel
rows exactly. Its caption also explicitly distinguishes the corresponding
Julia parameter from the center of the Mandelbrot crop.

Independent renders at the stated parameter demonstrate that shrinking the
Julia viewport around the canonical critical point `z = 0` also reveals dense
spirals and filaments from the Julia map itself. See the
[critical-zoom research note](julia-critical-zoom.md) and
[fixed-parameter Julia example](assets/julia-critical-zoom/julia-deep-background.png).
This demonstrates the desired kind of continuous fractal detail; it does not
identify the original lower panel's unspecified parameter or claim that the
two panels depict identical geometry. The author's contemporary
[rendering description](https://commons.wikimedia.org/wiki/File:Golden_traditional_Wiki_animation.gif)
identifies smooth iteration counts, square-root remapping of the iteration
value, a warm palette, and supersampling, without a separate background layer.

The owner has chosen adaptive Julia zoom as the follow-up direction in
[#310](https://github.com/rhythmatician/FractalSync/issues/310). The
proposal in #180 to vary orbit texture independently while holding `c`, Julia
zoom, rotation, and `ColorIntent` fixed is superseded. That independent texture
control has not been implemented or established by the zoom experiment. The
remaining research is how to select a useful critical-centered view scale and
continue it coherently as `c` moves, initially for disconnected Julia sets.

The sections below preserve the earlier orbit-trap and potential-band
hypotheses and their derivations. They are historical alternatives, not the
selected explanation of the reference or the current implementation plan.

## Earlier rendering hypotheses

The reference calls for large yellow spires with fine blue spirals and filaments
in the space between them. The experimental log-spiral orbit trap already gives
the blue layer access to the same Julia orbit as the spires. Two tests can make
that relationship more specific. Center the spiral on a measured repelling eye
and derive its pitch from the eye's multiplier. Use the escape potential from
the same orbit to trace the finer strands.

## Put the spiral where the Julia map turns

For `f(z) = z² + c`, the measured left eye sits near the fixed point
`p ≈ −0.492949 + 0.095121i` at `c = −0.7269 + 0.1889i`. The right eye sits near
`−p`, which maps to `p` in one step. The multiplier is `λ = 2p`, with
`|λ| ≈ 1.004085` and `arg λ ≈ 169.08°`. See the
[measured eye centers](258-julia-spiral-eye-centers.md).

Koenigs linearization gives a local coordinate `w = h(z − p)` where a step
multiplies by `λ`. Milnor also observes that a local inverse orbit of a point
on the Julia set lies on a logarithmic spiral in this coordinate. This gives a
geometric reason to try a spiral near the eye. Its extension into the blue
exterior and its resemblance to the reference are rendering hypotheses.
[Koenigs's paper](https://www.numdam.org/item/ASENS_1884_3_1__S3_0/),
[Milnor, §6.1 and §6.3](https://arxiv.org/abs/math/9201272).

For a two-arm spiral, take `β = arg λ − π` and `a = β / log |λ|`. The phase
`2(arg w − a log |w|)` is unchanged modulo `2π` by `w ↦ λw`. Replace `log |w|`
with `log(|w| / r₀)` to set the phase at a chosen reference radius `r₀`. The
anchor gives `a ≈ −46.76` radians per unit of natural log radius. That means
about a 6.5% inward radius change per half-turn, even before the per-pixel
distortion of the Julia map. Render with a phase footprint filter and fade the
center where the phase varies too fast to resolve. During parameter motion
also fade or fall back to the fixed-pitch trap where `log |λ|` approaches zero.

The simplest local chart is `w = z − p`. A second-order chart is
`h(u) = u + A u²` with `A = 1 / (λ(1 − λ))`. In this chart the map's quadratic
coordinate error cancels exactly. Sample the motif within a bounded eye
neighborhood on visits of the same orbit already used for the spires. Visits
near `−p` pick up the motif through the first image, and later visits give
additional pullbacks. Compare the zero-iterate sample with the pullbacks to
see which ones produce fine spirals between the larger structures. A minimum
over orbit visits is an established trap combiner. When two visits compete,
compare it with a soft combination and check motion for jumps, since the
winning visit can change. [Ultra Fractal's orbit trap documentation](https://www.ultrafractal.com/help/coloring/standard/orbittraps.html).

## Give the filaments their own scale

On escaping orbits, the Green potential is
`G(z) = limₙ 2⁻ⁿ log⁺ |fⁿ(z)|`. It is positive there, and `G(f(z)) = 2G(z)`.
So `s(z) = log₂ G(z)` advances exactly one unit per step. A periodic function
of `s` gives fine equipotential strands with a repeat tied to the same Julia
map. Try a few weak, narrow bands per unit of `s`, then modulate those bands
with the spiral mask. Where the spiral fades, vary the exterior blue using
the bands alone. Carry `s` as `log₂(log |zₙ|) − n` after escape and compare
fixed post-escape tails at successive depths to check coherence across
bailout boundaries. [Milnor, §17.1](https://arxiv.org/abs/math/9201272),
[Vepstas's smooth escape count](https://linas.org/art-gallery/escape/escape.html).

External rays offer a second direction, orthogonal to the equipotentials at
regular points. At the exact decimal anchor above, the repo's interval check
places critical escape at iterate 419. The Böttcher coordinate near infinity
therefore does not supply a global conformal exterior angle for that fixture.
To try crosswise strands later, start with a local angular sector of the
near-infinity coordinate and pull back its mask as a scalar through the orbit.
In disconnected cases, test the join behavior around precritical points before
using any branch-dependent angle across the image.
[Milnor, §17.1–17.3 and §18](https://arxiv.org/abs/math/9201272),
[interval evidence at the anchor](258-260-julia-eye-measurements.md).

## Compare at the same frame and scale

Use the same Julia parameter, viewport, zoom, escape budget, and yellow-spire
rendering for the first comparison. Save both the blue texture mask and the
composite. Compare the current spiral, the eye-centered fixed-pitch spiral,
the eye-centered multiplier-pitch spiral, and the multiplier-pitch spiral with
weak Green-potential bands. Include a native-resolution crop across two
neighboring yellow spires and a short moving segment with the same parameter
track. Check whether blue arms bend around both apertures, whether thin lines
recur between spires without reducing the yellow silhouette, and whether the
strands remain legible in motion. Tune color and contrast after choosing a
geometry.

## Candidate Lean statement

The closest existing module is
[`JuliaEyeDynamics.lean`](../../formal/FractalSync/JuliaEyeDynamics.lean).
For `λ ≠ 0, 1`, set `F(u) = λu + u²` and `h(u) = u + A u²` as above. The
next exact-real statement is the polynomial identity
`h(F(u)) − λh(u) = A u³(2λ + u)`. Its proof needs field algebra. The norm of
the remainder is at most `|A| |u|³ (2|λ| + |u|)`. This gives a concrete bound
on the proposed chart before formalizing logarithms or wrapped angle, and the
bound can be compared with the phase error observed in a crop. The statement
and bound here are conventional derivations. They have yet to be checked in
Lean or against the renderer's floating-point evaluation.
