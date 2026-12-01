# Critical-centered zoom for disconnected Julia sets

Research issue: [#310](https://github.com/rhythmatician/FractalSync/issues/310).
This follows the resolved reference investigation in
[#180](https://github.com/rhythmatician/FractalSync/issues/180). Date: 2026-11-30.

This note records the foundational increment. The
[selection, motion and rendering follow-up](julia-critical-zoom-followup.md)
adds a continuous maximal certified-window theorem, a concrete zoom selector,
transition experiments and guarded return-block rendering measurements.

## Decision and scope

Use ordinary Julia escape-time rendering and investigate how to choose its
viewport scale around the canonical critical point `z = 0`. The initial product
scope is **disconnected Julia sets with an established escaping critical orbit**.
No Mandelbrot background layer or independent orbit texture is required to obtain
the demonstrated effect.

![A fixed-parameter Julia set rendered at the deep critical-centered viewport](assets/julia-critical-zoom/julia-deep-background.png)

The position is easy to retain: zero is the critical point of `f_c(z) = z² + c`
for every parameter, and every positive iterate has exact half-turn symmetry.
The unresolved research question is which finite scale retains useful structure
as the parameter moves. Arbitrarily deep zoom is not a solution: for an escaping
critical orbit, zero lies in the open basin of infinity, so a sufficiently small
neighborhood contains no Julia-set points. This last statement is conventional
complex dynamics, not one of the Lean results added here.

The disconnected-only choice must not be encoded as the false theorem that all
connected Julia sets are featureless around zero. If zero lies inside a bounded
Fatou component, a sufficiently small crop lies inside it. Boundary parameters
can instead have zero on the Julia set; `c = -2`, with Julia set `[-2, 2]`, is an
elementary counterexample to the blanket statement. A finite iteration budget
that fails to detect escape leaves connectivity **unresolved**.

The conventional quadratic connectedness criterion is recalled in
[Figueiredo et al., *Rigorous bounds for polynomial Julia sets*](https://w3.impa.br/~diego/publications/FigEtAl16.pdf).
The present formal package does not formalize that criterion or infer it from
sampled pixels.

## What was resolved in #180

The upper panel of the [Wikimedia comparison](https://commons.wikimedia.org/wiki/File:Relationship_between_Mandelbrot_sets_and_Julia_sets.PNG)
is a Mandelbrot parameter-plane zoom. Its blue curls and central motif are part
of the same ordinary quadratic escape calculation. The corresponding
[standalone image](https://commons.wikimedia.org/wiki/File:Mandel_zoom_14_satellite_julia_island.png)
gives its coordinates and states that a visually corresponding Julia parameter
differs from the Mandelbrot crop center. The old composite caption is insufficient
to identify the lower panel's original Julia parameter.

An independent Julia calculation at the explicit parameter below also produces
the sought gold motif and blue curling surroundings. It reads no reference image,
uses a single fixed `c`, and changes the `z`-plane viewport. Its palette is
illustrative, not a claim of exact historical settings or pixel identity. The
original proposal to blend an independent texture while holding `c`, zoom,
rotation and ColorIntent fixed is **superseded**, not implemented. The
[historical note](180-julia-exterior-texture.md) preserves those earlier hypotheses.

## Reproduction fixture

| Quantity | Value |
| --- | --- |
| Family | `f_c(z) = z² + c` |
| Exact decimal parameter for high-precision diagnostics | `-0.743643887037151 + 0.131825904205330 i` |
| Julia viewport center | `0` |
| Horizontal diameter | `0.009860138819832269` |
| Full-view comparison diameter | `3.2` |
| Output / sampling | `640 × 480`, `3 × 3` supersampling |
| Escape radius / cap | `16`, `10000` iterations |
| Image arithmetic | Binary64 |
| Smooth escape value after step `n` | `mu = n + 1 - log2(log(abs(z_n)))` |
| Palette coordinate | `fract(sqrt(mu + 1000) / 32)` |

The palette offset changes color, not geometry. Samples that reach the iteration
cap are unresolved and drawn black; their appearance is not evidence of
membership in the filled Julia set. The renderer uses the nearest binary64
parameter, whereas high-precision diagnostics start from the exact decimal
strings. This difference matters for long, sensitive orbits.

The isolated research renderer is
[`formal/tools/reproduce_julia_critical_zoom.py`](../../formal/tools/reproduce_julia_critical_zoom.py).
Its help text and the machine-readable
[fixture](../../formal/checks/julia-critical-zoom-fixture.json) record reproduction
commands and numerical evidence. Python, NumPy, Pillow and mpmath are optional
research dependencies, not runtime dependencies.

From the repository root:

```sh
python formal/tools/reproduce_julia_critical_zoom.py --output julia-deep.png --metadata julia-deep.json
python formal/tools/reproduce_julia_critical_zoom.py --diameter 3.2 --output julia-full.png
python formal/checks/check_julia_critical_zoom.py
```

The renderer defaults to the deep Julia fixture. `--kind mandelbrot` instead
reproduces the original upper-panel geometry; the two coordinate planes remain
separate. A quick Julia smoke render can use
`--width 80 --height 60 --supersample 1`.

## Exact return expansion

For the actual iterate `F_N = f_c^N`, `N >= 1`, write

$$
F_N(z)=a_N+b_Nz^2+z^4R_N(z).
$$

The constant is the actual critical orbit `a_N = F_N(0)`. The exact recurrences are

$$
\begin{aligned}
a_1&=c, & b_1&=1, &R_1(z)&=0,\\
a_{N+1}&=a_N^2+c, &b_{N+1}&=2a_Nb_N,\\
R_{N+1}(z)&=b_N^2+2a_NR_N(z)+2b_Nz^2R_N(z)+z^4R_N(z)^2.
\end{aligned}
$$

In particular, the quartic coefficient `d_N = R_N(0)` satisfies
`d_(N+1) = b_N² + 2 a_N d_N`. The coefficient product is
`b_N = product_(1 <= j < N) (2 a_j)`, so a previous exact return to zero makes
this particular normalization degenerate.

When `b_N != 0`, set `w = b_N z`. Then

$$
G_N(w):=b_NF_N(w/b_N)
=w^2+a_Nb_N+\frac{w^4}{b_N^3}R_N(w/b_N).
$$

This is an exact coordinate change of the return map with an explicit residual.
It suggests a physical viewport diameter proportional to `1/abs(b_N)` and a
rotation governed by the complex coefficient. A useful return should have a
suitable effective parameter `a_N b_N` **and** small residual on the desired
window. A large coefficient alone, or a close return alone, is insufficient.

The Lean indexing is deliberately zero-based: `criticalOrbit c n` and
`quadraticCoefficient c n` refer to iterate **`N = n + 1`**. Thus the numerical
39-step return is Lean index 38.

## A bound for the whole viewport

For disk radius `r >= 0`, define the nonnegative scalar recurrence

$$
M_1(r)=0,\qquad
M_{N+1}(r)=|b_N|^2+2|a_N|M_N(r)
+2|b_N|r^2M_N(r)+r^4M_N(r)^2.
$$

Triangle inequalities and induction give `abs(R_N(z)) <= M_N(r)` whenever
`abs(z) <= r`. Therefore

$$
|F_N(z)-a_N-b_Nz^2|\le |z|^4M_N(r),
$$

and, throughout `abs(w) <= abs(b_N) r`,

$$
|G_N(w)-(w^2+a_Nb_N)|
\le \frac{|w|^4}{|b_N|^3}M_N(r)
\le \underbrace{\frac{r^2M_N(r)}{|b_N|}}_{\eta_N(r)}|w|^2.
$$

This is an error bound relative to the **quadratic term**, not relative to the
entire map, pixel position, or the Julia set. The latter can be sensitive to
small map perturbations. At `w = 0` the error vanishes exactly, so the stated
inequality requires no division by the point's squared norm.

For a 4:3 rectangle of horizontal diameter `D`, the covering disk has radius
`r = 5D/8`. The full rectangle, including its corners, must be covered; using
only `D/2` would miss the corners. The scalar majorant can be conservative and
overflow in finite precision. An unusable bound is a failed certificate, not
proof that no smaller or sharper useful window exists.

## What the fixture supports

| Diagnostic | 39-step return | 78-step return |
| --- | --- | --- |
| `abs(b_N)` | `291.363521694856` | `455.65900554633` |
| Reciprocal scale `1/abs(b_N)` | `0.00343213863624046` | Approximately `0.00219462` |
| Effective parameter `a_N b_N` | `-0.769961708118314 + 0.129533821286397 i` | See numerical fixture |
| `eta_N(5D/8)` for the demonstrated crop | Approximately `0.03661257985` | Approximately `2.943863455` |

The 39-step normalized long-side length is about `2.87288477094649`, comparable
to an ordinary full Julia view. Its quartic/quadratic ratio at the horizontal
half-width is about `0.01520925`; that single-term diagnostic alone is **not**
a full-remainder bound. The scalar recurrence instead covers all residual terms
on the entire rectangle and yields the approximately 3.66% bound above.

The 78-step critical orbit returns closer to zero, but its bound at the same
viewport is much worse. A closer return does not guarantee a better certified
bound at a fixed viewport; a selector must check residuals as well as proximity.
A large conservative bound does not establish the actual error or visual
quality. These results do not prove 39 is the optimal return or that the 78-step
return lacks a useful smaller window.

The 80-digit interval calculation encloses `eta_39` between
`0.03661257984797365084` and `0.03661257984797365085`, strictly below `0.04`.
A separate 512-digit interval run encloses every critical iterate before 3085
inside radius 2, and the 3085th modulus between `2.99674121021896813694` and
`2.99674121021896813695`, with `abs(c) < 2`. Under the standard escape criterion,
the exact-decimal fixture meets the disconnected-only scope. This is stronger
than finite nonescape or an unconstrained high-precision point estimate.

The fixture distinguishes ordinary high-precision computation from outward
interval checks. These are independent numerical checks with their own software
trust boundary, not a Lean-checked instantiation of the decimal fixture. Lean
checks the general exact-real identities and conditional estimates. The binary64
image remains a sampled rendering at the rounded parameter.

## Formal scope and open research

The new modules separate actual return expansions (`JuliaCriticalReturn`),
whole-window bounds (`JuliaCriticalZoom`), and parameter continuity of a fixed
nondegenerate scale branch (`JuliaCriticalScale`). The formal theorem inventory
is in [`formal/README.md`](../../formal/README.md).

Continuity of a **fixed return branch** does not make a discrete return selector
continuous. The [follow-up](julia-critical-zoom-followup.md) now gives a
largest-admissible-window theorem, a numerical selector, sampled moving-camera
and switching tests, and an explicit rendering error contract. General visual
quality, unresolved escape, continuous parameter-segment tracking and runtime
performance remain in #310. The exact expansion does not construct
a polynomial-like restriction, prove a conjugacy of Julia sets, establish
infinite self-similarity at zero, or optimize the aesthetic result.

[Tan Lei's Mandelbrot/Julia similarity theorem](https://math.univ-angers.fr/~tanlei/papers/similarityMJ.pdf)
concerns a different precise local asymptotic statement near Misiurewicz
parameters. It is relevant context, not a theorem established by these finite
return identities, nor proof that the rounded fixture parameter is Misiurewicz.

Any eventual shared zoom policy or validity state belongs in `runtime-core`
under ADR 0001. The current Julia Controls zoom clamp and default renderer budget
do not implement this fixture. This work changes no Physics, Map metric,
ColorIntent, Player contract, or training gate. Related landmark work in
#258–#260 remains distinct. The follow-up issue stays open after the foundational
proof PR.
