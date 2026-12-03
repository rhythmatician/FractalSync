# Coherent shells and finite recursive neighborhoods

Continuation of the [initial formalization](README.md), on the same draft PR #360.
The question is whether a shell can preserve recursive openings while retaining
enclosure. A fixed world-coordinate field offset obstructs exact wall transport;
this continuation constructs a coherent alternative and tests it at matched
foreground coverage.

## Checked terminal-offset construction

Let `h` be the finite terminal geometry, `epsilon` an offset seed, and `Lambda_N`
the product of executed scales. Define

    epsilon_N(x) = epsilon(T^N x) / Lambda_N(x)
    F_N(x) = (h(T^N x) - epsilon(T^N x)) / Lambda_N(x).

`PseudoKleinianShell.offset_sequence_iff` proves that this offset family is
exactly the unique sequence with depth-zero seed `epsilon` and recurrence

    epsilon_(N+1)(x) = epsilon_N(T x) / k(x).

The shell has exact one- and multiple-stage covariance:

    F_(N+1)(x) = F_N(T x) / k(x)
    F_(N+m)(x) = F_N(T^m x) / Lambda_m(x).

With positive scales along the executed stages, zeros and both signed sides
transport exactly. At a fixed point, the offset is `epsilon(x*)/k(x*)^N`.
A depth-independent covariant offset must vanish at an expanding fixed point,
even if it varies with position elsewhere. These are statements about field
offsets; they do not identify physical wall thickness.

For the rendering experiment the seed is a single uniform scalar, applied to
the terminal geometry before division by the accumulated scale. This produces a
point- and depth-dependent world-coordinate field offset without adding a spatial
offset texture or per-feature controls. The comparison still changes outer depth.
It supplies no fixed-depth self-similarity or infinite-depth convergence theorem.

## Checked margins on a whole ball

`PseudoKleinianDomain` defines the signed axis margin

    negative fold: -a-u
    middle fold:    a-|u|
    positive fold:  u-a.

If a ball radius is strictly smaller than each margin at its center, every point
in the ball has the same strict fold states. The proof uses unit axis projections
and the actual ambient norm. The scalar test connects to `InAxisBranch` and the
three-axis result connects to `InBranch` from the existing fold module.

For an orthogonal affine fold `Qx+t`, the folded radius over a closed ball of
radius `r` centered at `p` is bounded by

    ||Qp+t||-r <= ||Qx+t|| <= ||Qp+t||+r.

Consequently, `r < ||Qp+t||` and `||Qp+t||+r < R` keep the whole ball away from
the inversion center and strictly inside the active-inversion sphere of radius
`R`. The lemma proves positivity and the squared-radius inequality required by
the ideal regular branch. Shader-floor and bailout arithmetic are separate.

## Checked finite inverse patches

`PseudoKleinianPatch` proves the actual inverse branch `G` has the exact secant
identity, away from its inversion center `C`:

    dist(Gx,Gy) = K*dist(x,y)/(dist(x,C)*dist(y,C)),     K=R².

Let `p` be a supplied fixed point of `G`, `d=dist(p,C)`, and `0<=r<d`. If

    q = K/[d*(d-r)] < 1,

then the entire closed ball of radius `r` is inverse invariant. Every point in
it satisfies

    dist(G^n(x),p) <= q^n*dist(x,p),

and its inverse iterates converge to `p`. This bound concerns radial distance
to the fixed point. A separate two-point estimate gives Lipschitz constant

    L = K/(d-r)².

Calling the map a contraction of all pairs requires the stronger condition
`L<1`; the module proves that strict contraction separately. It also packages
the bound as an actual `LipschitzOnWith` result.

`PseudoKleinianDomain.inverse_iterates_in_regular_domain` combines inverse
invariance with the explicit axis and radial margins. Every inverse iterate
then satisfies the same strict fold tests and active-inversion conditions.
This establishes a finite neighborhood of the branch, rather than only its
derivative at one point. The ball is not asserted to be forward invariant,
empty of terminal geometry, or traversable by a camera.

## Exact-rational reference enclosures

`patch_bounds.py` isolates the reference scalar root using exact decimal input
parameters and rational bisection. Rational interval arithmetic then encloses the
fixed point, fold margins and inversion radii. Square-root endpoints are checked
by exact rational squaring; floats in the JSON are display values only.
The enclosures describe the exact decimal ideal model. They are not asserted to
contain the binary64/GLSL-rounded model or the earlier SciPy root approximation.

For a radius `r=1/25` ball around the exact reference mark, the checks establish:

| Quantity | Rounded display |
| --- | ---: |
| Smallest strict fold margin at the mark | 0.0674441 |
| Folded radius at the mark | 0.9714567 |
| Inversion radius `sqrt(K)` | 1.0312517 |
| Remaining active-inversion radial margin after `r` | 0.0197949 |
| Distance `d` from the mark to the inverse center | 1.0947271 |
| Radial contraction bound `K/[d(d-r)]` | 0.9210504 |
| Pairwise bound `K/(d-r)^2` | 0.9559807 |

All fold margins exceed `r`. The ball avoids the inversion center and stays below
the original outer bailout threshold; its folded squared radius stays above the
original floor. These are exact-rational Python checks of the ideal formulas,
not a Lean-checked numeric instantiation or a certificate for compiled floats.
The generic finite-neighborhood theorems are checked in Lean; the rational
calculation supplies separate exact-decimal evidence for their hypotheses.

## Checked finite unions of recursive layers

To add structure in the openings without increasing a single field offset,
`PseudoKleinianWindow` defines the actual finite minimum

    W_(N,w)(x) = min over j=0..w of |F_(N+j)(x)|.

The window is nonempty: `w=0` contains one field and `w=1` contains two. Lean
proves nonnegativity and the exact zero-set characterization

    W_(N,w)(x)=0 iff F_(N+j)(x)=0 for some j<=w.

Thus this is a union of the component surfaces. With positive scales along the
added orbit prefix, it retains the recursive law

    W_(N+m,w)(x) = W_(N,w)(T^m x)/Lambda_m(x).

The entire depth range shifts together. A minimum of heuristic fields is still
not a certified distance bound, and this finite union changes the geometry
being rendered. The window's fixed width is not an infinite-depth construction.
The diagnostic shader shares the outer orbit prefix and evaluates the terminal
geometry at each requested depth. Its interpretation requires the full window
to execute; cap and bailout behavior are recorded explicitly.

## Checkpoint verification

The first continuation checkpoint added eight proved declarations in
`PseudoKleinianShell` and four in `PseudoKleinianDomain`. The initial 94
declarations remained unchanged. Its full `lake build --wfail` passed with
2,953 jobs; the unchanged transitive
axiom audit passed for 4,874 project declarations with only `propext`,
`Classical.choice`, and `Quot.sound`. The exact-rational enclosure script and
Python compilation check passed. This proof checkpoint was pushed as `60cdce0`.

The [matched-coverage experiment](SHELL_EXPERIMENT.md) is now complete. A terminal
offset of 0.009333333333333334 gives 89.59% foreground at the reference view,
against 90.09% for the original world offset. It still produces the broad smooth
panels. The exact transport prediction succeeds, including an admitted 20-step
wall chain starting inside the radius-0.04 neighborhood, but the visual
improvement hypothesis fails in this preset. The note records the held-out views,
march refinement, source code and complete evidence.

The completed formal continuation has 27 additional proved declarations:
Shell 8, Domain 5, Patch 10 and Window 4. The PR now contains 121 pseudo-Kleinian
theorem/lemma declarations across twelve modules, including supporting lemmas.
The final full build passed with 2,955 jobs and warnings treated as errors. The
unchanged axiom audit passed for 4,905 project declarations, with the same three
allowed foundations. The package inventory is 2,178 explicit proved declarations
across 188 result modules and fourteen analysis-support modules.

The [depth-window experiment](DEPTH_WINDOW_EXPERIMENT.md) records the subsequent
two-layer construction, selection rule, held-out views and numerical checks.
At 480x320, the selected two-depth reference covers 97.2793% of the screen,
against 90.0885% for the original fixed-offset reference, while preserving
visible lattice openings. Its tighter-march coverage is 96.7227%, with two
unresolved pixels out of 153,600; held-out higher-depth and translated-camera
views retain the effect. This is a finite visual result, not a passage-connectivity
or temporal-stability guarantee.

Reproduce the enclosure calculation from the repository root:

```sh
.venv/bin/python docs/research/pseudo-kleinian-lean/patch_bounds.py
```

The evidence is recorded in `evidence/patch_bounds.json`.
