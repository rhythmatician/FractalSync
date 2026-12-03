# Continuous-space and parameter enclosures

Issue #283, continuing merged PR #365. The completed calculation excludes both
finite signed layers from the entire **98-segment, radius-0.0002 reference route
tube at every parameter on the modest morphology loop**. This is a conventional
interval calculation for the exact-real model defined below. The generic Lean
passage theorem separately has explicit local Lipschitz hypotheses. Neither
result assigns heuristic field values to Euclidean distances.

## Defined real model

`morphology_enclosure.py` uses the displayed decimal fold widths, Julia transverse
constant, Menger offsets and terminal translation as exact rational constants.
The native chart uses the positive real square root
`rho = sqrt(Cy^2+Cz^2)`, `Cx = 2*ax-(k+1)*rho*r/(k-1)`, and
`Size = k*rho^2*(1+r^2)/(k-1)^2`. The frozen camera/path coordinates are the
exact decimals in the referenced JSON files. Two parameter domains are tested:
the displayed Cartesian `(k,r)` rectangle padded outward by `1e-14`, and the
exact ellipse traced by the modest native-coordinate loop. The fixed-eye ball
passes over the full rectangle. The complete route passes over the ellipse;
the full-rectangle route calculation remains inconclusive. This is an explicit
real model, not an error bound for the compiled shader's IEEE operations.

The camera tube radius is `0.0002` world units, or 0.1% of the sampled spatial
box's half-extent `0.2`. It is a narrow existence certificate. A maximum or wide
camera clearance has not been established.

## Enclosure argument

All interval endpoints are integers in units of `2^-128`. Addition, multiplication,
division and square root round outward using integer floor, ceiling and `isqrt`.
Floating-point conversions are confined to display fields in the report.

Each spatial subsegment and its whole radius-R camera tube lie in the ball about
the segment midpoint of radius `R + ||b-a||/2`. Replacing the midpoint by a stored
dyadic center adds the complete rounding-error norm to the radius.

For the outer map, the fixed-width coordinate fold is globally nonexpansive.
On a folded ball of center norm `d` and radius `r<d`, the radial map

\[
 A_K(y)=\max(1,K/\|y\|^2)y
\]

has spatial Lipschitz bound `max(1,K_hi/(d-r)^2)`. Its active and inactive formulas
agree on their interface. Changing K at the center contributes at most
`delta_K/d`; translation uncertainty and center-rounding errors are also added.
The parameter interval is conservatively reused at every iteration, so the
enclosure includes every orbit having one fixed parameter in that interval.

Every accepted cell excludes the `1e-30` radius floor and the outer bailout
before every required step. It reaches both depths 11 and 12 for all enclosed
points and parameters. The accumulated scale is positive. With terminal offset
zero, terminal nonzero values therefore exclude zeros of the signed layers.

The inner absolute-value, sorting and conditional-reflection maps are
nonexpansive; each affine step multiplies the radius by three. Every feasible
stopping count from zero through five contributes an interval. A zero-free hull
of all those intervals safely excludes every possible stopped value. An
inconclusive cell is subdivided or reported as unknown.

### Why the stopping branches matter

The complete stopped terminal field is discontinuous at some guard boundaries.
For preprocessed `z=(s,s,s)` with `s=10/sqrt(3)`, stopping at count zero returns
`s-mx`. Approaching radially from inside the guard executes one iteration and
has limiting value `s-(2*mz+mx)/3`. For this preset the jump is exactly
`(2/3)*(1.4898-1.10202) = 0.25852` before the positive outer normalization.

This ordinary derivation shows why a single fixed-count Lipschitz bound cannot
be used across the stop guard. It does not by itself prove a visible temporal
artifact. The interval routine includes all feasible counts explicitly.

## Completed results and the inconclusive rectangle

| Object | Parameter domain | Result |
| --- | --- | --- |
| Radius-0.0002 ball about the fixed eye | Padded reference point | Both layers excluded. |
| Entire 98-edge, length-0.61166 reference polyline tube | Padded reference point | Both layers excluded over all 98 segment tubes. |
| Radius-0.0002 ball about the fixed eye | Entire modest `(k,r)` rectangle | Both layers excluded after 3,385 enclosure evaluations, with 1,693 accepted leaves. |
| Entire 98-edge reference polyline tube | Entire modest `(k,r)` rectangle | Inconclusive: 59 edges pass, then edge 59 (zero-based) reaches its 100,000-evaluation budget with 19 unknown or unprocessed cells. |
| Entire 98-edge reference polyline tube | Exact modest native ellipse, `a=b=0.015` | Both layers excluded over all 98 segment tubes; 105,441 evaluations, 37,450 accepted leaves, 30,639 disjoint parameter boxes pruned, zero unknowns. |

The final result is recorded in
[`morphology_enclosure_route_modest_loop.json`](evidence/morphology_enclosure_route_modest_loop.json).
It covers every route point at every loop parameter, rather than only the
particular camera/phase pairing in the traversal movie. Any continuous timing
of a camera center along this exact polyline therefore retains the stated
radius within this model. Spatially smoothing its corners changes the route
and needs a new enclosure.

The unsuccessful rectangular sweep is preserved in
[`morphology_enclosure_route_modest.json`](evidence/morphology_enclosure_route_modest.json).
It evaluated 715,829 cells before stopping after the 60th edge attempt. Budget
exhaustion does not establish a collision. The ellipse is a smaller parameter
set, so its success also does not settle the rectangle.

The route reaches the center of a forward boundary-layer cell, `0.003125` inside
the sampled box. It takes a lateral detour and is not a certificate through a
visually identified window or arch.

### Why the exact loop is cheaper to check

The animation is defined by

\[
k(s)=1+(k_0-1)(1+a\sin(2\pi s)),\qquad
r(s)=r_0+b(1-\cos(2\pi s)).
\]

For the exact decimal constants recorded in the motion specification,

\[
u=\frac{k-k_0}{(k_0-1)a},\qquad
v=\frac{r-r_0-b}{b},\qquad u^2+v^2=1.
\]

`NativeEllipse.may_intersect` encloses this polynomial expression with outward
interval arithmetic. A parameter box is discarded only if its enclosure
excludes 1. Every point on the ideal loop remains covered; no sampled
trigonometry or approximate phase classification is involved. The remaining
boxes still receive the same whole-spatial-ball orbit enclosure, including all
feasible terminal stopping branches.

The ellipse constants are `k0=1.1268922430225832`,
`r0=0.022578768943496443`, and `a=b=0.015`. The implementation encloses these
decimal values at its dyadic precision. This does not assert that floating-point
shader uniforms lie on the exact ellipse.

## Verification and provenance

The JSON files record the exact integer parameter bounds, camera radius, input
hashes and subdivision results. `morphology_enclosure_checks.py` independently
checks primitive endpoints against `Fraction`, terminal values for all six
stopping counts, segment-tube containment, both outer radial branches and
general orbits using a separate 160-digit `Decimal` evaluator. A constructed
exact depth-11 wall point is correctly rejected. These finite regression checks
support implementation review; they do not prove the interval program.

The independent ellipse tests retain 272 exact rational circle points and
4,352 child boxes containing those points, reject 28 disjoint neighborhoods,
and check that an on-ellipse guard failure cannot be pruned as an empty domain.
The final full-route report records the enclosure source, motion specification,
and route source hashes. The independent arithmetic report records the enclosure,
check-script, and motion-specification hashes. The final loop certificate and arithmetic checks were replayed
from the recovered source before publication; all report content agreed except
elapsed time. The earlier rectangular report predates source-hash metadata and
is retained as a historical inconclusive run, not a claim of a new replay.

## Reproduce

From the repository root:

```sh
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_enclosure_checks.py
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_enclosure.py --target eye --amplitude static
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_enclosure.py --target route --amplitude static
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_enclosure.py --target eye --amplitude modest
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_enclosure.py --target route --amplitude modest
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_enclosure.py --target route --amplitude modest --domain loop
```

The argument establishes zero avoidance for specified finite geometry, routes
and parameter domains when every reported cell succeeds. Global free-space
topology, shader floating-point correctness and conservative sphere-tracing
distances remain outside its scope.
