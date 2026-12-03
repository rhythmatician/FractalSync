# Continuous-space and parameter enclosures

Issue #283, continuation PR #365. The generic Lean passage theorem has explicit
local Lipschitz hypotheses. This experiment separately verifies zero exclusion
for the actual stopped finite field, using outward arithmetic and direct orbit
enclosures. It does not assign heuristic field values to Euclidean distances.

## Defined real model

`morphology_enclosure.py` uses the displayed decimal fold widths, Julia transverse
constant, Menger offsets and terminal translation as exact rational constants.
The native chart uses the positive real square root
`rho = sqrt(Cy^2+Cz^2)`, `Cx = 2*ax-(k+1)*rho*r/(k-1)`, and
`Size = k*rho^2*(1+r^2)/(k-1)^2`. The frozen camera/path coordinates are the
exact decimals in the referenced JSON files. The verified parameter domain is
the entire displayed Cartesian `(k,r)` rectangle, padded outward by `1e-14`.
It contains the ideal smaller native-coordinate loop. This is an explicit real
model; it is not an error bound for the compiled shader's IEEE operations.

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

## First completed enclosures

| Object | Parameter domain | Result |
| --- | --- | --- |
| Radius-0.0002 ball about the fixed eye | Padded reference point | Both layers excluded. |
| Entire 98-edge, length-0.61166 reference polyline tube | Padded reference point | Both layers excluded over all 98 segment tubes. |
| Radius-0.0002 ball about the fixed eye | Entire modest `(k,r)` rectangle | Both layers excluded after 3,385 enclosure evaluations, with 1,693 accepted leaves. |

The route reaches the center of a forward boundary-layer cell, `0.003125` inside
the sampled box. It takes a lateral detour and is not a certificate through a
visually identified window or arch.

The JSON files record the exact integer parameter bounds, camera radius, input
hashes and subdivision results. `morphology_enclosure_checks.py` independently
checks primitive endpoints against `Fraction`, terminal values for all six
stopping counts, segment-tube containment, both outer radial branches and
general orbits using a separate 160-digit `Decimal` evaluator. A constructed
exact depth-11 wall point is correctly rejected. These finite regression checks
support implementation review; they do not prove the interval program.

## Reproduce

From the repository root:

```sh
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_enclosure_checks.py
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_enclosure.py --target eye --amplitude static
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_enclosure.py --target route --amplitude static
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_enclosure.py --target eye --amplitude modest
.venv/bin/python docs/research/pseudo-kleinian-lean/morphology_enclosure.py --target route --amplitude modest
```

The argument establishes zero avoidance for specified finite geometry, routes
and parameter domains when every reported cell succeeds. Global free-space
topology, shader floating-point correctness and conservative sphere-tracing
distances remain outside its scope.
