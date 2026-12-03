# Moving landmark charts and reacquisition

Research for #322, with #324 (conditional local inverse-chain certificates) and
#337 (fixed-initialization native landmark chart) as the implementation context.
This standalone diagnostic does not change the runtime, editor, file format, or
existing guards. It uses the preserved Lateralus recovery fixtures, so it is
stacked on the recovery branch rather than changing the native GUI PR.

## 1. A local disk can move

Let f_c(z)=z²+c, let p₀ be a marked repelling fixed point and let
pᵢ²+c=pᵢ₋₁ for 1≤i≤N. A state includes the whole chain or an equivalent local
sign word. If a is an initialized nonzero root and the radicand changes by
at most d<|a|² on a parameter disk, the analytic continuation is

    b = a sqrt(1 + Δ/a²),

using the square root with positive real part. For |Δ|≤d,

    |b-a| ≤ B(a,d) = d / ( |a| (1 + sqrt(1-d/|a|²)) ).

Indeed, factor b²-a² and use Re sqrt(1+Δ/a²)≥sqrt(1-d/|a|²).
The strict disk test excludes zero, so the branch remains in the open
half-plane around a and nearest-root selection at the endpoint is unique.

If the complete parameter subpath lies within radius r of c₀, use

    D₀ = B(2p₀-1,4r)/2,
    Dᵢ = B(pᵢ,Dᵢ₋₁+r).

The first formula follows from (2p₀-1)²=1-4c. At each inverse level the
radicand difference is bounded by parent displacement plus parameter
displacement. Require 2(|p₀|-D₀)>1 for repulsion. All tests are about the
enclosed subpath, not just its endpoint. The diagnostic uses a stricter
half-radius test and padded binary64 arithmetic; those paddings are
operational guards, NOT justified outward-rounding certificates.

When a step passes, select roots parent-first, check the complete chain,
and use that endpoint as the next chart center. If the guard is
inconclusive, subdivide the *known* parameter path, not a guessed
replacement path. The program's input is explicitly a polygonal
interpolation of recorded samples. Rejections do not install a partial
state for the original interval (the work counters can include substeps
of that failed interval).

### Mathematical scope

For finite depth, a continuous compact path along which the chosen fixed
point stays simple/repelling and no selected inverse root is zero has a
unique analytic path lift given its starting chain. This follows by
successive local implicit-function germs and compactness; existence along
a specified path is not a globally single-valued branch. The disk recurrence
gives a concrete sufficient local construction and can be made arbitrarily
fine away from singularities in exact arithmetic. The conclusion is
conditional on avoiding the selected degeneracies, and gives no uniform
depth-independent numerical step bound.

The exact potential collision locus is especially simple to describe. Let
P₀(c)=0 and Pₖ₊₁(c)=Pₖ(c)²+c. If an inverse level pₖ is zero then
Pₖ(c)=p₀(c) and Pₖ₊₁(c)=Pₖ(c). Thus all such finite-depth collisions
lie among the zeros of P_{N+1}-P_N (degree 2^N), in addition to the fixed-point
discriminant c=1/4 for anchor continuation. This relation contains other
cases too, so not every root is a collision of the selected chain. A critical
orbit landing on a repelling cycle is a Misiurewicz parameter on the
Mandelbrot boundary. In particular, a generic crossing of the Shore is
not itself a reason to discard a finite analytic inverse chain. Anchor
neutrality, the chosen chart, conditioning and visual validity are
separate restrictions. No enumeration of the exponentially many
discriminant roots is needed to apply a local guard.

## 2. Evidence on the original shot

Run from a checkout with Node:

    node docs/research/landmark-atlas/study.mjs > /tmp/landmark-atlas.json

The script checks the exact Git blob identities of the three input JSONs,
then runs the same deterministic function used to generate results.json.
No package dependencies. Floating-point details can vary across JS engines.
Assertions check the substantive outcomes, not exact cross-platform
roundoff. The recorded original and 1e-4 smooth perturbation both use the
same 251-level initial cache from the historical offline-selected shot.
Neither is a test of causal visual selection.

| Quantity | Recorded | Perturbed |
|---|---:|---:|
| Original samples accepted | 2031/2031 | 2031/2031 |
| First fixed-center endpoint disk rejection (zero-based index) | 72 | 72 |
| Accepted substeps | 2479 | 2480 |
| Subdivisions | 449 | 450 |
| Maximum substeps in one original interval | 83 | 84 |
| Minimum sampled anchor multiplier modulus | 1.420776703 | 1.420778188 |
| Maximum endpoint discrepancy vs stored offline reference | 5.7220e-16 | 6.7132e-16 |
| Total local sign-bit changes | 22 | 22 |
| Samples outside current marked Scale/Twist chart | 262 | 262 |

The fixed-center comparator uses only the endpoint radius, so it is a
necessary test for that comparator's guard, not a claim of full-path
acceptance for the earlier samples. The historical path tracks its
original continued anchor, not necessarily the #337 marked fixed-point
anchor. The test is not an import into native Scale/Twist authoring. The
reported minimum root and multiplier are sampled diagnostic values, not
machine-certified minima. No timing, shader-pixel accuracy, held-out
performance, or visual-feature claims are made.

## 3. A checkpoint needs a branch word, not 251 coordinates

At a given c, store one sign bit for the fixed-point square root and one
for each inverse square root. Define the principal root convention
independently of signed zero. Decode parent-first. The sign word is local
to that c and must change when a continued root crosses its principal cut.
When importing a pre-existing chain, encode against the reconstructed
parents and check agreement at every level. For a chain produced by the
same deterministic evaluator, the selected signs directly reproduce the
values. This is not reconstructing ancestors from a rounded deepest
endpoint, which #322 showed to be ill-conditioned.

For depth 250 the 251 bits occupy 32 packed bytes, versus 4,016 bytes for
251 binary64 complex levels. A simple binary checkpoint with c and an
8-byte time/index adds 24 bytes to either representation; metadata and
provenance are additional. For the recorded shot, 18 checkpoints
(every 120 samples and the terminal sample) decode with zero observed
complex-coordinate discrepancy at all levels. Replay checks 2014 samples (all non-checkpoint samples plus the terminal
checkpoint) with zero observed
discrepancy against uninterrupted continuation. The perturbed run also has
zero observed checkpoint and replay discrepancy. This is same-evaluator
determinism, not cross-platform bitwise or exact-arithmetic certification.

A native design could compile the ordered chart itinerary on Check path or
export, then seek from nearby checkpoint words. Key the derived cache to
initial identity, resolved path/source preparation, evaluator and precision
versions; discard it when these change. A checkpoint is not independent
authored intent. For arbitrary between-sample seeks the compiled trajectory
must supply the actual partial path or a justified enclosure; interpolating
camera endpoints alone changes the branch semantics.

## 4. Gap recovery with a justified path enclosure

If a renderer drops frames but c updates remain available, keep the
tracker advancing independently. If tracking updates themselves were
missed, replay the retained parameter path from a checkpoint. If the
whole missed path is known to lie in a sufficiently small disk, the
same disk guard can resume directly without replaying. In live use an
integrated speed bound, e.g. r≤V_max Δt, would be one sufficient way to
obtain such an enclosure; the bound must cover the actual path and
uncertainty, not only endpoint displacement.

We simulated disjoint missed intervals in the recorded polygonal path,
using the actual maximum distance of its vertices from the last c and,
separately, total polygonal arc length as enclosure radii. The vertex
radius encloses each entire chord by convexity. These radii use retained
historical data and are NOT information available in a completely
unobserved live gap.

| Gap (original 60-Hz frames) | Tested | Disk accepted | Length accepted |
|---:|---:|---:|---:|
| 1 | 2030 | 1981 | 1981 |
| 10 | 203 | 154 | 151 |
| 60 | 33 | 22 | 21 |
| 300 | 6 | 3 | 3 |

Every accepted gap in both fixtures agrees at all levels and sign bits
with the stepped reference. The others are inconclusive and require
replay, a tighter justified enclosure, or explicit loss. Rejected direct
checks do not prove that the landmark disappeared. These counts are not
an estimate of real-world tracking reliability.

## 5. A counterexample inside the marked Scale/Twist chart

There is a specific depth-three monodromy obstruction, not just the
fixed-point branch exchange at c=1/4. Let c* be the real root of

    c³ + 2c² + 2c + 2 = 0,

approximately -1.5436890126920761. Then P₃=-P₂ because
P₃+P₂=c(c³+2c²+2c+2), and f_c(P₃)=P₃. At c*, the marked fixed point
is p₀=P₃=-P₂, p₁=-p₀=P₂, p₂=c*, p₃=0. The first three levels
(p₀,p₁,p₂) have analytic germs there. Differentiate:

    p₀' = 1/(1-2p₀),
    p₂' = (-p₀'-1)/(2p₂).

The root c* lies in (-1.55,-1.54), so p₀< -0.83 and p₂'<0.46.
Thus q(c)=p₂(c)-c has a simple zero at c*: q'(c*)=p₂'(c*)-1≠0.
For a sufficiently small positive loop around c*, q winds once around
zero and p₃ changes sign. The fixed point remains repelling and the
loop can stay inside |c|<2 and the marked Scale/Twist chart. This is a
conventional analytic argument, not a new Lean-checked theorem.

The numerical experiment uses a 12-edge polygon of radius 0.04.
The depth-three endpoint starts at [0,0.14857925664035943], becomes
[0,-0.14857925664035943] after one loop, and returns to
[0,0.14857925664035943] after two. The packed local word
changes from 05 to 0d; the parameter
returns exactly to its start. All 48 accepted substeps of the first loop
pass the operational guards. A direct guard using the whole loop's
enclosure refuses it. An endpoint-only step with radius zero silently
returns the wrong branch (endpoint discrepancy 0.297158513).
A path aimed at the collision is rejected within the finite subdivision
budget. No proof that a guard failure always indicates an actual collision.

Consequently even a globally consistent fixed-point chart cannot make
all inverse landmarks globally single-valued. Two different c paths
can share endpoints but transport a landmark to different sheets.
No endpoint-only automatic reacquisition algorithm can promise the same
mathematical identity after a gap that may contain such a loop. A known
simply connected collision-free domain with continuation throughout, or a
certified path enclosure/homotopy, provides sufficient extra information.

## 6. Separate mathematical recovery from visual reacquisition

For authored choreography, the preceding path-lift/cache approach can
recover the original mathematical identity after arbitrary timeline
seeks, provided the actual resolved path is available and accepted. For
live control, run the tracker on the parameter/control stream, not the
renderer clock. Preserve the last trusted state; retry against a buffered
path or a justified enclosure. If that fails, declare loss and retain a
visually smooth camera fallback without calling a new root the old one.

Visual reassociation after a truly unknown path is a different problem.
Use a predicted landmark region from the last valid trajectory plus
renderer-consistent local image/geometry descriptors; require a
distinctive candidate and a confidence separation from alternatives.
Retain the user's explicit identity or mark an accepted visual
reassociation as a new binding. The current evidence does not establish
such a descriptor or threshold. Deep distinct chains can share rounded
endpoints; identifying the visual subject does not reconstruct all
ancestors. The recorded cache provenance and existing #324 results
make this distinction important.

Next implementation seam: replace the fixed-initialization guard in #337
with a reusable moving-chart step and deterministic branch-word checkpoint
compiler. Keep existing format interpretation intact via an explicit
new representation if needed. Supply path enclosures from the actual
compiled Map and Drive trajectory (e.g. restricted Bernstein hulls and
interval-enclosed spectral inversion), NOT just more samples. Justify
arithmetic/uncertainty bounds, cache validity, and explicit loss handling;
measure runtime cost, including the largest observed 83/84-substep
intervals. Use a renderer study with held-out shots for visual
reassociation. Do not enable general live tracking from this diagnostic.

## References

- PR #324 and its research note, `docs/research/322-causal-spiral-tracking.md`
  on its research branch: local germs, finite-step bounds and information limits.
- PR #337: native fixed-center inverse catalog and sampled resolved-path checks.
- `docs/research/lateralus/point-of-interest-processors.md`: historical batch,
  offline-selected cache, and forward-tracking evidence.
- Standard implicit-function and monodromy theorems; see Gardner's
  Complex Analysis notes, IX.3 (Monodromy Theorem),
  https://faculty.etsu.edu/gardnerr/5510/notes/IX-3.pdf .
- Misiurewicz polynomials and dynamical units, part II,
  https://doi.org/10.1007/s40993-024-00539-0 .
