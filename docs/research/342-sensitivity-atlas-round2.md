# Sensitivity atlas, round 2: certified exterior corridor

Research increment for [#342](https://github.com/rhythmatician/FractalSync/issues/342)
and [draft PR #346](https://github.com/rhythmatician/FractalSync/pull/346).
The [mathematical construction](342-sensitivity-factor-atlas.md) gives the
conventional proofs, interval arithmetic, runtime evaluator, and adoption limits.

## Result

The combined builder certifies the entire Cartesian rectangle

\[
\Omega=[-12,-3]\times[-1/4,1/4]
\]

with the same 2% residual target and the same numerical search budgets as the
failed first-round corridor experiment. It uses 10 accepted leaves, no unresolved
leaves, and 196 continuously enclosed boundary segments. Its largest upward-rounded
residual bound is

\[
1\le \frac{k(c)}{|B(c)|}\le1.0198521785391315
\qquad(c\in\Omega).
\]

Here \(k\) is the maximum labelled Julia-point parameter response and
\(B=A'\) is the response of the genuine Julia point
\(A\mapsto-p\mapsto p\). The mathematical value certificate covers the whole
rectangle, including its interior. The 257 real-axis query checks are separate
runtime diagnostics; they do not establish the enclosure.

The earlier builder certified 0.390625% of this same rectangle and refused every
real-axis query, including \(c=-10\). The new artifact accepts all 257 diagnostic
positions and \(-10\). Replaying every saved boundary certificate succeeds and
preserves the serialized artifact, the diagnostic query results, and the center
jet exactly.

![Certified tile coverage for the original and combined builders](342-sensitivity-atlas/round2/coverage.svg)

The green rectangles are accepted whole tiles. Gray rectangles are unresolved.
The figure is generated from the saved leaf bounds, with vertical scale enlarged
for readability. A fully green rectangle is a coverage result for this exterior
strip; it is not evidence of near-Shore coverage.

## Controlled construction comparison

All cases use the same Cartesian rectangle, 2% residual target, maximum 16 leaves,
tile depth 6, boundary depth 8, 64 attempted boundary segments per tile, 127
evaluated inverse prefixes per edge search, and address depth 12. The prefix
budget counts prefixes, not the arithmetic performed inside each prefix.

| Case | Enclosure | Refinement | Whole-tile guard | Accepted / unresolved | Covered area | Build time |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Legacy | Direct boxes | Depth first | Common disk | 4 / 12 | 0.390625% | 50.03 s |
| Fair | Direct boxes | Largest area first | Common disk | 0 / 16 | 0% | 40.83 s |
| Motion | Direct boxes | Largest area first | Varying disks | 0 / 16 | 0% | 65.30 s |
| Taylor | Centered Taylor | Largest area first | Common disk | 14 / 2 | 87.5% | 211.73 s |
| Combined | Centered Taylor | Largest area first | Varying disks | 10 / 0 | 100% | 364.63 s |

The [complete comparison](342-sensitivity-atlas/round2/comparison.json) retains
configurations, failed coverage, construction counters, query diagnostics, and
per-case replay status. Construction times are individual native x86-64 Linux
release runs using Rust 1.100.1, not repeated isolated performance measurements.
Some compilation and test work overlapped the construction runs. They demonstrate
the cost scale and should not be interpreted as a precise speed ratio.

Scheduling alone does not repair interval overestimation. At the fixed leaf
budget, distributing direct-box work evenly produces 16 unresolved depth-two
tiles. The varying-disk guard alone also leaves them unresolved. These failures
remain in the checked-in comparison.

Adding Taylor enclosures while retaining the original whole-tile guard reaches
87.5% coverage. Adding the varying-disk guard then reaches 100% with fewer leaves.
This comparison attributes most of the measured coverage gain to tighter
enclosures and the remaining gain to the less restrictive, separately justified
whole-tile guard. It does not establish that largest-area-first scheduling is
always optimal; a Taylor-plus-depth-first case is not part of this experiment.

### Construction cost and runtime representation

The combined build makes 382 certificate calls and evaluates 21,671 inverse
prefixes, compared with 961 calls and 19,667 prefixes for the legacy run. Fewer
certificate calls therefore do not imply less arithmetic. Centered Taylor bounds
propagate additional derivatives, and unsuccessful coarse searches can be costly.
The successful construction took about six minutes; complete saved-evidence
replay took another 33.12 seconds.

The prepared combined atlas occupies 960 bytes for its tile data, versus 1,536
bytes for the incomplete legacy artifact. Its separate evidence JSON is 84,038
bytes. These figures exclude shared code and allocator overhead. The evidence
stays offline; a prepared query still performs tree membership and one analytic
jet evaluation, with no rational arithmetic or inverse-address search.

This round does not supply a new warm-query or full-Physics speed comparison.
The earlier local native timings remain in the first-round report, with their
different-field and different-domain limitations. This construction result
cannot be interpreted as a measured whole-visualizer speedup over the SDF.

## Why the new bounds work

Direct interval propagation treats the response and its analytic normalization
too independently as the parameter varies. The new method expands each
normalized branch \(W=V/B\) around the parameter-box midpoint:

\[
W(c)=W(c_0)+(c-c_0)W'(c_0)+R(c),\qquad
|R(c)|\le\tfrac12|c-c_0|^2\sup_{\rm box}|W''|.
\]

Center coefficients enclose all genuine address tails. The remainder is bounded
over the whole box. The implementation intersects this Taylor upper bound with
the original direct upper bound and accepts only a complete address cover. It
can tighten derivative caps using an already established complete-cover upper
bound; it never assumes the requested tolerance in order to prove that tolerance.

A separate whole-tile improvement removes an unnecessary shared-disk condition
from the maximum-modulus premise. Each parameter may use its own invariant disk,
provided one consistent inverse-root sheet and a uniform contraction bound exist
over the tile. The stronger shared-disk guard still applies to numerical tail
propagation on every boundary box. This distinction admits the broad tile as a
holomorphic-family domain while retaining conservative arithmetic enclosures.

Largest-area-first scheduling then distributes the finite leaf budget across
unresolved tiles. It changes which tiles are refined, without changing the
acceptance criterion or treating an unresolved region as covered.

## Verification and compatibility

All 205 Rust library tests pass with both `experimental-sensitivity-atlas` and
`experimental-operational-field` enabled. The architecture guardrail and canonical
surfaces gate pass. New regressions exercise the larger local box, off-axis
finite-preimage witnesses, conjugation, both independent domain inequalities,
finite-budget scheduling, full-edge Taylor construction and replay, exact JSON
parameter round trips, the saved full-corridor certificate, and legacy artifact
loading. Finite witnesses test implementation behavior; complete
address bounds supply acceptance.

Artifact version 2 records the enclosure, refinement order, and motion guard.
Version-1 files retain the original algorithms when the fields are absent.
Certificate replay uses the original configured tolerance, because Taylor work
depends on that target, then independently verifies that the computed upper
bound is no larger than the saved exact bound. An altered smaller bound remains
an error. Work counters are reported construction metadata, not separately proved
claims about the complete historical execution.

The atlas feature also enables exact binary64 JSON round trips. The aggregate
report check exposed a one-ULP change in a parsed floating-point bound under the
default parser. The fix preserves original parameter endpoints and tolerances
before rational reconstruction, and a saved-artifact regression exercises the
affected endpoint. Exact rational certificate bounds remain serialized as strings.

## What this establishes, and what remains

One analytic response factor supplies a uniformly accurate value approximation
through this entire exterior corridor. The atlas can therefore store coverage
and error evidence without storing a dense fitted residual surface there. Every
accepted tile evaluates the same analytic function, so this region has no seams
between independently fitted formulas.

The certified rectangle stops at \(\Re c=-3\). It does not reach the Shore near
\(-2\), and it proves nothing about crossing the Shore or covering interior
components. The use of second and third derivatives inside the certifier bounds
values of individual holomorphic branches; it does not prove derivative fidelity
for their maximum, whose maximizing address can change. Coherent runtime jets
remain derivatives of the analytic operational approximation.

These conventional mathematical arguments and tested rational intervals are not
new Lean proofs. The stated value bounds also exclude binary64 analytic-evaluation
error. Browser bindings, an adopted Physics profile, time-dependent floor work,
and trajectory or render comparisons remain future integration work. The signed
Shore authority and current log-bowl behavior are unchanged by this opt-in feature.

## Reproduce

```sh
cargo test --locked -p runtime_core --release --features experimental-sensitivity-atlas,experimental-operational-field --lib
cargo run --locked -p runtime_core --release --features experimental-sensitivity-atlas --example sensitivity_atlas_refinement -- tmp/sensitivity-atlas-round2 all --replay
```

The optional `--replay` replays the combined case when selecting `all`, or the
selected case when running one case. Each completed case is saved immediately.
For separate runs, use `legacy`, `fair`, `motion`, `taylor`, and `combined`, then:

```sh
cargo run --locked -p runtime_core --release --features experimental-sensitivity-atlas --example sensitivity_atlas_refinement -- tmp/sensitivity-atlas-round2 --summarize
```

Summarization requires five compatible completed reports and matching artifacts.
It preserves each case's replay status and does not itself replay certificates.
The original `sensitivity_atlas_probe` explicitly retains the first-round
algorithm choices for its local, multiplier, corridor, and warm-query comparison.

To regenerate the figure from the checked-in data, use the project's Python
environment with `matplotlib` available:

```sh
.venv/bin/python docs/research/342-sensitivity-atlas/round2/plot_coverage.py
```
