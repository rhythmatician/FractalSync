# Two adjacent finite depths preserve openings while increasing foreground coverage

Taking the minimum of the zero-offset fields at depths 11 and 12 produces a
substantial improvement over the smooth-panel reference in this preset. The
480×320 reference render covers 97.2793% of the screen with geometry, while
retaining the lattice openings and showing additional structures through them.
The original fixed-world-offset render covers 90.0885%; the original single
zero-offset depth covers 70.1966%.

This is **not a matched-90%-coverage comparison**. The smallest nonzero tested
window already exceeds the target, and no epsilon adjustment or camera change
was used to force a match. A tighter-march check and two held-out views retain
the visible layered openings. This is a useful finite rendering result, not a
proof of infinite detail, free passage through the geometry, or good animation.

![Selected finite depth window and controls](evidence/depth_window_selected_contact_sheet.png)

## Definition and implementation

For the original outer map `T`, accumulated multiplier `Λ_n`, and finite inner
field `h`, define

\[
W_{N,w,\epsilon}(x)
=\min_{0\leq j\leq w}
\left|\frac{\tfrac12h(T^{N+j}x)-\epsilon}{\Lambda_{N+j}(x)}\right|.
\]

The parameter `w` is an inclusive depth span: `w=1` means two terminal fields,
at `N` and `N+1`. Every rendered window uses `ε=0`. The shader computes one
outer orbit and evaluates the unchanged inner field at the selected stages.
It does not recompute the outer prefix separately for every layer. It also does
not include a depth-zero surface. The experiment remains an offline diagnostic;
the baseline shader and application are unchanged.

For fully executed windows, the zero set of `W` is exactly the finite union of
the component zero sets. With positive branch multiplier `k` and `x=G(z)`,

\[
W_{N+1,w,\epsilon}(Gz)=W_{N,w,\epsilon}(z)/k(Gz).
\]

[`PseudoKleinianWindow.lean`](../../../formal/FractalSync/PseudoKleinianWindow.lean)
proves the nonnegative minimum, finite-union zero characterization, and one-stage
and multistage depth-shift identities. The terminal function in that module
absorbs the factor `½`. These identities shift the whole depth window; they do
not assert same-depth invariance of a picture or a certified distance bound.

### Bailout and count semantics

The shader respects the original maximum of 32 executed outer stages and
validates `1 ≤ N ≤ N+w ≤ 32`. If bailout prevents some requested depths from
being reached, it minimizes only the available candidates and records the
partial window. If none is reached, it returns the explicit `1e20` no-candidate
sentinel and reports an empty window. The first real candidate directly replaces
that sentinel, so nonempty minima have no artificial `1e20` cap.

This empty-window behavior intentionally differs from the original single-depth
shader, which evaluates its terminal field at the stopped orbit even if the
requested depth was not reached. Consequently the `w=0` equivalence check below
is restricted to fully executed windows. Exact full-window Lean identities are
not claimed for partial or empty windows.

The diagnostic pass records candidate count and executed depth at the last field
evaluation of each primary ray. Every such evaluation in the reported reference
and held-out renders contains the complete requested window. This does not trace
earlier primary-ray evaluations or displaced normal, shadow and AO field calls.
A separate deliberately escaped
eye produces 100% empty-window background and verifies that empty hit-depth
statistics are `null`, not an exception.

## Pilot and selection

The 320×216 pilot held camera, orientation, material, lighting, and march
settings fixed. It evaluated the following widths without changing epsilon.
All candidate samples have zero unresolved, nonfinite, zero-distance-hit,
invalid-normal, partial-window, or empty-window statuses at the recorded final
field evaluations.

| Outer depths | Width | Foreground coverage |
|---|---:|---:|
| Fixed-world-offset baseline, N=11 | — | 90.3892% |
| 11 only, zero offset | 0 | 70.7653% |
| 11 through 12 | 1 | 97.6591% |
| 11 through 13 | 2 | 98.5055% |
| 11 through 14 | 3 | 99.1826% |
| 11 through 16 | 5 | 99.8524% |

The first additional layer fills much of the background while preserving
visible openings in the foreground wall. Wider windows add less coverage and
look increasingly crowded. Width 1 was retained as the minimal nonzero tested
window, not the winner of a large parameter search. The full pilot is preserved
in [`depth_window_pilot.json`](evidence/depth_window_pilot.json) and the contact
sheet below, including the wider variants.

![All pilot widths](evidence/depth_window_pilot_contact_sheet.png)

## Final, held-out, and tighter-march results

The final resolution is 480×320. Window width remains 1 and terminal epsilon
remains zero throughout. The transverse camera translates eye and target by
0.025 along the marked plane's transverse direction, keeping orientation fixed.

| View | Depth window | Window foreground | Fixed-world reference foreground |
|---|---|---:|---:|
| Reference | 11 through 12 | 97.2793% | 90.0885% |
| Reference, higher depths | 12 through 13 | 96.4577% | 78.3333% at N=12 |
| Transverse camera | 11 through 12 | 96.1413% | 99.2793% at N=11 |

All three standard window renders have zero unresolved, nonfinite,
zero-distance-hit, or invalid-normal pixels. The complete window is present at
every recorded last field evaluation, including misses. The two original
reference beauty images at the top of the final sheet are reused unchanged from
the shell-policy experiment. Baseline diagnostic passes were rerun with the
same camera values for exact common-pixel comparisons.

The one tighter-march reference uses step scale 0.35 instead of 0.60, pixel
tolerance coefficient 0.25 instead of 0.5, minimum tolerance `2.5e−8` instead of
`1e−7`, and 1024 steps instead of 768. Its foreground coverage is **96.7227%**,
0.5566 percentage points below the standard window render. The layered openings
remain visible. Two of 153,600 pixels are unresolved, or 0.001302%; none is
nonfinite, a zero-distance hit, or an invalid normal.

On common-hit pixels, the median standard-to-tighter depth change is 0.1007%,
p95 1.5247%, and 5.9038% change by more than 1%. Thus the broad result survives
refinement, while individual rays near edges are not fully converged. Neither
unsigned component field is certified as a conservative distance estimate, so
the minimum is not thereby certified either. No stronger no-overshoot claim is
made.

## Quantitative image evidence

The same apparent depth/normal proxies as the shell-policy experiment are
recorded at lags 1, 2, and 4 pixels. A comparison uses only a shared foreground
mask, and every intervening pixel must be a valid hit. The reference common mask
covers 88.6862% of the screen.

For one-pixel pairs on that mask:

| Proxy | Fixed-world field | Two-depth window |
|---|---:|---:|
| p95 relative depth variation | 0.1994% | 6.3949% |
| Fraction with relative depth variation above 1% | 1.1011% | 11.3722% |
| p95 field-normal angle | 5.053° | 89.784° |
| Fraction with normal angle above 10° | 3.7918% | 22.5575% |

These measurements support the observed increase in exposed depth structure and
edges. They also include occlusion boundaries and changes between component
surfaces. They do not measure fractal dimension, infinite detail, or artistic
quality. The higher-depth and translated-camera measurements are included in
[`depth_window_selected.json`](evidence/depth_window_selected.json), rather than
being used to tune the selected window.

## Formula checks

At 4,096 registered points on the marked plane, the window GLSL field is compared
with the direct NumPy expression
`min(abs(original_signed_field_N11), abs(original_signed_field_N12))`.
The CPU comparison reuses the existing independent scalar-field transcription;
it does not reproduce the new shared-orbit loop.

- Maximum absolute float32 GLSL versus float64 NumPy discrepancy: `2.218e−7`.
- Median discrepancy: `3.874e−8`; p95: `1.188e−7`.
- The `w=0` GLSL field equals the original zero-offset GLSL field exactly at all
  4,096 tested points.
- Every sampled window executes all 12 required outer stages and has two
  candidates. Maximum CPU orbit infinity norm is 3.094, below bailout 60;
  minimum folded radius squared is 0.4568, above the `1e−30` floor.
- All compared values are finite.

These are implementation checks in the sampled neighborhood, not numerical
proofs of the Lean identities for every floating-point input.

## Reproduction and remaining scope

From the repository root:

```sh
.venv/bin/python docs/research/pseudo-kleinian-lean/depth_window.py --stage all
```

`--stage pilot` runs the five widths. `--stage selected` runs the frozen two-depth
case, held-outs, refinement, and formula checks. The selected contact sheet uses
the committed baseline images and metadata from `shell_policy.py`; that script
can regenerate them. Evidence JSON records the exact shader hashes and Mesa
llvmpipe renderer identity. Shared-prefix evaluation is a code-level reduction
in repeated outer work; no hardware FPS or target-GPU speedup was measured.

The experiment supports continuing with a small finite union of recursive
layers. It does not yet establish connected traversable passages, controlled
continuous morphology, temporal stability, or perceptual advantages across
other neighborhoods. Adding layers can create intersections or close passages,
so screen coverage alone cannot answer those questions.
