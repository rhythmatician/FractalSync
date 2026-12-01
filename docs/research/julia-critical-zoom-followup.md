# Adaptive critical zoom: selection, motion and rendering

The subsequent [composable-block and parameter-reuse investigation](julia-block-reuse.md)
adds actual polynomial truncation proofs, adaptive perturbation benchmarks and
whole-parameter-disk preparation reuse. It also reproduces a fixed-binary128
fallback failure. The measurements below remain the earlier experiment;
matching its binary64 image does not establish exact-real image fidelity.

Research issue: [#310](https://github.com/rhythmatician/FractalSync/issues/310).
Draft proof/research PR: [#314](https://github.com/rhythmatician/FractalSync/pull/314).
Date: 2026-11-30. This extends the
[critical-return foundation and reproduction fixture](julia-critical-zoom.md).

## Findings

| Question | Established in this increment | Remaining limit |
| --- | --- | --- |
| How far should a fixed return be zoomed? | The largest radius satisfying the actual residual certificate exists and varies continuously with `c` on each nondegenerate return branch. A normalized framing cap preserves these properties. | The certificate measures approximation error, not visual quality. |
| Which return should be used? | A reproducible selector chooses return 39 and a width close to the preferred fixture, without using its manually selected width. | The eligibility and ranking rules are exploratory policy. They fail to guarantee interesting structure on a fast-escaping control path. |
| Does the camera remain coherent as `c` moves? | One local path retains return 39; hysteresis reduces 10 switches to 1 on a deliberately difficult threshold-crossing path. | These are sampled paths. Unresolved escape and arbitrary parameter jumps still require fallback or resets. |
| Can return maps accelerate faithful rendering? | Exact block-coordinate identities and conditional orbit/bailout/smooth-count certificates are proved. Degree-16 approximations retain the fixture's detailed surroundings much better than a global quadratic replacement. | The guarded CPU prototype is slower. GPU performance, verified IEEE budgets and production shading parity are not established. |

Selection and motion images use direct iteration of the original Julia map.
The acceleration comparison labels its polynomial approximations, arithmetic
changes and global-quadratic replacement explicitly. The initial product scope
remains disconnected Julia
sets with established critical escape. This increment changes no runtime,
Physics, Map, ColorIntent, Player or training behavior.

## 1. The admissible zoom window is an actual continuous function

Use the existing exact expansion of the `N`-step iterate:

$$
F_N(z)=a_N+b_Nz^2+z^4R_N(z),\qquad
\eta_N(c,r)=\frac{r^2M_N(c,r)}{|b_N(c)|}.
$$

Here `M_N` is the proved whole-disk majorant for the actual residual. For
`w = b_N z`, the normalized return differs from `w² + a_N b_N` by at most
`eta_N(c,r) |w|²` on the disk. This is relative to the quadratic term, not to
Julia-set distance or pixel color.

Fix `N >= 2`, a positive error tolerance `epsilon`, a positive finite physical
search cap `R`, and a parameter with `b_N(c) != 0`. Define

$$
r_N^*(c)=\max\{r\in[0,R]:\eta_N(c,r)\le\epsilon\}.
$$

`JuliaCriticalWindow` proves that this maximum exists and is positive. The
certificate is strictly increasing in nonnegative radius for a nondegenerate
return of at least two iterates. If the cap reaches the tolerance, there is a
unique positive solution of `eta_N(c,r) = epsilon`; otherwise the cap itself
is admissible. This justifies bracketed scalar search in exact arithmetic.

The module also proves continuity of the **defined maximizing radius** in `c`
on each such fixed return branch, including activation of the cap. The proof
uses strict margins below the maximum and strict violations above it; it does
not assume a numerical search happens to be continuous.

For a desired normalized disk radius `K > 0`, define

$$
\widehat r_N(c)=\min\left(r_N^*(c),\frac{K}{|b_N(c)|}\right).
$$

This framed radius is positive, satisfies both caps and the error certificate,
and remains continuous on the same branch. Shrinking any certified nontrivial
window creates a strict margin; a strict fixed-window certificate persists
under sufficiently small changes in `c`.

These are 22 exact-real proved declarations in
[`JuliaCriticalWindow.lean`](../../formal/FractalSync/JuliaCriticalWindow.lean).
The Lean indexing remains `n = N - 1`. The noncomputable maximum specifies a
search target; it does not verify floating-point bisection. Degenerate
coefficients and changes of return index remain outside the continuity claim.

## 2. A concrete return and zoom selector

The isolated
[`julia_zoom_selection.py`](../../formal/tools/julia_zoom_selection.py) experiment
uses the following declared policy. Its constants were fixed for the probe;
they are not a tuned or independently validated visual optimum.

1. Establish escape of the critical orbit using outward interval arithmetic.
   The search budget is 4096 iterates. Failure to establish escape is
   **unresolved**, not evidence of connectedness.
2. Consider local minima of `|a_N|` for `2 <= N <= 128` before critical escape.
3. Require `|b_N| >= 2` and `|a_N b_N| <= 2`. These are framing heuristics, not
   a connectedness claim about the effective quadratic.
4. Target normalized long-side length 3. For a 4:3 viewport, the covering disk
   therefore has target radius `r = 1.875 / |b_N|`.
5. Choose the largest radius below that target satisfying `eta_N <= 0.045`,
   leaving entry margin inside the overall tolerance 0.05. Reject candidates
   whose normalized radius `|b_N| r` falls below 0.5.
6. Select the widest eligible physical viewport, with lower `N` breaking ties.
   This prefers less unnecessary zoom among accepted candidates.

The coefficient gate makes the target radius at most 0.9375. Thus the framed
radius theorem with a fixed physical cap `R = 2`, `K = 1.875` and
`epsilon = 0.045` describes the exact-real target of this numerical search.

The final selected windows are checked independently with 96-digit intervals.
Escape checks use 128, 512 or 1024 digits as needed. Numerical inputs are the
exact rational values of the supplied binary64 coordinates, so the checks
refer to the same parameter as the direct renderer. These interval instances
trust Python/mpmath separately from the Lean general theorems.

### Fixture comparison

The reference parameter is the nearest binary64 value to
`-0.743643887037151 + 0.131825904205330 i`. The preferred manual width was
`0.009860138819832269`. The selector chooses **return 39**, width
**`0.010296415908721395`**, about 4.4% wider, with
estimated `eta_39` approximately 0.040035 and normalized disk radius 1.875.
The independent interval check establishes the bound below 0.05.

![Direct Julia renders comparing four viewport selection methods](assets/julia-zoom-selection/fixture-method-comparison.png)

| Method | Return | Horizontal width | Whole-disk `eta` | Delayed-pixel fraction |
| --- | --- | --- | --- | --- |
| Full view | None | 3.2 | Not used | 3.10% |
| Return plus whole-residual bound | 39 | 0.0102964 | 0.04004 | 59.61% |
| Closest return alone | 78 | 0.00658387 | 1.06574 | 90.70% |
| Sampled delay-occupancy baseline | None | 0.0116108 | Not used | 51.34% |

Here a delayed pixel has smooth escape count `mu >= 256`, measured at cap 10000
with radius 16. This is an appearance proxy, not Julia-set membership. The
occupancy baseline searches 25 logarithmically spaced widths from 3.2 to
`1e-4`, using a 64-by-48 preview and targeting 50% delayed pixels. Occupancy is
not assumed monotone in width. The table uses a separate 160-by-120 rendering;
its occupancy-baseline image has two unresolved samples, reported separately
in the JSON. All methods use the same fixed parameter, zero camera rotation
and direct Julia recurrence.

The occupancy baseline is competitive and simpler. The return-based method
adds an interpretable local scale and a residual certificate, but it does not
yet justify discarding the baseline. A particularly useful negative result is
that the certified fast-escape switching trace below has **zero pixels with
`mu >= 256`**. Residual validity alone does not select the desired intricate
background. A renderer-based quality observation remains necessary.

## 3. Parameter motion and transitions

The stateful policy retains a return with relaxed eligibility (`|ab| <= 2.2`
and 90% of the minimum coefficient/framing thresholds), but always rechecks
the current parameter's error certificate. A challenger needs a 20% wider
admissible view. Entry uses `eta <= 0.045`; holding uses `eta <= 0.04995`.
The proposed width moves by at most 0.08 in log width per frame, except when
recertification or fallback requires an explicitly counted clamp/reset.
These are per-frame experimental constants, not an audio-calibrated speed law.

| Trace | Escape established | Raw selection | Hysteretic selection |
| --- | --- | --- | --- |
| 33 samples across `c0 + [-1e-12, 1e-12]` on the real axis | 33/33 | Return 39 throughout; max log-width step about `1.23e-11` | Same branch and effectively identical camera |
| 41 samples repeatedly crossing an eligibility threshold near `-1.465568074845705 + 0.002 i` | 41/41 | 10 switches; max log-width step 1.940 | 1 switch; max log-width step 0.080; no hard clamps |
| 17 samples across `c0 + [-1e-6, 1e-6]` | 5/17 | Five selected/fallback transitions | Same five transitions and five forced clamps/resets; no general smoothness guarantee |

The threshold stress path is explicitly constructed as
`Re(c) = boundary + 0.0002 sin(10 pi t - pi/2)`, `Im(c) = 0.002`, for
`0 <= t <= 1`. It tests switching behavior, not a typical music-driven path.
The other twelve samples in the wider path remain unresolved within the
escape/enclosure budget. They are not classified as connected.

[Local-motion animation](assets/julia-zoom-selection/local-parameter-motion.gif)
and [threshold-switch animation](assets/julia-zoom-selection/return-switch-stress.gif)
compare the policies with direct iteration. Contact sheets are also retained:
[local](assets/julia-zoom-selection/local-parameter-motion-contact-sheet.png),
[threshold](assets/julia-zoom-selection/return-switch-stress-contact-sheet.png).
Original RGB arrays supply the metrics; GIF palette quantization is only for
display. In the local trace, adjacent-frame RGB change averages about 1.03 out
of 255 despite essentially stationary framing. That change comes mainly from
the Julia dynamics: the fixed-camera baseline changes by about 1.014 out of
255. Camera smoothing cannot remove parameter-driven changes in the fractal.

The coefficient derivatives give a cheap diagnostic for this distinction.
Writing `A_N = da_N/dc` and `B_N = db_N/dc`, differentiation gives

$$
A_1=1,\quad B_1=0,\qquad
A_{N+1}=2a_NA_N+1,\quad
B_{N+1}=2(A_Nb_N+a_NB_N).
$$

Then `(a_N b_N)' = A_N b_N + a_N B_N`, while
`d log|b_N| = Re((B_N/b_N) dc)` and
`d arg(b_N) = Im((B_N/b_N) dc)`. The fixture's numerical return-39 diagnostics
give `|(ab)'|` approximately 456518 and `B/b` approximately
`-188.617 - 6687.765 i`. A real-axis parameter change can therefore alter the
effective parameter appreciably while barely changing the zoom. These are
numerical local derivatives, not a finite parameter-step certificate or a
bound on RGB change. They are a useful input for a future parameter-speed
policy alongside camera slew limits.

### Switching through a shared valid window

At a fixed parameter, two accepted critical-centered disks always overlap in
the disk of radius `min(r_old, r_new)`. Monotonicity supplies a simple handoff:

1. Shrink under the old return until the camera fits both certified disks.
2. Change return index at the same center, width and orientation.
3. Expand under the new return toward its desired width.

The rendered original Julia map need not change at the index switch. The
index chooses a model and scale; it is not a replacement fractal to crossfade.

A controlled fixed-parameter `N=2 -> N=6 -> N=2` trace at
`-1.465468074845705 + 0.002 i` uses widths 0.581072 and 0.0834848. All 53 sampled
windows pass interval checks; both switches have exactly zero width change,
and the maximum log-width step is 0.07761. This is an explicitly commanded
handoff, separate from the automatic widest-window selector. For fixed `c`,
the monotonicity theorem also covers the radii between the checked endpoints.

When `c` moves, both disks must be recertified at the current parameter. An
arbitrary parameter jump may make a previously valid viewport inadmissible.
Consequently, continued validity of the selected return-map certificate and
an unconditional camera slew bound cannot both be promised. Continuous
parameter-segment enclosures or control of parameter speed would be needed
for a stronger guarantee. This is a limit of retaining that certificate, not
of faithful direct rendering: a direct-iteration fallback can keep the camera
smooth while declaring the return approximation unavailable. The current
experimental policy instead resets to width 3.2 when escape or selection is
unresolved; its measured reset behavior is a policy choice.

### Orientation is a separate decision

The canonical `arg(b_N)` jump in the switching trace is 3.125656 radians,
approximately 179.09 degrees. The original quadratic satisfies
`F_N(-z) = F_N(z)` for `N >= 1`, so Julia geometry and the scalar positive-iterate
escape field have exact half-turn symmetry. Modulo that symmetry, this jump is
only 0.0159366 radians, approximately 0.913 degrees. The new
`positive_iterate_neg` Lean theorem checks the finite-iterate identity.

This suggests choosing the nearest orientation modulo pi for compatible
appearance channels. Directional lighting, derivative normals and traps that
observe the initial `z` can break RGB half-turn symmetry. All actual preview
images here keep rotation zero; the experiment does not claim production
orientation or shading continuity.

## 4. Return-map rendering: preserve the actual orbit

Using `w² + a_N b_N` as a global replacement map loses the surrounding geometry
that motivated this investigation. On the fixture it changes approximately
99.59% of sampled escape integers. A small one-block residual does not bound
the accumulated error of sensitive escaping orbits.

The exact coordinate change instead gives

$$
H_c(w)=\frac{w^2}{b}+bc,\qquad
H_c^{Nk}(bz)=b f_c^{Nk}(z),\quad b\ne0.
$$

`JuliaOrbitCertificate` proves the conjugacy, every finite iterate and exact
block composition. A rendering optimization may approximate the actual block
`f_c^N` inside a valid disk and resume ordinary iteration outside it, while
retaining the original iteration count and all required intermediate guards.

### Higher-degree local blocks

The reproducible CPU probe writes `x = (z/r)^2` and constructs

$$
F_k(z)=P_k(x)+x^{m+1}Q_k(x),\qquad \deg P_k\le m.
$$

The physical polynomial degree is `2m`. Starting with `F_1 = c + r² x`, each
step truncates `P_k² + c`. Let `S_k` be the sum of coefficient norms of `P_k`
and `T_k` the coefficient-norm sum of the discarded tail of `P_k²`. On
`|x| <= 1`, a sufficient remainder recurrence is

$$
B_{k+1}=T_k+2S_kB_k+B_k^2,\qquad B_1=0.
$$

It gives the pointwise bound

$$
|F_N(z)-P_N((z/r)^2)|\le B_N|z/r|^{2m+2}.
$$

The vanishing factor makes the bound substantially sharper near zero than a
uniform error allowance. The implementation constructs coefficients, their
rounding enclosures, and remainder majorants with 100-digit outward interval
arithmetic. This high-degree coefficient construction is an independent
numerical implementation, not a Lean-verified compiler.

At return 39 and the original crop's covering radius
`r = 0.006162586762395169`, the physical one-block truncation bounds are:

| Physical degree | Whole-disk residual bound `B_39` |
| --- | --- |
| 2 | `4.0513e-4` |
| 4 | `8.8264e-6` |
| 8 | `3.4288e-9` |
| 12 | `1.1141e-12` |
| 16 | `3.2198e-16` |

These are absolute errors in physical `z`, before the separate evaluation
rounding budget. Multiplication by `|b_39|` converts them to normalized `w`
error. They are not the earlier relative quadratic-term factor `eta`.

### Orbit and escape certificates

The exact identity for fixed-parameter perturbations is
`delta_next = 2 a delta + delta²`. For the scaled step, an approximate value
bounded by `S`, incoming error bounded by `E`, and complete local defect
bounded by `T` give

$$
E_{\rm next}\le\frac{2SE+E^2}{|b|}+T.
$$

The new Lean module proves propagation to the actual orbit. It then proves
that radial enclosures identify the first bailout if every preceding upper
radius is below the threshold and the current lower radius reaches it. At the
same original iteration count, those radii bracket
`mu = n + 1 - log(log |z_n|) / log 2`.

In scaled `w` coordinates, the original bailout threshold becomes `|b|` times
the physical threshold. The original smooth count must use physical radial
bounds `(abs(w) +/- E) / |b|`. Using the unconverted `w` modulus would change
the observable. The CPU probe evaluates physical `z` blocks directly.

The CPU implementation uses a polynomial derivative bound to transport the
incoming error ball through a block. It also includes the actual pointwise
tail, coefficient uncertainty and an engineering rounding allowance. It skips
a block only when the whole incoming ball fits the certified disk and all
skipped intermediate states stay below bailout. It accepts a final sample
only with an unambiguous bailout and a smooth-count bracket at most 0.001
wide. Otherwise it restarts ordinary binary64 iteration from the original
pixel. Wasted speculative work is included in timing.
The C++ elapsed times also include fixed record output shared by the methods.

The 12 proved declarations in
[`JuliaOrbitCertificate.lean`](../../formal/FractalSync/JuliaOrbitCertificate.lean)
make their actual-defect hypotheses explicit. The C++ rounding allowances are
not formally verified IEEE enclosures, and direct binary64 fallback is itself
uncertified. Passing this probe guard is therefore not an exact-real
certification of the complete rendered image.

### Matched rendering measurements

![Matched Julia renders for budget, precision and block approximation](assets/julia-return-acceleration/comparison.png)

The probe uses 160-by-120 samples, one sample per pixel, bailout radius 16,
cap 10000, the same palette, and three timing repetitions. Five cases cover
the fixture, width 0.008, real parameter offsets of `+/-1e-8`, and a faster
escaping control. Sixteen methods are compared per case.

| Method on the original fixture | Fidelity observation | Measured CPU speed relative to direct binary64 |
| --- | --- | --- |
| Cap 500 | 37.19% of samples unresolved | 1.93x, with missing information |
| Cap 1024 | 28.59% unresolved | 1.38x, with missing information |
| Only `c` rounded to binary32; recurrence remains binary64 | 75.49% of escape integers change | 0.97x |
| Binary32 parameter and recurrence | 80.71% of escape integers change | 1.00x |
| Degree 16, unguarded blocks | 2.19% of escape integers differ; RGB mean absolute error 0.185/255 | 1.27x |
| Degree 16, guarded blocks plus fallback | 88.40% accepted, 11.60% fallback; zero 8-bit RGB differences against direct binary64 | 0.42x, about 2.38 times slower |

The guarded method reduces the simple quadratic-update/polynomial-multiply
work proxy to about 0.583 of baseline, but guard overhead and fallback more
than consume that saving. This proxy does not count all arithmetic operations
and is not a GPU performance prediction. The unguarded method has outliers
despite its low average RGB error, so it does not meet a fidelity guarantee.

Binary64 is a matched numerical reference, not exact truth. Independently
iterating 100 samples at 80 and 100 digits checks twelve uniformly selected
samples plus eight greatest accepted degree-16 disagreements per case,
deduplicated. Of these, 97 are accepted by the guard, with zero observed
bracket violations and maximum accepted smooth-count error `5.7426e-7`.
Ordinary binary64 error reaches 0.3064 in these checked samples. Thus some
disagreement with binary64 reflects a more accurate accelerated evaluation.
The selection of difficult samples is deliberate; this is not a random
estimate of error frequency or a proof for all pixels.

The Python interval coefficient build takes approximately 38-40 ms for degree
12 and 58-60 ms for degree 16 at the 39-step return. These setup times are
recorded separately and excluded from the inner-loop speed ratios. They alone
exceed a 60 Hz frame budget in this prototype. Native construction or reuse
across a certified parameter neighborhood would need separate measurement.

### Relevance to the reported 400x failure

At width 0.008, or 400x relative to width 3.2, cap 500 leaves 52.07% of samples
unresolved. Rounding only `c` to binary32 changes 85.10% of escape integers;
full binary32 changes 89.56%. These experiments isolate iteration-budget and
arithmetic sensitivity at a known parameter.

The [browser renderer](../../frontend/src/lib/juliaRenderer.ts) sends a default
budget of 500 and the seed through `uniform2f`. The
[production shader](../../shared/shaders/julia.frag) caps iteration at 1024,
uses bailout radius `1e5`, and computes stripe history, derivatives, normals
and lighting that this escape-palette probe omits. The precise failed
Lateralus frame and its complete render inputs were not recovered. This is
evidence for two plausible failure mechanisms, not a diagnosis of that frame
or a production-shader equivalence test.

Perturbation and series skipping are established deep-zoom techniques; see
[Claude Heiland-Allen's explanation](https://mathr.co.uk/blog/2021-05-14_deep_zoom_theory_and_practice.html)
and [K. I. Martin's original series derivation](https://www.tralomine.fr/mandel/sft_maths.pdf).
The useful project-specific connection here is the selected critical-return
window, preservation of the actual Julia iterate, and an explicit error and
observable contract. No novelty claim is made for perturbation or series
acceleration in general.

## Reproduction and remaining implementation decisions

From the repository root, with optional NumPy, Pillow, mpmath and `g++`:

```sh
python formal/tools/julia_zoom_selection.py
python formal/tools/julia_return_acceleration.py
```

The scripts regenerate
[selection/motion results](../../formal/checks/julia-zoom-selection-results.json),
[rendering results](../../formal/checks/julia-return-acceleration-results.json)
and the committed figures. The C++17 probe is built with `-O3` and
`-ffp-contract=off`. The [verification record](verification.md) gives the
full Lean build and transitive axiom audit.

The next implementation decision should use the residual-based candidate
scale together with an independently measured visual-quality observation.
Low-resolution delayed-pixel occupancy is a useful baseline, with explicit
handling of unresolved samples. Its cost and stability need measurement on
captured audio-driven parameter paths rather than only these short probes.

For rendering, a native/GPU prototype should measure total frame cost,
including coefficient updates and error guards. It must preserve the required
production shading observables or explicitly define a different appearance
contract. The [next increment](julia-block-reuse.md) measures preparation reuse
on certified parameter neighborhoods, with its actual-trajectory hit rate and
integration still open. Verified rounding budgets, precision-aware fallback
and recovery of the actual failed scene remain open.
Any shared selection/validity policy belongs in `runtime-core` under ADR 0001.
Issue #310 remains open for these concrete gaps.
