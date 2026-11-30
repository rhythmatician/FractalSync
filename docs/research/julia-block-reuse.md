# Composable Julia blocks and parameter reuse

This continues [the #310 selection and rendering work](julia-critical-zoom-followup.md)
in draft PR #314. The previous guarded return-map experiment matched an ordinary
binary64 image but was slower than direct iteration. This increment investigates
the next concrete questions: polynomial error bounds, adaptive perturbation
blocks, and reuse when the parameter changes between frames.

## Findings

| Question | Finding | Boundary |
| --- | --- | --- |
| Can polynomial blocks represent the actual Julia dynamics? | Yes. New Lean proofs connect explicit polynomial truncation to the original finite iterate, and compose perturbation blocks at their actual reference times. | Domain, local error and intermediate bailout obligations still matter. This is not replacement by a similar-looking Julia set. |
| Can preparation be reused across nearby parameters? | Yes. A polynomial in starting position and parameter displacement has a useful small parameter disk. Quadratic parameter correction reduces measured outward preparation from 54.5 ms to 0.60 ms per frame after setup. | The tested disk is small; setup pays back after about seven resident frames. Actual audio-driven residence time is unknown. These are preparation timings, not rendering speedups. |
| Do adaptive perturbation blocks fix the original rendering cost? | Not in this scalar CPU prototype. On the original fixture they skip about 47% of iterations, but total cost exceeds direct binary64; guards and high precision restarts dominate. | A deeper coherence control has a 1.55x unguarded speedup, with large errors at some sensitive pixels. It is not a faithful-rendering win. |
| Is fixed binary128 a sufficient fallback? | No. A recorded fallback sample misses the requested smooth-count tolerance by more than a factor of 22. | Exact input matching and independent 160/200-digit recomputation reproduce the discrepancy. Precision escalation remains necessary. |

The [parameter report](../../formal/checks/julia-parameter-reuse-results.json)
and [renderer report](../../formal/checks/julia-perturbation-blocks-results.json)
record both successful and failed cases. Neither experiment recovers the exact
failed Lateralus frame. Issue #310 remains open.

## 1. Preserve the actual orbit while changing its representation

Let `f_c(z) = z² + c`, with one fixed `c` throughout a pixel's orbit. For a
reference orbit `A_(n+1) = A_n² + c₀`, a neighboring parameter `c₀ + dc` obeys

\[
\delta_{n+1}=2A_n\delta_n+\delta_n^2+dc.
\]

The parameter offset appears at every original iteration. It vanishes when
the pixel and reference share the same parameter. Allowing `c` to change at
each iteration would instead define a different, nonautonomous system; that
is not the renderer considered here.

Define an exact length-`N` perturbation block beginning at reference time `n`:

\[
B_{n,N}(\delta)=f_{c_0+dc}^{N}(A_n+\delta)-A_{n+N}.
\]

The checked composition identity is

\[
B_{n,N+M}=B_{n+N,M}\circ B_{n,N}.
\]

The reference index is part of the block's identity. An adaptive sequence of
block lengths preserves the original iteration count through
`t_(k+1) = t_k + length_k`; the checked schedule theorem bounds the actual
`f_(c₀+dc)^(t_k)` orbit at those endpoints.

For an approximate block `P`, the sufficient entry guard and output budget are

\[
|\widehat\delta|+E\le r,\qquad
E_{\rm out}\le T+LE+\rho.
\]

Here `T` bounds `|B(z)-P(z)|` throughout the certified disk, `L` is a Lipschitz
bound for `P` on that disk, and `rho` bounds the actual stored evaluation,
including coefficient and arithmetic errors. The next block must contain
the entire output error disk, not just its center. The resulting two-block
budget is `T₂ + L₂(T₁ + L₁E + rho₁) + rho₂`.

These endpoint contracts do not certify the first escape iteration by
themselves. Every skipped intermediate state must remain below the bailout,
or the block must be shortened/replayed. Leaving a polynomial's local disk
is not escape from the Julia orbit.

## 2. Actual polynomial truncation has an explicit finite error bound

[JuliaPolynomialBlock.lean](../../formal/FractalSync/JuliaPolynomialBlock.lean)
defines retained and discarded polynomials by exact monic division:

\[
Q=\operatorname{keep}_d(Q)+X^d\operatorname{discarded}_d(Q).
\]

Starting with a supplied polynomial `P₀`, set

\[
P_{n+1}=\operatorname{keep}_d(P_n^2+c).
\]

The module constructs the exact factored remainder and proves

\[
f_c^n(P_0(x))=P_n(x)+x^dR_n(x).
\]

For `|x| <= 1`, let `S_n` be the sum of magnitudes of `P_n`'s coefficients,
and `T_n` the corresponding sum for the discarded polynomial after removal
of `X^d`. Then

\[
E_0=0,\qquad E_{n+1}=T_n+2S_nE_n+E_n^2
\]

bounds `|R_n(x)|`. This is a theorem about the actual finite iterate, not an
assumed local quadratic substitute.

With `x=(z/r)²` and `P₀(x)=c+r²x`, the original orbit begins at `f_c(z)`.
Retaining `x` degrees zero through eight gives a physical degree-16 polynomial;
`d=9`, so its pointwise residual factor is **`|z/r|^18`**. Degree 16 does not
mean an order-16 residual.

The same module proves a whole-unit-bidisk norm bound and an actual finite
orbit bound from the explicit defects `P_n²+q-P_(n+1)` of any supplied
two-variable polynomial sequence. Its initial error is supplied explicitly.
Choosing `q(x,u)=c₀+h*u` models one fixed parameter per orbit.

For a split remainder `R = v A + w B`, Lean also checks the one-step identity
and norm bounds

\[
\begin{aligned}
A'&=T_x+(2P+R)A,&
 a'&=t_x+(2S+a+b)a,\\
B'&=T_u+(2P+R)B,&
 b'&=t_u+(2S+a+b)b.
\end{aligned}
\]

The first column uses complex residual functions; the second uses their
nonnegative bounds, assuming `|v|,|w| <= 1`. Summing the second column gives
`E'=(t_x+t_u)+2SE+E²`, while keeping the parts gives the sharper pointwise
bound `|v|a+|w|b`.

The Python experiment supplies the actual rectangular coefficient partition
and iterates this split recurrence. The one-step split identities and the
generic finite bivariate defect theorem are checked in Lean; the finite
recursively split algorithm and its outward numerical instantiation are
separate conventional/numerical work. The proofs do not verify mpmath or IEEE
evaluation.

## 3. A moving reference has a controlled parameter remainder

[JuliaPerturbationBlocks.lean](../../formal/FractalSync/JuliaPerturbationBlocks.lean)
also proves the actual parameter derivative for a fixed initial point `a`:

\[
A_n=f_c^n(a),\qquad D_0=0,\qquad D_{n+1}=2A_nD_n+1.
\]

For the predictor `P_n=A_n+D_n*dc`, the exact local defect is

\[
f_{c+dc}(P_n)-P_{n+1}=(D_n dc)^2.
\]

The actual residual obeys

\[
R_{n+1}=2P_nR_n+R_n^2+(D_n dc)^2.
\]

For every fixed `|dc| <= s`, the checked bound is `|R_n| <= s² B_n`, where

\[
B_0=0,\qquad
B_{n+1}=2(|A_n|+|D_n|s)B_n+s^2B_n^2+|D_n|^2.
\]

This gives a concrete reference-reuse test. A derivative alone is not a
finite parameter-step error certificate; the nonlinear residual recurrence
supplies the missing condition. The fixed initial point includes the critical
reference `a=0`. A moving camera anchor would need its own derivative term.

## 4. Parameter-polynomial preparation reuse

The offline [parameter probe](../../formal/tools/julia_parameter_reuse.py)
uses the exact real interpretation of the binary64 fixture
`c₀ = -0.743643887037151 + 0.131825904205330 i`, fixed physical radius
`r = 0.006162586762395169`, and return count `N=39`.

It retains `x=(z/r)²` degree eight and parameter-displacement degree `p`.
The coefficients use raw `dc=c-c₀`; weighting their norms by powers of a
chosen disk radius `h` certifies `|dc| <= h` without reconstructing the
series. Every occurrence of `dc` is the same complex variable.

With `u=dc/h`, the split remainder is

\[
R=x^9A(x,u)+u^{p+1}B(x,u).
\]

All terms beyond spatial degree eight go into `A`; among the remaining
spatial terms, those beyond parameter order `p` go into `B`. The overlap is
assigned once. For `p=0`, the omitted parameter forcing contributes `h`
initially and at every step, so the initial error cannot be set to zero.

### Sufficient whole-disk truncation budgets

The following thresholds come from outward 100-digit `mpmath.iv` arithmetic
and a recorded bisection. They are sufficient radii for **one-return
truncation error at most `1e-12`**, before binary64 coefficient conversion
or per-pixel evaluation. They are not maximal validity radii.

| Physical spatial degree | Parameter order | Certified parameter radius `h` |
| ---: | ---: | ---: |
| 16 | 0 | `1.37335e-16` |
| 16 | 1 | `3.44745e-10` |
| 16 | 2 | `3.36045e-8` |
| 16 | 3 | `3.38835e-7` |
| 12 | 2 | Fails this bound even at `h=0`; spatial residual is `1.11408e-12` |
| 20 | 2 | `3.36081e-8` |

Once the spatial error is small enough, increasing parameter order extends
the reuse disk much more than increasing spatial degree. Degree 20 barely
improves the order-two parameter radius over degree 16.

The order-zero recurrence is conservative. A tighter bound obtained from the
order-three series certifies an unchanged old polynomial on
`h=6.06223e-16` at total exact-evaluation error `1e-12`, including stored
coefficient conversion. This is about 5.46 real-component ulps at the fixture.
At `h=1e-12`, its sufficient error bound is already `1.64903e-9`. Parameter
correction supplies the tested error certificates on the much wider working
disks below. The stale-map search does not establish a maximal possible
validity radius under every alternative bound.

### Preparation costs and sampled validation

The actual paths use smaller disks than the threshold search:

| Parameter order | Tested `h` | Uniform truncation bound | Series setup | Outward preparation/frame | Fresh interval rebuild/frame | Estimated break-even |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `1e-10` | `8.44353e-14` | 151.1 ms | 0.451 ms | 57.1 ms | 3 frames |
| 2 | `1e-8` | `2.66630e-14` | 363.4 ms | 0.604 ms | 54.5 ms | 7 frames |
| 3 | `1e-7` | `7.90122e-15` | 727.5 ms | 0.665 ms | 51.0 ms | 15 frames |

Disk certification adds 2.27, 3.14 and 4.04 ms respectively, once per selected
disk. Outward preparation includes parameter membership, interval evaluation
of the coefficient polynomials, binary64 coefficient conversion and its error
enclosure. A membership check alone is about 30 microseconds per frame.
The ordinary binary64 preparation candidate costs 2.66, 3.52 and 4.35
microseconds, but has no verified arithmetic budget.

Including setup and outward preparation, the 33-frame runs cost 0.168, 0.386
and 0.753 seconds, versus 2.064, 1.957 and 1.850 seconds for fresh interval
reconstruction. These are Python preparation measurements on the recorded
host, not predicted GPU costs or complete frame times.

Each path uses 33 frames and 41 spatial points, including the physical disk's
four cardinal boundary points. The synthetic path is

\[
c_i=\operatorname{binary64}\left(c_0+h[0.9\sin t_i+0.6i\sin(2t_i)]\right),
\quad t_i=2\pi i/32.
\]

The actual rounded inputs stay within about 0.93348 of the certified radius.
There are 31 distinct parameters per path. All **4,059 endpoint comparisons**
stay within their frame bounds. Independent 100/160-digit direct returns
agree within `1.15e-98`; out-of-disk parameters are rejected. The maximum
frame bounds, including coefficient conversion, are `7.36185e-14`,
`2.17499e-14` and `6.07826e-15`. These are bounds for exact evaluation of the
represented polynomial; per-pixel floating-point evaluation remains separate.

At `h=1e-7`, the effective parameter `C_eff=a_N*b_N` moves by as much as
0.0426343 along the sampled path, while `|b_N/b_N(c₀)-1|` stays below
0.000624709, about 0.0625%. A nearly steady camera scale does not justify
reusing unchanged dynamics. The parameter polynomial accounts for that change
without motif recognition or a different Julia parameter.

## 5. Adaptive perturbation blocks: matched native measurements

The isolated [C++ probe](../../formal/tools/julia_perturbation_blocks.cpp)
and [Python driver](../../formal/tools/julia_perturbation_blocks.py) compare
direct binary64, reference perturbation, adaptive blocks, and guarded variants.
The six cases are the previous five frozen-parameter scenes plus a width-`1e-6`
depth/coherence control. Each uses 160 by 120 midpoint samples, cap 10,000,
bailout 16 and the same smooth escape palette. Each parameter stays fixed
within every orbit.

The implementation builds a binary128 critical reference, takes the nonlinear
critical step explicitly, and stores a hierarchy of aligned dyadic degree-four
perturbation polynomials. Parent construction shrinks its source disk until
the first child's whole image fits the second child's domain. Retained
coefficient error, discarded coefficients and both child tails contribute to
the budget. Safe leaf bounds and composition cover all skipped intermediate
states below bailout.

Rebasing resets the reference index while preserving the original iteration
count and error radius. Selection uses the longest eligible block longer than
the polynomial degree, up to 64 iterations, and a local tail/linear-response
threshold of `1e-15`. The guarded path additionally requires a certified first
bailout and a smooth-count bracket no wider than `1e-3`, under its engineering
arithmetic allowances. Failure restarts the original pixel in binary128.

![Matched perturbation and adaptive-block renders](assets/julia-perturbation-blocks/comparison.png)

Median total native times include reference/block preparation, speculative
work, guards, rebasing and complete restart fallback. They exclude compilation,
process launch, file serialization and independent reference validation.

| Method | Original width `0.00986014` | Width `0.008` (400x from 3.2) | Width `1e-6` control |
| --- | ---: | ---: | ---: |
| Direct binary64 | 39.77 ms | 53.79 ms | 176.36 ms |
| Reference perturbation | 56.19 ms | 68.50 ms | 243.87 ms |
| Adaptive degree-four blocks | 119.85 ms | 135.57 ms | 113.82 ms |
| Guarded perturbation plus binary128 restart | 1,482.51 ms | 1,972.56 ms | 4,551.61 ms |
| Guarded blocks plus binary128 restart | 1,493.22 ms | 1,956.15 ms | 3,544.15 ms |
| Guarded-block acceptance | 60.86% | 56.07% | 63.98% |

The unguarded original-crop blocks skip about 6.39 million of 13.62 million
iterations, approximately 47%, without reducing total time. On the deeper
control they achieve 1.55x total speed relative to direct binary64. Their
sampled smooth-count errors can still be hundreds of iterations. The guarded
blocks outperform guarded perturbation on that control, but remain far slower
than ordinary direct iteration and inherit the fallback limitation below.

This experiment rebuilds references and blocks for each parameter. It does
not combine the separate parameter-disk reuse experiment with the adaptive
renderer, so their measured benefits must not be multiplied into a claimed
combined speedup.

## 6. Precision evidence and a reproducible fallback failure

Direct binary64 is a matched speed/image baseline, not an exact oracle. The
targeted 80/100-digit checks include 150 distinct pixels across the six cases.
On the original fixture, selected maximum smooth-count errors are about
610.78 for direct binary64, 243.97 for unguarded perturbation and 98.36 for
unguarded blocks. These are deliberately selected sensitive samples, not a
uniform error distribution or an exhaustive high precision image.

Across both guarded methods, **192 accepted method/pixel pairs** have no
observed bracket violations. The largest accepted smooth-count error is
`4.02334e-7`. This is empirical support for the conditional guards; it does
not validate every accepted pixel or the underlying IEEE allowances.

There are 108 checked fallback method/pixel pairs. In the width-`1e-6` control,
pixel 5853 produces:

| Quantity | Value |
| --- | --- |
| Original escape iteration, both computations | 4635 |
| Native binary128 fallback smooth count | `4634.242890176012` |
| Independent 200-digit smooth count | `4634.2207025921149161557782002499...` |
| Absolute fallback error | `0.02218758389730824557` |
| Difference between independent 160/200-digit calculations | `1.70e-130` |

The native rerun reproduces the recorded result. Exact hexadecimal binary64
parameter and pixel inputs match between C++ and Python, and the additional
reference uses scalar real/imaginary recurrences. The JSON retains those
inputs and full reference values. This rules out mismatched input rounding
as the explanation for this sample.

Fallback results are never counted as guard-accepted. The observed failure
means the combined image cannot be described as meeting the `1e-3` tolerance
everywhere. A robust fallback needs precision escalation with a convergence
or interval test. This sample does not prove a fixed universally sufficient
precision. Nor does it make the numerical counterexample a Lean-certified
instance.

## Verification boundary and next implementation decision

This increment adds **33 explicit proved declarations**: 19 in
`JuliaPolynomialBlock` and 14 in `JuliaPerturbationBlocks`. Both are imported
by the umbrella module. The complete inventory is 1,995 theorem/lemma
declarations in 177 result modules and fourteen support modules. See the
[verification record](verification.md) for the full build and axiom audit.

The practical result is a reusable finite-return representation with a
measurable preparation benefit. The per-pixel path remains the bottleneck.
The next native experiment should measure whether multiple spatially local
references reduce guard failures and high precision restarts, while using
precision escalation for unresolved pixels. The parameter cache should be
evaluated on recorded audio-driven `c` trajectories to measure disk residence,
rebuild frequency and total frame cost. These are proposed experiments, not
observed speedups.

Production stripe averages, orbit traps, distance estimates and derivative
lighting depend on additional orbit information. Their block summaries and
error budgets are still needed; an escape-color result does not certify them.
Runtime integration and any shared deterministic policy remain Rust-owned
under ADR 0001. The current files are isolated research tools, with no runtime
or training behavior changes.

## Reproduction

From the repository root, use its Python environment with NumPy, Pillow,
mpmath and a C++17 compiler with libquadmath:

```sh
.venv/bin/python formal/tools/julia_parameter_reuse.py
.venv/bin/python formal/tools/julia_perturbation_blocks.py
```

The second script builds the native probe with `-O3 -ffp-contract=off` and
warning flags, then regenerates the report, figure and independent worst
fallback check. The first regenerates its interval report and timing data.
Host and library/compiler versions are recorded in the JSON. Timings are
measurements of this host and fluctuate across runs.

From `formal/`, with the unchanged pinned Lean/Mathlib environment:

```sh
lake build --wfail
lake env lean Audit.lean
```
