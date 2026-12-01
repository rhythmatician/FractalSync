# Causal inverse-branch tracking: proofs, experiments, and limits

Issue [#322](https://github.com/rhythmatician/FractalSync/issues/322) asks whether
the 250-level spiral landmark can be initialized and continued without future
audio or future parameter samples. This increment establishes conditional local
continuation for an already chosen chain and supplied anchor, with several
precise limits. It does not identify the
historical preferred spiral from a new performance.

**Proposed live acceptance contract:** retain branch identity explicitly,
require justified numerical certificates at every inverse level, and keep
visual selection separate from algebraic continuation. The current diagnostic
does not produce rigorous numerical certificates. A chosen
noncritical finite chain with an analytic anchor, in particular a simple
fixed-point anchor, has a genuine local analytic continuation. Selecting
the chain that a future-aware offline reference would have chosen remains a
different problem. Keep #322 open; no general live tracker is enabled.

### Acceptance boundary

**The proved acceptance conditions concern continuation of an already chosen
chain.** Choosing the visually intended spiral, initializing it for a
performance, and reacquiring it after loss remain unresolved.

| Area | Established in this PR | Still required for live use |
| --- | --- | --- |
| Visual selection | A supplied branch word identifies a mathematical chain. | A rule for selecting the intended visible spiral using the permitted information, evaluated with the canonical renderer and held-out performances. Label an authored shot cache separately from general causal selection. |
| Initialization and rebinding | The diagnostic constructs a chain from the present parameter and a specified word. The proofs accept a supplied valid initial chain and anchor. | A validated initializer for supported starting states, a policy for choosing the anchor and word, and explicit identity semantics when rebinding. The diagnostic initializer is not generally validated. |
| Continuation | Conditional local analytic continuation, nearest-root uniqueness, finite-chain displacement bounds, and prefix causality for the same supplied initialization. | Justified hypotheses at every accepted update and a documented interpretation of motion between samples. These results do not establish visual identity or continuity across unknown skipped motion. |
| Numerical certification | Exact-complex theorems accept root floors, residual bounds, parameter/parent uncertainty and distance-evaluation error bounds. Synthetic comparisons provide numerical evidence. | Outward bounds for the actual arithmetic and stored-state uncertainty. A small computed residual or agreement with an mpmath reference does not certify those bounds. |
| Rejection and reacquisition | The diagnostic rejects an update atomically, remains lost, and requires explicit reset into a new identity epoch. | A performance-facing policy for rejected steps, seeks and discontinuities, plus a tested criterion for reacquiring the previous visible landmark. A reset does not establish reassociation. |

Failure of a sufficient continuation test means that this certificate did not
accept the step. It does not by itself establish a branch collision, visual
loss, or the impossibility of a smaller or more accurate validated update.
Any retry must respect the known parameter path and the remaining numerical
uncertainty. Subdivision certifies only the path it actually evaluates; it
does not recover an unknown skipped route or independently validate an already
uncertain state. Retaining a checkpoint for recovery does
not make its landmark coordinates valid at a new, unaccepted parameter.

## 1. State and initialization

For the quadratic family, store an anchor and its inverse ancestors:

\[
z_j^2+c=z_{j-1},\qquad j=1,\ldots,N.
\]

The numerical prototype uses a fixed point as its anchor and a specified
inverse sign word. Its initializer consumes only the present parameter and
that word. It does not use the final seed, reverse the trajectory, or recover
its initial state from a future-aware reference.

For continuation, update the anchor, then update the chain in parent-first
order. At each level, choose the sign of the new square root nearest to the
corresponding stored old root. The full 251-coordinate binary64 payload is
4,016 bytes when packed as two 64-bit components per coordinate. This excludes
container overhead, parameter/anchor metadata, and confidence data.

The full coordinate array is a practical representation, not a minimal-memory
theorem. A validated branch word plus an anchor and parameter can also encode
a chosen chain; sufficiently high precision can recover ancestors from an
endpoint. The needed distinction is between persistent branch identity and an
unqualified rounded endpoint.

The exact Lean recurrence has a fixed mathematical root selector and proves
that identical input prefixes give identical states. That theorem assumes the
same supplied initial chain and input stream of current parameter/anchor
values. It does not certify an arbitrary initializer or anchor producer.

## 2. A quantitative continuation certificate

Let `a` be an old root and `b` the nearer new candidate. Put

\[
e=|b-a|,\quad s=|b+a|,\quad D=|b^2-a^2|.
\]

The checked identities and inequalities are

\[
D=es,\qquad 2|a|\le e+s,\qquad e\le s.
\]

Consequently, for `a != 0`,

\[
|b-a|\le\frac{D}{|a|}.
\]

The sufficient test `D < |a|²` makes the nearer sign strictly unique. A sharper
certificate accepts an independently justified root-magnitude floor `m`, a
target displacement radius `r`, and a perturbation budget `B`:

\[
0\le r<m\le|a|,\qquad D\le B\le r(2m-r).
\]

It proves all of the following:

\[
|b-a|\le r,\qquad
|b-a|\le\frac{B}{2m-r},\qquad
|b|\ge m-r,\qquad
|b+a|-|b-a|\ge2(m-r)>0.
\]

With the exact magnitude `m=|a|`, the denominator approaches `2|a|` for small
steps, matching the local inverse derivative. For a conservative fixed floor it
approaches `2m`. The sign margin is useful for deciding whether distance-evaluation
errors could reverse the selected sign.

### Propagation through the actual chain

For old and new parent equations `a²+c=p` and `b²+d=q`, Lean proves

\[
b^2-a^2=(q-p)-(d-c),\qquad
D\le |q-p|+|d-c|.
\]

If `delta` bounds the parameter step and `E₀` bounds anchor displacement, the
actual nearest-root recurrence satisfies

\[
E_j=\frac{E_{j-1}+\delta}{|z_j^{\rm old}|},\qquad
|z_j^{\rm new}-z_j^{\rm old}|\le E_j,
\]

provided each relevant old root is nonzero. A second finite-chain theorem
uses prescribed radii instead: if the anchor fits `r₀` and every level obeys

\[
0\le r_j<|z_j^{\rm old}|,\qquad
r_{j-1}+\delta\le r_j(2|z_j^{\rm old}|-r_j),
\]

then the entire parent-first update stays inside those radii. These are
finite-step sufficient certificates. A failed inequality withdraws this
certificate; it does not prove continuation impossible.

### Approximate roots and arithmetic evidence

The proofs also expose interfaces for actual numerical error. If old and new
stored roots have parent-equation residuals, their residual magnitudes add to
the parent/parameter change budget. For an approximate root `b != 0` of target
`q` with a certified residual `|b²-q| <= eta`, there is an exact root `beta` with

\[
\beta^2=q,\qquad |\beta-b|\le\eta/|b|.
\]

If the approximate root's sign gap relative to the old root exceeds
`2 eta / |b|`, this nearby exact root preserves the strict nearest sign.
Another theorem handles certified errors in the two reported distances.

These are exact real/complex results. Computing a small residual with ordinary
binary64 arithmetic does not establish an outward error bound on that
residual. The prototype records those residuals as diagnostics; it is not an
IEEE certificate.

## 3. Actual local existence and the limits of branch memory

The regularity module constructs the section

\[
S_r(q)=r\left(\frac{q}{r^2}\right)^{1/2},\qquad r\ne0,
\]

using the principal complex power for the normalized square root. It proves
`S_r(r²)=r`, `S_r(q)²=q`, and the actual derivative `1/(2r)` at the anchor.
The global formula is not globally continuous; regularity holds on its stated
chart and locally around the nonzero anchor.

The constructed germ is also proved to agree locally with the strict
nearest-root rule. For a supplied simple fixed point `p` at the present
parameter, the explicit anchor

\[
P_p(c)=\frac{1-S_{1-2p}(1-4c)}{2}
\]

discharges the analytic-anchor premise: it satisfies the actual fixed-point
equation, agrees with `p` at initialization, and has derivative `1/(1-2p)`.
The finite-chain specialization assumes `p²+c₀=p`, `1-2p != 0`, and nonzero
inverse levels. A simple fixed point need not be repelling; these theorems do
not establish Julia membership or rendered visibility.

Composing these sections constructs an actual finite-chain germ from the
present chain. For an analytic anchor and nonzero inverse levels, all finitely
many levels are analytic and nonzero on one common neighborhood. Their
parameter derivatives satisfy

\[
z_j'(c)=\frac{z_{j-1}'(c)-1}{2z_j(c)}.
\]

The shared neighborhood is existential. The result gives no numerical radius
or duration uniform in depth; the neighborhood may be very small. The
quantitative certificates above provide separate sufficient finite-step tests.

Two continuous finite-chain continuations agree throughout a connected domain
when their complete initial states agree, their anchor branches agree
throughout that domain, and the reference inverse levels never vanish. This
is uniqueness of already-existing continuous continuations, not a global
existence theorem.

At a root collision, if the parent derivative differs from 1, no complex
differentiable inverse branch can pass through the zero root. This does not
exclude every possible continuous passage along a particular time path.

### A target-only rule cannot work continuously everywhere

Lean also proves that there is no continuous single-valued square-root
selector on the entire punctured complex plane. The proof uses the
nonvanishing root path

\[
r(t)=1-2t+4it(1-t).
\]

Between `t=0` and `t=1`, its square returns to the same target while the root
changes from `+1` to `-1`. The root never reaches zero.

This is an obstruction for a universal current-target-only selector. It does
not rule out stateful causal continuation, a branch-cut-restricted chart, or
a restricted shot whose radicands do not realize the obstructing loop. It
does not establish that the recorded Lateralus path has such a loop.

Endpoint checks cannot certify an unobserved interval of motion. A numerical
one-root loop has 64 accepted small steps and changes sign. Sampling only its
coincident endpoints produces a zero step budget but misses that sign change.
Subdividing an assumed straight line can validate that interpolant; it cannot
recover an unknown route that happened during dropped samples or a seek.

## 4. Exact reconstruction, conditioning, and finite information

For a fixed exact parameter, an exact deepest endpoint determines every
finite ancestor by forward iteration. Lean proves this directly, including
uniqueness of reconstructed ancestors. There is no exact-arithmetic ambiguity
being inferred from the issue's binary64 experiment.

The same module proves the exact error identity

\[
f_c^n(x)-f_c^n(y)
=(x-y)\prod_{k=0}^{n-1}\bigl(f_c^k(x)+f_c^k(y)\bigr).
\]

Taking norms gives the full secant amplification, and the theorem is connected
to actual ancestor reconstruction. If every factor modulus is at least
`L > 1`, endpoint error grows at least geometrically as `L^n`.

There is a separate finite-information theorem. At `c=0`,

\[
f_0^N(z)=z^{2^N}.
\]

The `2^N` roots of unity give `2^N` distinct endpoints of actual depth-`N`
inverse chains rooted at 1. Any encoder with fewer codes must identify two
different chains, and no decoder from that code alone can recover every chain
prefix. A checked corollary specializes this to depth 250 and a 128-bit code.
It models a code capacity, not a particular IEEE conversion algorithm.

This is a worst-case statement over all branches. It does not prohibit a
prescribed branch word, extra metadata, or a restricted initialization family.

## 5. Reproducible numerical evidence

Run from the repository root using the project Python environment:

```sh
.venv/bin/python formal/checks/causal_spiral_tracking.py
```

The [script](../../formal/checks/causal_spiral_tracking.py) writes the
[complete JSON record](../../formal/checks/causal-spiral-tracking-results.json)
and [rendered diagnostic](../../formal/checks/causal-spiral-tracking/synthetic-landmark-views.png).
The JSON records the observed Python, mpmath, NumPy and Pillow versions. The
numerical research dependencies remain outside runtime/training imports.

The prototype initializes the minus fixed-point branch and a SHA-256-derived
specified inverse sign word. It carries the discriminant root and all 251
chain values. Its diagnostic guard is `|q-r²| < 0.5 |r|²`, together with a root
floor and invalid-arithmetic checks. It compares binary64 continuation with a
separately implemented 90-digit reference, using four substeps along the
piecewise-linear interpolation of the same binary64 parameter samples.

| Predetermined synthetic fixture | Accepted updates | First rejected frame | Maximum error over accepted updates, all 251 levels |
| --- | ---: | ---: | ---: |
| Near default, `-0.7269 + 0.1889i` | 117 | None | `3.465e-16` |
| Different start, `-0.8 + 0.156i` | 128 | None | `3.223e-16` |
| Upper start, `-0.4 + 0.63i` | 121 | None | `3.180e-16` |
| Near parabolic, `0.28 + 0.01i` | 133 | None | `3.044e-16` |
| Smooth perturbation of the default fixture | 117 | None | `3.219e-16` |
| Large steps toward fixed-point collision | 22 | 23 | `5.304e-11` |
| Discontinuous jump | 1 | 2 | `2.335e-16` |

The collision stress loses fixed-point repulsion at **frame 1**. Its later
accepted updates are algebraic continuation only; they are not evidence of
continued repelling-Julia-landmark validity. The largest intermediate-state
error occurs at frame 22, level 9, while endpoint error remains below
`1.978e-16`. A second 180-digit reference with eight substeps agrees with the
first reference to `1.283e-86` over the accepted stress prefix.

### Endpoint reconstruction and rounding examples

- In the causally initialized default fixture, forward reconstruction from the
  rounded endpoint first exceeds `1e-6` after 31 levels. Rounding and retaining
  the initial whole chain gives a maximum coordinate error of `1.098e-16`
  against its high-precision initial state. A 200-digit endpoint reconstructs all 250 ancestors within
  `1.265e-125` in this experiment.
- At `c=0`, two adjacent `2^250`-th roots of unity near angle `2 pi / 7` differ
  by about `3.4728094e-75` and round to the same binary64 complex value. Their
  first ancestors differ by 2. This is a numerical instance illustrating the
  separate cardinality theorem, not a verified IEEE proof instance.
- The loop experiment changes the tracked root from `+1` to `-1`. Every small
  step passes the diagnostic guard; the maximum ratio is `0.09813535`.
  Observing only the coincident endpoints instead retains `+1`, an error of 2.

### Visibility and the original shot

![Synthetic inverse-landmark diagnostics](../../formal/checks/causal-spiral-tracking/synthetic-landmark-views.png)

The six panels are a small standalone escape-time diagnostic, with the chosen
preimage marked by a cross and horizontal width fixed at 0.04. They do not use
the canonical shader, establish an image correspondence, or score perceptual
identity. An arbitrary inverse word can track accurately while missing the
apparent spiral center. Numerical branch continuity therefore does not
discharge visual landmark selection.

The historical trajectory and cached initial state named in #322/#323 were not
present in the inspected `main` snapshot, `ef1c835`. These experiments do not
reproduce the original shot, recover its preferred initial branch, or qualify
as held-out real performances. They test independent, predetermined synthetic
paths, alternative starts, perturbations, and deliberate failures.

## 6. Invalid state, reset, and next steps

The diagnostic lifecycle accepts a whole update atomically. A rejected root
produces no partially updated chain. The session then remains lost until an
explicit reset starts a new identity epoch. Reset constructs another
specified-word chain. There is no visual-selection or reassociation check in
that operation. Fixed-point
repulsion is reported separately from algebraic step acceptance.

The prototype initializes the specified finite fixtures. Its `initialize` and
`reset` functions do not apply the guarded-update checks; they are not general
validated initializers for arbitrary parameters or branch words.

The script checks identical-prefix behavior under different future suffixes,
loss/reset semantics, a discontinuous jump, and 13 arithmetic cases including
NaN/Inf, finite-input overflow, a root floor, coalescence/ties, and a valid
unchanged-root control. The Lean recurrence itself is a total mathematical
specification; its certificate theorems do not implement this lifecycle or
verify the Python code.

The remaining work for #322 is concrete:

1. Make the original Lateralus trajectory, full initial chain and future-aware
   reference reproducible, then compare a specified causal visual initializer
   against that reference and other performances.
2. Define and measure visual salience, framing, visibility loss and reassociation
   using the canonical renderer. A branch word needs a selection rule if the
   goal is the same recognizable spiral rather than an arbitrary preimage.
3. Turn residual, norm, distance and parameter uncertainty into outward numerical
   bounds before treating the Lean inequalities as machine certificates.
4. Choose a documented treatment of continuous sample intervals, dropped
   samples, seeks and discontinuities. A checkpoint is valid only with its
   parameter, anchor, branch identity, precision and confidence metadata.
5. Measure native update/render costs and integrate any shared deterministic
   behavior in `runtime-core` under ADR 0001 only after those checks.

The analytic neighborhood, arithmetic confidence and rendered visibility are
different conditions. None establishes the others by itself. This increment
changes no Physics, Map metric, Controls, ColorIntent, runtime or training gate.

## Proof sources

| Module | Checked scope |
| --- | --- |
| [InverseBranchTracking](../../formal/FractalSync/InverseBranchTracking.lean) | Root existence and uniqueness, coarse/refined displacement, radius and gap certificates, parent/residual budgets, reported-distance errors and exact-root correction |
| [InverseBranchChain](../../formal/FractalSync/InverseBranchChain.lean) | Actual parent-first recurrence, inverse equations, full-chain error/radius propagation and recurrence prefix causality |
| [InverseBranchRegularity](../../formal/FractalSync/InverseBranchRegularity.lean) | Constructed local inverse germs, finite-depth analyticity, common neighborhood, continuous-branch uniqueness, collision obstruction and global target-only selector obstruction |
| [InverseOrbitConditioning](../../formal/FractalSync/InverseOrbitConditioning.lean) | Exact ancestor recovery, endpoint uniqueness and full forward/ancestor error product |
| [InverseBranchInformation](../../formal/FractalSync/InverseBranchInformation.lean) | Actual roots-of-unity inverse chains, finite-code collisions, decoder impossibility and depth-250/128-bit instance |

These are elementary complex-dynamical, analytic and finite-information
arguments formalized for this tracking problem. No research-novelty claim is
made. The [verification record](verification.md) gives the build and axiom audit.
