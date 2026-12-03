# Ramanujan phase spectra for rational Julia resonances

Research for [#339](https://github.com/rhythmatician/FractalSync/issues/339),
following [#264's effect-coordinate experiment](264-effect-coordinate-rhythm.md)
and merged PR #332. Related work: #252's phase-harmonic relationship observable,
#123's entrainment hypothesis, and #126's falsification protocol.

## Result and intended use

The equally weighted primitive multiplier resonances have an exact arithmetic
spectrum: their angular moments are Ramanujan sums. This connects the existing
effect-coordinate chart to an established representation of periodic signals.
It provides a precise way to group rational phases by denominator. It does not
identify a dynamical orbit period with a number of musical beats.

The candidate diagnostic is the full primitive-frequency subspace, retaining
its complex coefficients or reconstructed component. A single correlation with
a Ramanujan sum can miss a signal in quadrature. Subspace energy fixes that
particular failure, but loses the relative phase needed for synchronization.
Neither descriptor replaces the phase-harmonic relationship observable in #252.

This increment contains exact-real/complex proofs and an offline synthetic
experiment. It does not change runtime authority, the causal CycleBank,
PlayerObservation, Controls, Physics, the renderer, or rewards. The preceding
Julia images and numerical results remain separate evidence.

## 1. The exact connection to effect coordinates

Keep the established convention

\[
P(m)=\frac{m(2-m)}4,\qquad
m(S,T)=e^{-S-iT},\qquad U=e^{iT}.
\]

The marked chart requires \(\operatorname{Re}m<1\), equivalently
\(\cos T<e^S\). For a primitive root
\(m=e^{2\pi ip/q}\), with \(q>1\) and \(\gcd(p,q)=1\), the parameter
\(P(m)\) has scale \(S=0\) and inverse turn
\(U=\overline m=e^{-2\pi ip/q}\). The conventional satellite bifurcation
theorem associates this resonance with a primary period-\(q\) attachment.
The new arithmetic does not prove that complex-dynamical theorem.

Define the unnormalized moment of the complete, equally weighted order-\(q\)
catalog by

\[
A_q(k)=\sum_{\substack{0\le p<q\\(p,q)=1}} U_{p/q}^{\,k}
      =\sum_{\substack{0\le p<q\\(p,q)=1}} e^{-2\pi i pk/q}.
\]

For \(q=1\), use the single root \(1\) only as a separate arithmetic reference.
Its parameter is the excluded cusp \(c=1/4\). It is not a primary satellite or
a valid point of the marked chart.

The classical Ramanujan sum is

\[
c_q(k)=\sum_{\substack{0\le p<q\\(p,q)=1}}e^{2\pi i pk/q}
      =\sum_{d\mid\gcd(q,k)}d\,\mu(q/d),\qquad q\ge1.
\]

The divisor expression is an integer. Conjugation reverses the angular
orientation, so \(A_q(k)=\overline{c_q(k)}=c_q(k)\). Thus the sign convention
does not affect this complete unweighted moment. It still matters for each
individual phase and for comparisons between signals. In particular,

\[
c_q(0)=\varphi(q),\qquad c_q(1)=\mu(q).
\]

These are classical identities, not new number theory. Murty's paper [1]
gives the exponential definition and divisor formula. The project contribution
is the checked connection to the actual marked inverse-turn observable and
the explicit application boundaries.

### Counts and the cusp convention

There are \(\varphi(q)\) primitive order-\(q\) sites. For example:

| Order \(q\) | Positive multiplier phases, in turns | Count |
| ---: | --- | ---: |
| 2 | \(1/2\) | 1 |
| 3 | \(1/3,2/3\) | 2 |
| 4 | \(1/4,3/4\) | 2 |
| 5 | \(1/5,2/5,3/5,4/5\) | 4 |
| 6 | \(1/6,5/6\) | 2 |

The effect turns are the negatives of those phases modulo one turn. The
order-6 catalog has alternating circular gaps \(2/3\) and \(1/3\), not six
uniform subdivisions. Its integer moments over one period are
\(c_6=[2,1,-1,-2,-1,1]\).

Let \(M(N)=\sum_{n=1}^N\mu(n)\). Including the cusp reference exactly once,

\[
C_N(k)=\sum_{q=1}^N c_q(k),\qquad C_N(1)=M(N).
\]

For \(k>0\), a finite rearrangement also gives

\[
\begin{aligned}
C_N(k)
&=\sum_{q\le N}\sum_{\substack{d\mid q\\d\mid k}} d\,\mu(q/d)\\
&=\sum_{d\mid k}d\sum_{j\le N/d}\mu(j)
 =\sum_{d\mid k}d\,M(\lfloor N/d\rfloor).
\end{aligned}
\]

For negative integer harmonics replace \(k\) by \(|k|\); the zero harmonic
is \(C_N(0)=\sum_{q\le N}\varphi(q)\). With only primary satellite orders,
\(q=2,\ldots,N\), and \(N\ge1\),

\[
B_N(k)=C_N(k)-1,\qquad B_N(1)=M(N)-1.
\]

These formulas use unit weight at every primitive phase. Weighting by bulb
area, visual salience, denominator, or a camera-dependent visibility mask
changes the measure. Restricting to an angular subarc changes it as well.
The resulting spectrum need not be a Ramanujan or Mertens sum.

## 2. What the signal representation means

Vaidyanathan's 2014 papers [2,3] develop Ramanujan subspaces and their finite
orthogonal decomposition. Tenneti and Vaidyanathan [4] discuss period
estimation and the distinction between a complete signal period and its
smaller constituent periods. We use their established construction.

For a record of \(L\ge1\) samples and positive \(q\mid L\), define

\[
\mathcal S_q=\operatorname{span}\{n\mapsto e^{2\pi i an/q}:(a,q)=1\}.
\]

This subspace has dimension \(\varphi(q)\). Its orthogonal projector is

\[
(P_qx)[n]=\frac1L\sum_{j=0}^{L-1}c_q(n-j)x[j].
\]

In a conventional \(L\)-point DFT, this retains exactly the bins

\[
\ell=(L/q)a,\quad(a,q)=1,
\quad\text{equivalently}\quad q=\frac{L}{\gcd(L,\ell)}.
\]

The \(q\mid L\) groups partition the DFT bins, including DC at \(q=1\).
Therefore the projections are mutually orthogonal and reconstruct the
record. This implementation reorganizes Fourier information by exact sample
period; it does not add information to a full complex DFT.

Let \(E_q=\|P_qx\|_2^2\). The experiment reports the energy fraction
\(E_q/\|x\|_2^2\) and its per-dimension normalization,
\(E_q/(\varphi(q)\|x\|_2^2)\). Under independent, zero-mean white noise with
variance \(\sigma^2\), expected unnormalized energy is
\(\sigma^2\varphi(q)\). A larger raw energy in a larger subspace is not by
itself evidence for a stronger periodic component.

### Three different period questions

| Question | Appropriate object | Limitation |
| --- | --- | --- |
| Does a particular phase template occur? | Complex coefficient or correlation with a declared template | Depends on phase and template shape. |
| Is there primitive sample-period-\(q\) content? | Full \(\mathcal S_q\) projection | Energy alone discards phase. |
| Is the complete record \(q\)-periodic? | Sum of subspaces \(\mathcal S_d\) for \(d\mid q\) | Contains every proper-divisor period. Least period requires checking active components. |

For example, \(\sin(2\pi n/4)\) has primitive period 4 but zero correlation
with \(c_4[n]=2\cos(2\pi n/4)\) over complete periods. Conversely,
\(\cos(\pi n)+\cos(2\pi n/3)\) has least period 6 while its
\(\mathcal S_6\) energy is zero. Its nonzero components have periods 2 and 3,
whose least common multiple is 6.

For an exact cyclic record, its least period is the least common multiple
of the periods of all nonzero primitive components. With noise, every
component can become nonzero; a thresholded estimator needs a noise model
and validation. The present fixture does not provide a general estimator.

### Relation to the phase-harmonic work

The two-source examples
\(z=e^{3i\theta}+e^{4i\theta}\) and
\(z=e^{5i\theta}+e^{6i\theta}\) have the same interference power
\(2+2\cos\theta\). Their constituent frequencies differ, and a complete
complex Fourier representation retains that difference. With 60 samples
per common cycle, the corresponding discrete periods are respectively
\(20,15\) and \(12,10\). Those numbers are not the primary bulb orders 3,4,5,6.

For phases \(\phi_1=p\theta+\delta_1\),
\(\phi_2=r\theta+\delta_2\), the existing relationship observable is
\(\psi=r\phi_1-p\phi_2\). Changing \(\delta_1,\delta_2\) can change
\(\psi\) while leaving every Fourier magnitude, and hence every \(E_q\),
unchanged. Retaining phase is necessary to represent this relationship;
neither the spectrum nor the invariant determines whether an audience
perceives musical fit.

## 3. Numerical experiment

The reproducible script, complete results, and generated figures are linked
from [the experiment README](ramanujan-phase/README.md). Its declared protocol
covers finite arithmetic, orthogonal decomposition, phase counterexamples,
mixed periods, white-noise dimensionality, tapering, truncation, and detuning.
All signal fixtures are synthetic and offline. Numerical tolerances check
floating-point implementations of exact identities; they are not interval
certificates or guarantees for the runtime.

The run used Python 3.12.16, NumPy 2.3.5 and Matplotlib 3.10.8. The JSON
records the executed script's SHA-256 and all inputs, phase-sweep values,
fixture samples, band energies and noise baselines. The following errors
are absolute maxima over the declared finite checks:

| Check | Scope | Observed result |
| --- | --- | ---: |
| Primitive-root sum versus integer divisor formula | 16,448 pairs, \(1\le q\le64\), \(-128\le k\le128\) | \(1.14\times10^{-14}\) maximum error |
| Integer Ramanujan orthogonality | All 576 pairs \(1\le q,r\le24\), over \(\operatorname{lcm}(q,r)\) samples | Exact integer equality |
| Cumulative divisor/Mertens formula | 2,048 pairs, \(1\le N\le64\), \(1\le k\le32\) | Exact integer equality; complex sum error \(6.96\times10^{-14}\) |
| Ramanujan-kernel projector versus independent DFT matrix | Every \(q\mid60\) | \(7.09\times10^{-15}\) maximum entry error |
| Projector idempotence; sum of projectors versus identity | Every \(q\mid60\) | \(8.33\times10^{-17}\); \(5.56\times10^{-17}\) |
| Signal reconstruction; normalized Parseval sum | Five synthetic fixtures | \(6.81\times10^{-16}\); \(2.23\times10^{-16}\) |
| Band-energy invariance under circular shift | Every one of 60 shifts for each fixture | \(2.78\times10^{-16}\) |

An independent rerun in the same pinned numerical environment reproduced
both JSON and PNG byte for byte. The script SHA-256 is
`16d0a060240fa3fb30c0a1c79276daf5754aa185a674cee3c878db715ec8e2c7`;
the result JSON SHA-256 is
`28ff0596b4b9d25260dbec42cd554aa838a1111b4aaf63f955fdcb9dd0425de4`.
The integer-kernel projector comparison was added as an independent
implementation check after the first run; the declared synthetic fixtures
and analysis settings were unchanged.

At denominator cutoff 64, the complete reference catalog has 1,260 roots,
including the cusp once, and first harmonic \(M(64)=-1\). The satellite-only
catalog has 1,259 roots and first harmonic \(-2\). This is exact finite
cancellation in the stated measure, not a measurement of rendered salience.

### What the counterexamples show

| Fixture | Observation | Consequence |
| --- | --- | --- |
| Period-4 signal in quadrature with \(c_4\) | Scalar captured energy \(3.91\times10^{-29}\); full subspace energy fraction 1 | The scalar correlation can completely miss a valid component. |
| Pure period 3 | All-6-periodic energy fraction 1; primitive-6 fraction about \(3.34\times10^{-31}\) | A detector for all 6-periodic signals also admits proper-divisor periods. |
| Period 2 plus period 3 | Least period 6; energy fractions \(2/3\) and \(1/3\) in bands 2 and 3; primitive-6 fraction about \(1.21\times10^{-31}\) | Least period need not appear as an occupied primitive band. |
| 3:4 versus 5:6 | Ordinary complex interference powers agree within \(1.20\times10^{-14}\); primitive supports are \(20,15\) versus \(12,10\), with half the real-signal energy in each | Keeping the constituent spectrum resolves this envelope ambiguity. |
| Change only the 4-cycle phase by \(\pi/2\) | Relationship phase changes by \(\pi/2\) modulo a turn; band-energy change at most \(1.12\times10^{-16}\); waveform RMS difference 1 | Even the full energy vector cannot determine relationship phase. |

The real period-2 term is a Nyquist cosine, so it has twice the energy of
the equal-amplitude period-3 cosine. That explains the \(2/3,1/3\) split;
it is not a learned musical weighting.

For a nominal five-cycle cosine in 60 samples, the primitive sample-period
is 12. Its retained band fraction changes as follows:

| Extra cycles within the record | Rectangular window | Periodic Hann window |
| ---: | ---: | ---: |
| 0 | 1.000000 | 0.666667 |
| 0.05 | 0.992040 | 0.664455 |
| 0.20 | 0.882417 | 0.632986 |
| 0.50 | 0.373536 | 0.480650 |

The exact DFT projector identities remain valid for the windowed record.
The taper changes the signal and distributes the original tone's energy
among other bands. Truncating the original tone to 53 samples changes the
cyclic embedding: a 53-point decomposition has no band 12, since
\(12\nmid53\). Its non-DC band label 53 describes that embedding, not the
physical period of the tone. These fixtures illustrate dependencies on
window and timebase, not a general robustness comparison between windows.

Across 4,096 Gaussian white-noise records with seed 339, the largest
deviation of mean energy fraction from \(\varphi(q)/60\) was 0.000940.
The record contains per-dimension values explicitly. This is a sanity
check of the dimensional baseline, not a calibrated detector threshold.

![Computed rational-root, phase, mixed-period and detuning comparisons](ramanujan-phase/ramanujan-phase-diagnostics.png)

The earlier #264 result JSON contains event indices and summary statistics,
but not the continuous image-change traces. Those partial-arc summaries
are not treated as a periodic full-circle signal. This increment makes no
new measurement of Julia image recurrence or human audiovisual perception.

## 4. Formal verification boundary

The extension adds **31 explicit theorem declarations** in three modules,
all imported by `formal/FractalSync.lean`:

| Module | Count | Checked scope |
| --- | ---: | --- |
| [RamanujanPhase](../../formal/FractalSync/RamanujanPhase.lean) | 14 | Actual primitive complex-root sums, full-root geometric sum and exact-order partition, Möbius inversion and integer divisor formula; zeroth/first harmonics, conjugation, periodicity, denominator-one correction and cumulative first harmonic. |
| [JuliaRamanujanPhase](../../formal/FractalSync/JuliaRamanujanPhase.lean) | 12 | Distinct actual parameter catalogs of cardinality \(\varphi(q)\), disjoint orders, marked-chart validity and zero scale, complete reduced rational representatives, excluded cusp, and actual `inverseTurn` moments equal to the arithmetic spectrum. |
| [RamanujanSummatory](../../formal/FractalSync/RamanujanSummatory.lean) | 5 | Finite divisor/quotient bijection and sum rearrangement; the general cumulative Mertens formula and its satellite-only correction, including the actual geometric catalog. |

The main arithmetic theorem is `rootSpectrum_eq_divisorSpectrum`. The direct
geometric connection is `catalog_turn_spectrum`. The final combined statement
is `catalog_cumulative_spectrum`:

\[
\sum_{q=2}^{N}\sum_{c\in C_q}U(c)^k
 =\sum_{d\mid k}d\,M(\lfloor N/d\rfloor)-1,
\qquad N\ge1,\quad k\in\mathbb N,\ k\ne0.
\]

Here \(C_q\) is a finite set of distinct actual parameters, and \(U(c)\)
is the existing marked `inverseTurn` function. The proof establishes the
chart connection and the finite arithmetic; it does not assume the answer
by defining a spectrum to be the divisor formula. Different proper-order
catalogs are also proved disjoint.

The complete cumulative arithmetic formula permits \(N=0\). Removing the
cusp requires \(N\ge1\). All new Lean harmonic indices are natural numbers;
the negative-integer extension described above is conventional, not a new
checked declaration. The nonzero-harmonic guard is essential to the divisor
reindexing. The zero harmonic is handled by the separate totient theorem.

The complete package builds with `lake build --wfail` on Lean 4.24.0 and
Mathlib `f897ebcf72cd16f89ab4577d0c826cd14afaafc7`, reporting **2,949 jobs**.
The updated inventory has **2,088** explicit theorem/lemma declarations in
179 result modules and fourteen analysis-support modules. Reproduce the
package checks from `formal/`:

```sh
lake build --wfail
lake env lean Audit.lean
```

The transitive audit passed **4,559 project declarations**, including
definitions and generated helpers, with only `propext`, `Classical.choice`
and `Quot.sound`. No placeholders, additional axioms or native-evaluation
axioms are accepted. The new statements also received an independent
read-only review of the chart, harmonic and cusp guards.

The general DSP projector and least-period theorems are attributed
conventional mathematics, with the declared finite numerical checks here.
The satellite bifurcation theorem, topological-frontier identification,
RH proof and asymptotic implications, compiled floating-point behavior,
causal period estimation and perceptual consequences are outside the new
Lean theorem inventory. No dependency pin or audit-policy change is needed.

## 5. RH and Farey discrepancy

The Lean FRO/Mathlib Initiative statement of November 21, 2026 certifies
Alpöge's RH statement and proof [5]. Sutherland's verification report [6]
records independent proof-checking and statement comparison. This work
consulted those reports; it did not independently rebuild the RH library.

Every finite identity above is unconditional and predates that proof.
FractalSync retains its existing Lean 4.24.0 and Mathlib pins and imports
no RH proof. The classical consequences of RH can be discussed as external
mathematics; they are not thereby theorems of this project's formal package.

One relevant consequence is the familiar Mertens estimate
\(M(N)=O_\varepsilon(N^{1/2+\varepsilon})\). Substituting it in the finite
formula gives a bound of the same exponent for \(C_N(k)\), for each fixed
nonzero harmonic \(k\). The implied constant can depend on \(k\).
It does not automatically give a uniform bound for a growing range of
harmonics or a useful finite threshold for a musical detector.

The related Franel–Landau criterion concerns the sorted reduced fractions
\(0<r_1<\cdots<r_{L_N}=1\), with
\(L_N=\sum_{q\le N}\varphi(q)\). In this convention the cusp occurs once.
Landau's original argument is available in translation in [7, §5.4]. The
RH-equivalent discrepancy bound is

\[
\sum_{j=1}^{L_N}|r_j-j/L_N|
  =O_\varepsilon(N^{1/2+\varepsilon}).
\]

The resulting mean angular displacement from the matching uniform grid is
\(O_\varepsilon(N^{-3/2+\varepsilon})\), using
\(L_N\sim3N^2/\pi^2\). Mean grid spacing itself is of order \(N^{-2}\).
Consequently this estimate does not establish nearly equal successive gaps
relative to that spacing. It describes distribution of an ideal catalog,
not a train of rendered or perceived events.

## 6. Decisions and remaining experiment

Keep the exact rational-phase catalog as an analytic reference. Keep the
full primitive-period decomposition as an offline diagnostic alongside
ordinary complex Fourier coefficients and the #252 relationship phase.
Drop a lone scalar Ramanujan correlation as a phase-independent detector,
and drop energy-only descriptors as sufficient evidence of synchronization.

The mathematical and synthetic evidence does not strengthen #264's claim
about an automatic visual beat. Its renderer-dependent events, selected
aligned returns, and null subdivision-locking result remain intact. Musical
subdivisions, syncopation, and polyrhythm perception remain hypotheses.

The next empirical step needs an actual declared timebase, phase origin,
causal support, and observed event signal. Compare the new grouping against
the complete DFT, simpler periodicity diagnostics, and phase-harmonic
relationships. Retain controls with identical energy but altered relative
phase, tempo drift, truncated observation, and activity-matched visual
mismatch. Use the existing #126/#241 held-out and blinded judgment protocol
before making an audiovisual-fit or reward claim.

## References

1. M. Ram Murty, [*Ramanujan series for arithmetical functions*](https://hrj.episciences.org/180/pdf), Hardy–Ramanujan Journal 36 (2013), 21–33. Equations (2)–(4) and Theorem 1.
2. P. P. Vaidyanathan, [*Ramanujan Sums in the Context of Signal Processing—Part I: Fundamentals*](https://authors.library.caltech.edu/records/3c8eh-xc275), IEEE TSP 62(16), 4145–4157 (2014), DOI 10.1109/TSP.2014.2331617.
3. P. P. Vaidyanathan, [*Part II: FIR Representations and Applications*](https://authors.library.caltech.edu/records/7s1wb-ghg80), IEEE TSP 62(16), 4158–4172 (2014), DOI 10.1109/TSP.2014.2331624.
4. S. V. Tenneti and P. P. Vaidyanathan, [*Nested Periodic Matrices and Dictionaries: New Signal Representations for Period Estimation*](https://systems.caltech.edu/dsp/astemp/astemp1.pdf), especially §V-C.
5. Lean FRO / Mathlib Initiative, [*Lean verification of the Riemann Hypothesis*](https://leanprover-community.github.io/blog/posts/riemann-hypothesis/), November 21, 2026, checked December 2, 2026.
6. Andrew Sutherland, [*Verification files for the Lean proof of the Riemann Hypothesis*](https://math.mit.edu/~drew/grh/), updated November 27, 2026, checked December 2, 2026.
7. E. Landau, *Remarks on the preceding note*, translated in S. B. Guthery, [*A Motif of Mathematics*](https://webhomes.maths.ed.ac.uk/~v1ranick/papers/farey.pdf), §5.4. Cite the translated original argument, not a new proof by this project.
