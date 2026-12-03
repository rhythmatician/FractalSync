# Ramanujan phase diagnostic (#339)

This directory contains computed figures for an offline arithmetic and synthetic
signal study. The source and complete result record are
[`check_ramanujan_phase.py`](../../../formal/checks/check_ramanujan_phase.py) and
[`ramanujan-phase-results.json`](../../../formal/checks/ramanujan-phase-results.json).
Neither is on a runtime or training import path. No musical recording, Julia
render, causal CycleBank estimate, or human judgment is analyzed here.

## Declared protocol

These choices were fixed before the first numerical run. This is a reproducible
diagnostic, not a registered perceptual experiment or statistical discovery test.

1. For every integer `q=1..64` and `k=-128..128`, compare the exact integer divisor
   formula for `c_q(k)` with the complex sum over `0<=a<q, gcd(a,q)=1`. Reduce the
   phase modulo `q` before floating evaluation. Check the first harmonic against
   the Möbius function, the zeroth harmonic against Euler's totient, and the
   integer orthogonality formula over `lcm(q,r)` for all `q,r=1..24`.
2. For every `N=1..64`, `k=1..32`, compare the cumulative spectrum with
   `sum_{d|k} d M(floor(N/d))`. Record the all-root catalog, including the cusp
   reference at `q=1`, separately from the primary-root catalog `q>=2`. The latter
   has first harmonic `M(N)-1`, not `M(N)`. Root weights are all one.
3. Use exactly 60 samples per declared common cycle. Group DFT bins by reduced
   frequency denominator `q=60/gcd(60,k)`. These orthogonal subspaces have
   dimension `phi(q)` for `q|60`; include DC (`q=1`). Check reconstruction,
   Parseval, cross-component orthogonality, and all 60 circular shifts.
4. Compare two-tone records with 3 and 4 cycles against 5 and 6 cycles. Compare
   their ordinary complex interference powers as well as denominator-resolved
   energies. Explicitly retain the conversion from cycles per record to period
   in samples. None of these periods is automatically the period of a Julia bulb.
5. Sweep 129 phases over one turn for a period-four cosine. Compare its scalar
   projection onto one unshifted Ramanujan sum with the full period-four
   subspace. Include a pure period-three signal that is also six-periodic, and
   a least-period-six signal supported only in the primitive subspaces 2 and 3.
6. Change the 4-cycle phase of the 3:4 fixture by `pi/2`. Keep Fourier magnitudes
   fixed and compare the relation phase `4*phi_3-3*phi_4`. This tests a known
   information loss of energy summaries, not perceptual similarity.
7. For a nominal five-cycle cosine, use cycle offsets `0,.05,.2,.5` and compare
   rectangular and periodic Hann windows. Also truncate the unwindowed record
   to 53 samples. A 53-point DFT forces a different periodic embedding; it has no
   period-12 subspace because 12 does not divide 53. Report that loss of model
   applicability explicitly, rather than interpreting the resulting `q=53`
   label as the physical period.
8. Simulate 4,096 real Gaussian white-noise records with seed 339. Compare mean
   energy fractions with the dimension baseline `phi(q)/60`. This prevents
   interpreting larger subspaces' noise energy as privileged rhythmic evidence.

The quantitative checks use small declared floating tolerances, but the integer
identities and their finite ranges are reported separately. The Python checks
are not proofs for arbitrary integers or certificates of IEEE implementations.
The corresponding Lean scope is recorded in the parent research note.

After the first run, a review added an independent implementation check:
construct `P_q[n,j] = c_q(n-j)/60` using the integer divisor formula; compare each
full matrix and each projected fixture against the DFT-bin implementation;
check `P_q²=P_q` and `sum_{q|60} P_q=I`. This checks normalization and sign without
changing the synthetic fixtures or selecting new empirical hypotheses. The
JSON reports both energy fraction and energy fraction divided by subspace
dimension; the latter is a comparison baseline, not another probability.

## Reproduce

From the repository root, using the project's isolated Python environment:

```sh
.venv/bin/python -m pip install numpy==2.3.5 matplotlib==3.10.8
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
  .venv/bin/python formal/checks/check_ramanujan_phase.py
```

The default output paths are the committed JSON and this directory. To keep a
second run separate, pass `--results PATH --figures DIR`. The JSON records the
script SHA-256, exact configuration, library versions, fixtures, all band
energies and phase-sweep samples. The plot is computed from those same results.

## Method and limits

For `q|N`, the subspace consists of DFT characters whose frequencies reduce to
denominator `q`. The projector keeps every such bin, not one scalar correlation
against `c_q`. This is the Ramanujan-subspace construction studied by
P. P. Vaidyanathan, *Ramanujan Sums in the Context of Signal Processing, Parts I
and II* (2014): [Part I](https://authors.library.caltech.edu/records/3c8eh-xc275),
[Part II](https://authors.library.caltech.edu/records/7s1wb-ghg80).
The primitive DFT characterization, shifted-sum span, orthogonality, and
support least-common-multiple rule are also explicit in Tenneti and
Vaidyanathan, [*Nested Periodic Matrices and Dictionaries: New Signal
Representations for Period Estimation*](https://systems.caltech.edu/dsp/astemp/astemp1.pdf)
(2015), Section V-C, equations (13)-(18).

Subspace energy is invariant under circular shift and loses phase information.
An arbitrary signal of least period `q` can distribute its energy among several
proper-divisor subspaces; their support least common multiple supplies the
ideal exact period. Noise, thresholding, arbitrary windows and finite causal
support complicate that conclusion. This study does not implement a production
period estimator or demonstrate audiovisual fit.

Applying the ordinary DFT to a tapered record still gives orthogonal components
and exact reconstruction of that tapered record. The taper redistributes the
original tone's energy across primitive denominators; it does not invalidate
the DFT projector identities. Truncation additionally changes the circular
record length and therefore the available denominator labels.

The rational root catalog is a geometric reference measure on `S=0`; it does
not certify a rendered event train. A root with denominator `q` need not be a
uniform `q`-subdivision pattern: for example, `q=6` has only the two primitive
locations `1/6` and `5/6`. Equal root weights ignore bulb size and perceptual
salience. A full turn at negative effect scale is outside the marked chart.
The previous #264 numerical data are retained unchanged and are not treated as
periodic signals in this experiment.
