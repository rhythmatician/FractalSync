# Effect-coordinate rhythm: rational roots, scale hierarchy and visual recurrence

Research increment for [#264](https://github.com/rhythmatician/FractalSync/issues/264), with the Farey/Fibonacci benchmark [#279](https://github.com/rhythmatician/FractalSync/issues/279). Builds on [the marked branch results](271-julia-scale-turn-contours.md) and PR #331. Development-time research only; no runtime, training or reward changes.

## Checked mathematical scope

Write \(P(m)=m(2-m)/4\), \(m(S,T)=\exp(-S-iT)\), and \(c(S,T)=P(m(S,T))\). The marked chart has the exact admissibility condition

\[
\operatorname{Re}m<1\quad\Longleftrightarrow\quad \cos T<e^S.
\]

[JuliaEffectRhythm.lean](../../formal/FractalSync/JuliaEffectRhythm.lean) adds 20 theorem declarations. On the admissible chart it proves the actual marked multiplier is \(m(S,T)\), the inverse-scale observable is \(S\), and the circle-valued turn is \(e^{iT}\). It checks:

| Lean identifier(s) | Checked statement |
| --- | --- |
| effectMultiplier_norm, effectMultiplier_re, admissible_iff | Exact exponential chart and domain. |
| marked_effectParameter, branch_effectParameter, scale_effectParameter, turn_effectParameter | Inverse-coordinate correspondence. |
| repelling_effectParameter_iff, admissible_of_scale_pos, not_admissible_zero_turn | The repelling chart is precisely \(S<0\) subject to admissibility; all angles are allowed at \(S>0\); \(T=0\) is not admissible at \(S\le0\). |
| cardioidInterior_effectParameter_iff | Membership in the image of the open multiplier disk is equivalent to \(S>0\). |
| cardioidBoundary_effectParameter_iff | Membership in the existing unit-multiplier boundary image is equivalent to \(S=0\). |
| resonance_primitive, resonance_boundary, resonance_coordinates | The reduced \(p/q\) multiplier \(\exp(2\pi i p/q)\) has primitive order \(q\) for \(q\ne0\), belongs to the cardioid boundary parametrization, and on the admissible chart has \(S=0,\ U=\exp(-2\pi i p/q)\). |
| grid_time_spacing | Consecutive uniform angular grid crossings have signed time difference \(2\pi/(q\omega)\). The physical timing interpretation requires \(q>0,\ \omega\ne0\); the algebraic statement uses Lean's totalized division. |

The disk and circle images are the classical main cardioid interior and boundary; the checked statements use those images rather than a new proof about the topological frontier of the Mandelbrot set. The center \(c=0\) is omitted by finite exponential coordinates (it lies at \(S\to+\infty\)), and the cusp \(c=1/4\) is excluded by the marked chart. The classical satellite attachment theorem identifies the primitive resonances with the primary period-\(q\) attachments. Lean checks the coordinate and primitive-order identities; it does **not** prove the general complex-dynamical satellite bifurcation theorem here. See #279 for the existing classical root convention.

For \(\omega>0\), a chart-valid path \(T(\tau)=T_0+\omega\tau\) at fixed \(S\) reaches a grid position \(2\pi k/q\) at \(\tau=(2\pi k/q-T_0)/\omega\). A phase offset can be added. The uniform grid contains all \(k\); the exact primary period-\(q\) attachment angles select coprime numerators only. Consequently they need not themselves constitute a uniform beat (e.g., period 4 has two primary roots, not four). For negative \(S\) a full turn is inadmissible, and matching a root angle at \(S<0\) does not imply entering the corresponding component.

Hosted [Lean CI run 111's successful replacement](https://github.com/rhythmatician/FractalSync/actions/runs/46878208005) on commit def7e0baa3553ab8d0ad4d1a1cec4018d7fec916 checked the complete pinned Lean 4.24.0 package with warnings as errors (2,941 build jobs). The project's transitive audit passed all 4,507 declarations with exactly propext, Classical.choice, Quot.sound. All five CI workflows on that commit passed. No local toolchain survived the earlier interrupted session; the hosted build is the verification evidence, not a claim of a local Lean run.

## Reproducing the numerical study

From the repository root, in an isolated Python environment with NumPy, SciPy, Matplotlib and Pillow:

    python -m pip install -r formal/checks/requirements.txt matplotlib==3.10.8
    python formal/checks/check_effect_rhythm.py --out tmp/effect-rhythm --stimuli

[Script](../../formal/checks/check_effect_rhythm.py) and [complete result JSON](../../formal/checks/effect-rhythm-results.json) are committed. The latter is the compact, lossless JSON representation of the generated results.json. It records each sampled period run, candidate event index, template-return index, gap statistic and phase statistic. The figure and seven silent GIFs are generated locally by the command; large binary clips are deliberately not stored in Git. They are reference stimuli, not a canonical Player run or renderer export. No musical recording or copyrighted lyrics are required.

The rerun on 2026-12-02 used Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and Pillow 12.3.0 (the optional repository requirements pin Pillow 12.1.0; record the actual environment instead of asserting an identical pin). OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MPLBACKEND=Agg. The executed script had git blob f57e4a074d426534f5a0b63ace201acc831c5347, byte-for-byte identical to the committed source. The compact result blob is bde046c40d74fe0aaa840b54ad1d24fabf1bc5da; the original indented results.json SHA-256 is 7ec63aa90cec86ab58122322aca389f438ac4a039986ebfe6f8788386716b9db. Floating results may vary slightly with platforms.

### Design

Seven routes share 241 equally spaced twist samples, \(T\in[\pi/3,\pi]\), at \(S=-.01,-.035,-.08,-.16,-.32,-.60,+.12\). All samples and intervening angles are on the marked sheet: the maximum cosine is 1/2, and the smallest \(e^S=e^{-.6}>1/2\). Restricting to one conjugacy half avoids deliberately traversing both conjugate copies as a false recurrence experiment. The positive-scale route is a period-one control; the far negative-scale route is an escaping control. Neither is a strictly activity-matched control. Constant angular increment at fixed S represents constant effect-space speed, not constant Cartesian or mechanical speed. No force-limited trajectory is claimed.

Two rendering settings (48×48 pixels, 96 iterations; 96×96 pixels, 192 iterations) share the same fixed centered camera on the initial-z square of half-width 1.7, escape radius 4 and monotone grayscale escape shading. Resolution and iteration cap change together, so the check does not isolate the source of differences between them. The camera does not track a spiral, and no external oscillation or color modulation is added.

Period estimates use the critical orbit with 8,192 burn-in iterations and 65 subsequent points, with candidates through period 32. A candidate requires maximum recurrence residual <1e-9 and cycle derivative magnitude <0.99. The first recurrence candidate is accepted or left unresolved, not promoted to a higher multiple if its gain fails. This fixes the earlier weak-attraction classifier flaw. Label 0 means escaped; -1 means unresolved, not proven outside or nonhyperbolic. Positive labels are numerical attracting-period candidates, not certified exact least periods or a global component atlas. Weak attraction, slow convergence and arithmetic remain limitations.

For image changes, use the RMS difference between frames four indices apart, smooth with a Gaussian of sigma 1.5 samples, detect peaks with prominence max(0.007, 0.1 times maximum trace) and distance 12 samples. The reported inter-event gap CV uses population standard deviation. None is reported for fewer than three events. Matches are within three sample indices, with the two directed match counts kept separately.

For morphology recurrence, fix template indices 16, 68, 120, 172 before the scan. Compare raw pixel Pearson correlation and log-polar correlation optimized over angular shifts and radial shifts of at most four bins (48 radial samples in [0.08,1.35], 96 angular samples; fixed cropped template, no radial wrapping, translations or reflection). A later return requires a peak at least 0.85, prominence at least 0.05, separation of at least 12 samples from the template, and an intervening dip below 0.70. These are declared heuristic thresholds, not human perceptual thresholds or a proof of self-similarity. Alignment is a diagnostic; it does not assert that the apparent motion is actually just a similarity.

## 1. Constant twist: repeatable events but no reliable automatic beat

| S | Escaped / unresolved / positive period samples | Change peaks low / high | Low→high / high→low matches | High gap CV | Aligned returns low / high |
| ---: | --- | --- | --- | ---: | --- |
| -.010 | 160 / 5 / 76 | 6 / 0 | 0 / 0 | — | 0 / 0 |
| -.035 | 167 / 5 / 69 | 8 / 6 | 5 / 5 | .332 | 0 / 2 |
| -.080 | 186 / 1 / 54 | 8 / 9 | 7 / 7 | .229 | 3 / 2 |
| -.160 | 201 / 0 / 40 | 5 / 5 | 5 / 5 | .268 | 1 / 1 |
| -.320 | 223 / 0 / 18 | 2 / 2 | 1 / 1 | — | 1 / 0 |
| -.600 | 241 / 0 / 0 | 0 / 0 | 0 / 0 | — | 0 / 0 |
| +.120 | 0 / 0 / 241 | 8 / 0 | 0 / 0 | — | 0 / 0 |

Overall 37 low-setting peaks, 22 high-setting peaks, 18 matched in either direction. S=-.16 has five peaks stable within three samples at both settings, so there is a repeatable series of change events in this fixture. S=-.08 has nine high-setting peaks and the smallest high-setting gap CV (0.229), still appreciable variation relative to a steady pulse. Both the near-neutral S=-.01 route and the period-one-only control lose every detected peak at the higher setting. Visual change peaks alone do not identify recurrence or a perceptual beat.

No raw template returns meet the specified thresholds in any of the 56 route/setting/template combinations. Each setting has five aligned template returns in total. Three individual returns are consistent across settings to within three indices: S=-.08, anchor 16 to 49 and anchor 68 to 131/132; S=-.16, anchor 16 to 44/46. This supports some scale/rotation-aligned motif recurrence along selected routes, but no template exhibits a sustained robust repeated train (at most two returns in any one setting). The two high-setting returns at S=-.035 are absent at the low setting. The metrics do not distinguish every kind of visible event or prove perceptual absence of rhythm.

## 2. Scale changes the sampled period hierarchy

Five fixed-twist radial sweeps contain 621 samples of S from -.600 to +.020 in increments of .001. The angles target the classical rational attachment directions, without claiming to follow the internal rays of the satellite components. Reading outward (decreasing S), the observed consecutive runs of at least three samples are:

| T / π | Period sequence in main sampled runs | S intervals for successive runs, near to far |
| --- | --- | --- |
| 2/5 | 5 → 10 | [-.075,-.001]; [-.091,-.078] |
| 1/2 | 4 → 8 | [-.113,-.001]; [-.137,-.115] |
| 2/3 | 3 → 6 | [-.187,-.002]; [-.225,-.189] |
| 4/5 | 5 → 10 → 20 | [-.076,-.001]; [-.094,-.078]; [-.098,-.096] |
| 1 | 2 → 4 → 8 → 16 | [-.369,-.003]; [-.434,-.372]; [-.447,-.435]; [-.450,-.448] |

These are sample ranges, not bifurcation boundary enclosures. Some intervening samples are unresolved or escaping, and more distant real-axis windows contain other periods; see the full runs in the JSON. The sweeps support the hypothesis that scale controls which period-doubling generations are encountered in suitable directions. They do not establish a monotone hierarchy everywhere or a universal relation between scale and period, nor do they imply that traversing a higher-period component produces more perceived beats.

As a conventional analytic cross-check using the previously proved period-two multiplier disk criterion (PeriodTwoAttachment.attracting_iff_disk), on T=π let r=exp(-S). Then m=-r and c=-r(2+r)/4. The disk criterion |c+1|<1/4 is exactly 1<r<sqrt(6)-1, i.e. \(-\log(\sqrt{6}-1)<S<0\). Its lower endpoint is about -.371212, agreeing with the resolved period-two run and the unresolved samples near the expected transition. This real-axis specialization is a conventional deduction, not an additional theorem checked in JuliaEffectRhythm.

## 3. Musical subdivisions, syncopation and polyrhythm

For each change-peak train with at least three events, the script compares \(q=2,\ldots,8\) using mean cos(qT) (fixed phase) and magnitude of mean exp(iqT) (best free phase). A deterministic same-count uniform-location null of 2,000 draws scans the same q values. It does not account for the detector's minimum-spacing constraint, route/setting selection, image autocorrelation or pulse perception. These are exploratory null-tail ranks, not calibrated significance claims.

At the high setting, the three testable trains (S=-.035,-.08,-.16) yield fixed-phase tail ranks .886, .971, .899 and free-phase ranks .706, .721, .992. No train provides evidence for stronger subdivision phase locking than this simple null. The smallest rank over all low/high tests is .352, from the low-resolution period-one control. No independent polyrhythm model has been fitted; free phase alone does not establish syncopation, which requires a perceived metric reference and accent displacement. The short angular interval also limits power, especially for small q. Mathematical exactness of the boundary root grid is not evidence that image-change events occur at that grid.

### Disposition and next smallest experiment

Keep absolute effect coordinates and the rational-ray hierarchy as mathematical and exploratory numerical tools. Keep selected constant-twist routes as stimulus candidates; reject the stronger claim that constant twist automatically creates a regular or musically subdivided visual rhythm on the evidence collected so far. Do not add a period-based reward or control law.

Use S=-.08 and -.16 as candidate clips and +.12 and -.60 as controls, with further activity-matched weak-recurrence routes and separate resolution/iteration and camera tests. Generate silent, fixed-presentation clips at the same duration and speed; avoid showing S, periods or predicted beat positions to raters. Ask for separate ratings of continuous swirl, repeated visual events and regular beat; collect untimed independent event marks and agreement before showing music or candidate clocks. In a later randomized audiovisual comparison use a fixed tempo and metric reference, aligned vs shifted/shuffled event grids and matched-activity noncorresponding controls. Test simultaneous independent pulse streams only if two distinguishable visual event classes can be established; otherwise a polyrhythm test is not identified. This remains HITL work, not completed by the numerical experiment.

The evidence does not answer the original Seahorse Valley specific route comparison, robustness under the canonical renderer, matched mechanical traversal, or whether any listener perceives the relation. Keep #264 and #279 open for these tests.
