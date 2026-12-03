# Experimental spectral lock: ordered musical ratios and one-dimensional gestures

Research increment for [#339](https://github.com/rhythmatician/FractalSync/issues/339) and [#264](https://github.com/rhythmatician/FractalSync/issues/264). Companion to the finite marked-branch and rational-resonance results in #331/#332 and the Ramanujan spectrum investigation in #340. This experiment is **opt-in reference planning**, not a new Player controller or Physics constraint solver. The default execution paths and contracts are unchanged.

## Mathematical control

For a selected ordered pair of CycleBank modes A, B, take the observed rational frequency relation f_A/f_B ≈ p/q, reduce p and q, and set

    T* = -2π p/q (mod 2π)
    m(S,T) = exp(-S-iT)
    c(S,T) = m(2-m)/4.

Sampling A once per cycle of B is the explicit timebase convention. In the actual CycleBank wire convention the relation m f_i ≈ n f_j implies p/q=n/m when A=i, B=j (and m/n in the reversed order). Neither the numerator nor the denominator of a raw relation coefficient should simply be assigned to a bulb. Exchanging the pair can change the order, not merely the sign. Ratios differing by an integer give the same sampled multiplier, so this is a deliberately lossy mapping. Order one is excluded at the cusp.

The proposed lock imposes T=T* and leaves S free, reducing local positional degrees of freedom from two to one on the regular chart. A ratio does not encode the generalized phase between modes, or prove that a parameter lies in an attracting component of order q. The actual multiplier on the selected repelling branch has magnitude exp(-S), not one except at S=0.

The strict experiment domain is S<0, Re(m)<1 and |c|<2. The implementation also uses small floating-point margins and a round-trip check. At fixed S<0 the valid marked angular arc is centered at π. Acquiring the target must not take the apparent shorter path across 0/2π. A fixed-radius sweep between valid endpoints may still hit the Map wall: |c|=r sqrt(4+r²-4r cos T)/4, r=exp(-S), so check the endpoints and π when it is in the swept interval. At fixed T, on the marked repelling domain, |c|² increases with r: its derivative is r(r²-3r cos T+2)/4, which is positive because r>1 and r cos T<1. These conventional calculations justify the analytic interval screens; f64 implementation checks are not rigorous interval arithmetic or new Lean theorems.

## Prototype and authority boundary

The isolated [Rust module](../../runtime-core/src/spectral_lock.rs) consumes the actual CycleMode/CycleRelation types. It includes a conservative configurable stateless gate (mode confidence/age, missing observations, consistency of the ordered frequency residual, circular phase variance). Thresholds are hypotheses, not tuned settings. It does not establish freshness, relation history duration, or epoch identity; the caller must establish these. A freshly created relation can have a deceptively small variance. Never treat the gate alone as authorization for automatic live engagement.

The caller explicitly requests one of three reference conditions:
- Off: retain the authored angle.
- Partial bias: acquire an intermediate angle along the marked arc. This is a finite angular blend, **not** a physical soft-attraction force.
- Lock: acquire the exact ratio angle, then issue a radial scale excursion.

Acquisition and each scale move start from rest; requests from a moving state are rejected, rather than dropping velocity or projecting momentum. Quintic progress makes position and velocity continuous at the start/end of each leg (up to floating reconstruction error); the planner supplies analytic velocity from dc/dτ=−m(1−m)(dS/dτ+i dT/dτ)/2. Release means the caller stops using the reference and carries its sampled state forward. No automatic switch, live handoff, or state mutation is implemented. Finite Map-metric samples with headroom are used to screen reference speed; they are not continuous speed, acceleration, force, or energy certificates. Provider failures and infeasible paths are explicit rejections.

The [Rust example](../../runtime-core/examples/check_spectral_lock.rs) exercises the same synthetic ordered pair and three conditions with the existing ManifoldConfig/GeometryProvider. It records each leg's positions, velocities, planned durations, independent dense speed screen, or explicit error.

    cargo test --manifest-path runtime-core/Cargo.toml --lib spectral_lock
    cargo run --manifest-path runtime-core/Cargo.toml --release --example check_spectral_lock -- tmp/spectral-lock-rust.json

Create the output directory before running. The tests cover relation orientation/reduction, invalid and weak evidence, branch/cusp/Map guards, a wall-crossing acquisition, from-rest enforcement, scale/turn preservation, and the velocity/speed screen with the existing analytic geometry fixture. Rust compilation and the real provider example must be checked by CI or a developer with a toolchain. No locally checked Rust results are claimed in this environment.

## Independent numerical/visual comparison

[Script](../../formal/checks/check_spectral_lock_reference.py), [full data](339-spectral-lock-reference-results.json).

    python formal/checks/check_spectral_lock_reference.py --out tmp/spectral-lock

Python 3.13.5, NumPy 2.3.5, Pillow 12.3.0 were used. The script blob is 7151b07f02b159caeacb1ae606d387efd38f7632; source SHA-256 is recorded in the result JSON. It is intentionally a standalone analytic diagnostic, not a Python mirror of runtime authority. The report preserves the numeric values from the run; JSON formatting may differ.

Synthetic A=2 Hz, B=3 Hz fixes the selected inverse turn at 2π/3. From S=-.10 and T=π, acquire at constant S, then perform the same scale excursion to S=-.615 and back, holding each acquired angle. Normalize the three legs to common playback time for comparison; the clip is silent, not a real-time metric-budget or music-alignment experiment. Fixed camera half-width 1.8, 192×192 pixels, 160 escape iterations, same grayscale escape-time display for all three modes. The script regenerates a side-by-side animated GIF and endpoint PNG; large binaries are not committed.

For each settled turn classify the critical orbit at 516 equally spaced outward scale samples (spacing .001). After 8192 burn-in iterations, test least recurrence candidates through period 32 with max residual <1e-9 and cycle derivative magnitude <.99. Weak candidates are unresolved, never promoted to a multiple. Label 0 means the orbit escaped; -1 is unresolved. Repeat with double burn-in: no sample label changed. These are finite numerical classifications, not certified interval enclosures.

| Condition | Settled T | Sampled periods in principal runs | Escaped / unresolved / positive |
|---|---|---|---|
| Off | π | 2 → 4 → 8 → 16, other windows farther out | 141 / 4 / 371 |
| Partial bias | 5π/6 | None detected | 516 / 0 / 0 |
| Locked 2:3 | 2π/3 | 3 → 6 | 390 / 1 / 125 |

The locked period-three run spans sampled S=-.100 through -.187; the period-six run spans -.189 through -.225. Beyond that, all sampled critical orbits escape on this ray. At -.615, the locked parameter is approximately -0.03476046 - 1.54164272i. All three paths stay within the strict marked chart and Map disk in the sampled reference experiment. Largest inverse scale/turn round-trip discrepancy is below 4e-16 in the respective units. See the JSON for every period run and the margins. The midpoint bias need not pass through any attracting component: interpolating twist is not interpolating period, and locking a family is not locking connectedness. This is positive evidence for a targeted, optional family-selective gesture and a useful negative control, not evidence of better musical or visual fit.

## Next acceptance boundary

1. Preserve the actual Rust example results including any GeometryProvider rejection. Compare measured reference speeds and paths with the independent analytic diagnostic, then replay using the canonical renderer and selected point-of-interest presentation.
2. Before exposing a live toggle, add explicit user engagement, epoch/freshness checks, relation dwell and hysteresis (distinct engage/release thresholds), behavior for ambiguous pairs and ratio changes, and continuous state handoff under Physics. Test invalid regions and release at nonzero velocity. An engaged lock is not permission to jump to a new contour. No forced selection of a fundamental or phase origin.
3. For a physical soft lock, derive a bounded covector and compare to the hard reference using the actual metric and force limits. Keep the unconstrained mode available. Test audiovisual fit on real held-out audio and matched visual activity controls. Generalized phase, accent alignment, and subjective rhythm are separate from the chosen resonance family.

Keep #339 and #264 open. No default Controls, CycleBank, Observation, reward, training, or canonical renderer behavior changes. No dependency on the RH proof or on the unmerged parts of #340 is required.
