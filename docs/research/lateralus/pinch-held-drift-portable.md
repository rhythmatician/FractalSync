# Pinch and held-chord timed seed drift

The original pinch seed adds the timed Cartesian drift
`0.007 sin(0.62 age) + 0.008i sin(0.44 age)`, where age starts at 8:37.05.
It receives the original two-second source ease, 0.7-second section-entry
blend, and attenuation from the recorded live-spiral release. These are
timed source parameters, independent of the separate high-band response.

At the 8:51 held-chord cue, the outgoing pinch drift holds its source age
at `531 − 1e−7 − 517.05` and fades over 0.7 seconds. In parallel, the
incoming held-chord drift `0.005 sin(0.64 age) + 0.009i sin(0.53 age)`
fades in on the same weight. The latter is subsequently attenuated by the
original cubic exit mix beginning at 9:06 over 18.25 seconds. Both terms
must be present during their overlap.

`verify_pinch_held_drift_portable.py` reconstructs the two source formulas,
their handoff, and the captured spiral-release weights. All 2,833 approved
component frames match within 9.70e-19 in complex `c`; the score and spiral
evidence identities are checked. Original source is
`runtime-core/examples/rehearse_lateralus_full.rs`. The saved spiral release
is a studio-dependent offline trajectory, not a live tracker. A timed drift
edit should preserve the other source during the overlap and recompute the
release/exit weights when their parameters change.
