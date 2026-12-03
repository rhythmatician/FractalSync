# Intro orbital seed

The original intro seed is an authored orbit whose radius is
`1.88 + 0.19 × low / 1.5`. Its angle follows a timed path from 1.06 radians
toward π, with a seventh-degree braking construction. As the guitar swell
approaches it gradually shifts toward radius 1.7 and adds a short imaginary
clearance, then lands at `−1.7`. The exact source formula is reproduced in
`verify_intro_orbit_portable.py`; the generator is
`runtime-core/examples/rehearse_lateralus_full.rs`.

The swell timing depends on a detected first full-band crash. Captured studio
low/high inputs reproduce the original threshold scan: frame 4,426, or
73.7667 seconds. The swell starts 0.62 seconds before that crash. The
portable verifier checks this crash clock and reproduces all 4,389 approved
seed frames before the swell within 3.15e-16. Input capture checks the original
five-band feature hash; captured samples are studio evidence rather than a
live detector.

The radial gain 0.19 is a source-backed control candidate, but it must pass
through the original approach and clearance envelopes. The later swell and
chorus handoff are separate coupled operations after this verified interval;
edits must propagate through that handoff rather than terminate abruptly at
the edge of this evidence.
