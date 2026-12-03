# Pinch harmonics and outro palette phase

The approved studio phase from 8:37.05 through the end is an audio-driven
formula with two 0.7-second quintic transitions. During pinch harmonics it
blends a `0.58 + 0.025 × mid` input toward `0.58 + 0.15 × mid × envelope`;
the envelope ramps over two seconds. At 8:51 it blends from
`0.58 + 0.15 × mid` to `0.03 + 0.18 × low + 0.36 × mid`. The recovered
phase adds 18.5 carried cycles. These are phase values, not phase velocities.

`pinch-phase-inputs.json` captures only the original studio mix low and mid
RMS features for this interval. `recover_pinch_phase_inputs.py` checks the
SHA-256 of the original feature file before generating it. The source
formula is recovered in `recover_pinch_outro_phase.py` and the separate
`verify_pinch_phase_portable.py` checks it against the pinned approved score
without the original temporary band file. All 2,833 frames agree within
3.56e-15 cycles.

For editing, the blend timings and the coefficients are source-backed
parameters; replay the actual formula with the input signals rather than
fitting a spline through its output. The captured signals are recorded
studio values, not evidence of a live or performance-independent detector.
Preserve the carried phase and verify continuity when changing either blend.
