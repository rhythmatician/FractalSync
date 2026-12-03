# Finale camera kick input

`recover_finale_camera_kick_source.py` reconstructs the causal attack from
the beginning of the hash-matched studio bands, then captures its product
with the original entrance and exit envelopes from 437.5 through 484 seconds.
It does not copy audio into the artifact. Replaying the original 0.32 gain
and nine-tap log-domain smoothing reproduces all 2,593 saved multipliers in
`finale-camera-drives.json` within 2.22e-16. The capture includes all filter
neighbors, including the wind-side samples beyond 483.21 seconds.

The output is a recorded studio feature, not a live detector. A changed
gain must be evaluated at each source sample *before* the log smoothing. The
439–439.7-second finale entrance blends the kick multiplicatively with the
previous scene using the quintic transition weight. The later 437.5–440-second
camera clock warp linearly samples that already-composed source, so changing
both gain and clock requires joint evaluation, not independent corrections.

Rotation is another dependency: the original stateful loop uses unsmoothed
zoom. Its vocal override runs until 451.87 seconds; after that, the authored
zoom without any kick is at least 2.8038579× through 483.21 seconds. Thus,
with nonnegative gain, the original gate is saturated and the recorded
rotation remains valid, provided other zoom inputs remain unchanged. This
does not justify applying the feature when another edit changes that gate.

The isolated Rust evaluator applies keyed gain at source time, carries it
through the original geometric handoff and recorded clock interpolation,
and then uses the nine-tap log smoother. The caller must verify both source
file hashes and the score hash and reject overlapping camera edits until
their ordered composition is implemented. It rejects negative gains and
rejects edits that introduce or worsen a rotating frame below 2.5×. The
approved clock-warped entrance already includes such frames; unchanged
legacy frames are retained rather than silently altered. The separate
offline deep-zoom footage is unaffected.
