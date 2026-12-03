# Chorus 1 mini-Julia kick zoom

The moving-mini camera uses a 0.045 low-band kick coefficient multiplying
the tracked-scale-adjusted zoom and a septic in/out envelope. Its original
source runs from frame 9351 for 669 frames. The later 166.2–170.8-second
edit retimes complete camera samples with linear interpolation; a gain edit
therefore has to be evaluated before this clock warp, not multiplied onto
the final frame after it. `chorus1-camera-components.json` provides the
original baseline zoom, tracking factor and recorded studio attack.

`choreography_chorus1_kick_zoom.rs` evaluates keyed gains at the original
source times, then interpolates the resulting delta through the historical
camera clock. Default gain is an exact no-op, and tests verify the original
source replay, changes after the retime begins, and unchanged neighboring
frames. The source file SHA-256 is
`6e56752ec8630ac0a6c655d1c6d6c8c917c0dc0b6f2d48821fe6565db1fb5261`;
the caller must hash-check it and the reference score. This is a recorded
studio attack, not live audio detection.

The tracking scale depends on c. The new `apply_chorus1_joint` entry point
recomputes the edited seed, its tracking scale and kick zoom together before
the common camera retime; `apply_chorus1_gains` calls it with the original
kick gain. `verify_chorus1_joint_inputs.py` checks the 669-frame seed and
camera sources agree within 4.92e-15 using the original studio bands. A Rust
test demonstrates that summing independent edits misses an interaction.
Callers must use the joint entry point for simultaneous seed/kick changes,
and continue to guard other overlapping camera edits. The independent
frozen offline clip remains unchanged.
