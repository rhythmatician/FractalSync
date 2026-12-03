# Guitar Solo 2 rotation rate

The original generator's Solo 2 desired angle is `0.20 * sin(phase) +
0.46 * age`, with rate in radians per second. The recovered control changes
that original linear rate while preserving the oscillation. Its source
sensitivity includes the 0.7-second Human entrance and the frozen-time
finale join.

An independently generated 0.47 rad/s trial matches the source desired
angle to 3.56e-15 and the original gated rotation to 8.18e-14. Replaying the
finale time warp, live-spiral roll/center and closing alignment matches all
7,543 affected frames within 1e-11. Default 0.46 is bit-exact. The runtime
rejects changed/ambiguous roll or closing branches and any newly introduced
visible rotation below 2.5×; accepted results still require visual review.

The supported nominal rate interval is 0.44–0.48 radians per second; branch
and floor checks can reject values within it. This is an isolated recorded
studio live-rehearsal source. Callers must bind score/source hashes, reject
competing c/camera edits and retain separate frozen offline insert/export
handling. `recover_solo2_rotation_probe.py` reproduces the pinned generator
and live-script counterfactual from local historical inputs.
