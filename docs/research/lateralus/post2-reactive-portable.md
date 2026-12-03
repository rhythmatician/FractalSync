# Post 2 reactive source replay

The historical Post-chorus 2 sequence filters low and high band inputs,
builds an audio-shaped c trajectory with clipping and easing, then derives
the cardioid route's radius from a symmetric 65-tap Gaussian high-pass of
that trajectory's imaginary component. It is not safe to multiply a saved
output delta when an input changes.

`post2-reactive-source.json` captures 1,140 frames of the original studio
generator seed, the later pre-cardioid seed, the recorded 0.16-filtered
low/high inputs, and the Gaussian kernel. Source SHA-256:
`8152e4782a13b34f2530a18ca4c63865395bdb764d54311798fe8bfe5c41e1b1`.
`post2_pre_route` reproduces the later pre-cardioid seed within 2e-12 and
`post2_wobble_radius` reproduces the saved join and arc radii within 1e-12.

`apply_post2_reactive_joint` samples keyed low/high **input scales** in the
range 0–2, defaulting to 1, then reruns the nonlinear source and wobble before
jointly evaluating the recovered join, arc power, endpoint and radius
controls. These scales are explicit new modifiers of recorded filtered
inputs; they are not claims that the historical source contained separate
calibrated RMS gain settings. The operation checks its incoming c against
the approved route and applies all changes atomically.

The independent historical Python probe covers constant low=1.5/high=0.8,
linearly keyed low/high, and simultaneous changes to those inputs plus join,
power, endpoint and radius. The Rust result matches each 961-frame route
within 2e-12; unchanged playback is bit-exact and the bridge target stays
fixed. Probe SHA-256:
`06165269dedb8b998f124f277cf68eb7b15bc3ea430c578078dc6b12447057f5`.

The caller must authenticate the score and all reactive/join/arc source
bytes and reject other overlapping c edits unless their complete source
ordering is replayed. The Gaussian uses future studio samples; the captured
inputs are not a live performance tracker. The exterior check applies to
the cardioid arc, while the preceding blend is not certified exterior.
