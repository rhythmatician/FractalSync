# Post-chorus 2 camera rotation

The recovered studio rotation covers frames 16303–17339 inclusive, at
60 Hz. It is the output of a stateful zoom-gated recurrence, not a spline
through the final angles. The incoming angle, previous target, and previous
zoom are part of its initial state. At each frame it limits the change in
desired angle to 0.032 radians, scales that change smoothly between zoom 2.5
and 2.75, and accumulates it only when both current and preceding zoom are at
least 2.5.

The pinned evidence in `pre2-post2-camera.json` retains the original desired
angles and gate zooms. The desired angles come from the previous solo's
time-based target faded toward zero; the gate zoom is the original generator
output, which is a separate dependency from the later approved zoom track.
These saved inputs are studio evidence, not independently editable controls
or live audio features.

The verifier also reconstructs the target directly: the solo target is
`0.2 sin(2π(t - 247.93)/(12 × 0.705881)) + 0.46(t - 247.93)` radians.
At 271.71 seconds its last value is multiplied by the complement of a
0.7-second quintic smoothstep. The source samples the solo target just
before the boundary, at `271.71 - 1e-7` seconds. This authored curve matches
the saved target to floating-point precision, so its phase, amplitude,
angular rate, fade start and duration are candidates for editable controls.
They must feed the gate recurrence, rather than replace its output.

Run `python scripts/lateralus/verify_post2_rotation_portable.py` using the
project interpreter. Against the SHA-256-bound approved studio score, the
portable recurrence reproduces all 1,037 saved rotation frames with maximum
absolute error zero. For an editable implementation, recompute the recurrence
from the preserved incoming state whenever the target or gate zoom changes;
do not label the final sampled angles as authored spline nodes. Any edited
gate must use the appropriate upstream zoom rather than silently retaining
this recorded input. Visual continuity into the following passage must also
be checked when the resulting final state changes.
