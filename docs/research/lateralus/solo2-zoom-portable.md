# Guitar Solo 2 camera zoom target

The original generator's Solo 2 camera zoom is 3.7×. A changed target
replays its 0.7-second geometric entrance from Human and the original
0.7-second finale transition. The later historical 7:17.5–7:20 camera warp
is applied to the changed source, rather than offsetting the warped result.

The pre-spline gate changes with that zoom. The processor replays the
original stateful rotation, live-spiral roll and rim-dependent center, and
closing alignment; changing the selected live or closing branch is rejected.
The 3.9× actual-generator and original live-script counterfactual matches
all 7,543 affected frames within 1e-11; the default is bit-exact. New visible
rotation below 2.5× is rejected while existing legacy frames are preserved.

This source-bound seam is for the recorded studio live rehearsal. The caller
must bind the score and exact Swing rotation/live geometry sources and reject
competing seed, camera, rotation and zoom edits until their shared operations
are replayed together. It does not modify or certify the frozen deep-zoom
insert or export. `recover_solo2_zoom_probe.py` reproduces the counterfactual
from the saved local generator and original live-shot outputs.

Zoom and the original Solo 2 linear rotation rate can now be edited
together. Their changed zoom gate and desired angle are evaluated in one
source-clock recurrence before the historical warp and live camera. An
independent 3.9×/0.47 rad/s original-generator and live-shot probe matches
all 7,543 affected frames within 1e-11. Other overlapping c/camera edits and
frozen export remain separate.
