# Swing rotation: source and downstream dependency

The original generator, captured in `swing-camera-target.json`, computes a
27-second smooth target `-1.1 * smooth((t - 372) / 27) * entry`. A
stateful recurrence gates changes to that target against the generator's
**pre-spline** zoom, with a 2.5× threshold and a per-frame angular limit.
The captured initial state, source zoom and recurrence reproduce all 1,620
approved 372–399 s rotation frames to 1.25e-14; run
`verify_swing_camera_portable.py` with that artifact and the approved score.
This output is not an independent spline.

The approved 399 s angle is 8.472380676492689 radians and is held through
the held vocal. Historical command 39753 holds the frame at 399 s and
retimes/interpolates the prior drum-fill shot, blending it back to the old
shot by 405.3 s. Consequently a changed Swing state must propagate through
that hold and the actual ordered fill handoff; simply stopping a difference
at 399 s or changing the Human hold without replaying its release would
create an artificial jump. The fill edit's exact dependency on the earlier
Swing state and on subsequent Human edits still needs its own parity proof.

The gate zoom is captured *before* the later Swing log-zoom smoothing.
Changing the visible Swing zoom therefore does not automatically supply a
replacement gate input. An editable seam must either explicitly retain the
historical gate input or reconstruct and expose its actual upstream source;
it must not silently gate with the visible output. Concurrent rotation and
zoom controls need explicit composition rules. No new behavior is exposed
by this audit.
