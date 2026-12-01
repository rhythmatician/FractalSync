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

## Generator and historical Human replay

`swing-human-rotation-inputs.json` captures the exact pre-spline generator
desired angle, gate zoom and sensitivity to the original Swing/Human target
coefficient over 372–405.3 s. The original generator was independently run
with targets −1.2, −1.1 and −1.0; its desired targets are affine in that
coefficient to 4.45e-16, and replaying its per-frame gate and clamp matches
the three generated angle tracks within 1.78e-15. The original generator
output exactly matches the saved pre-Human rotation input in this interval.

Session commands 39723, 39746 and 39753 apply three successive hold/retime
operations. Their ordered replay matches the approved 399–405.3 s rotation
within 1.16e-13. `verify_swing_human_rotation_portable.py` checks the captured
recurrence, edited counterfactual and those approved frames without the
private temporary files; its final interpolation can use approved frames
immediately after 405.3 s. `recover_swing_human_rotation.py` regenerates the
artifact from pinned local generator trials and the pre-Human source.

This does not yet authorize a bounded edit through 405.3 s: a −0.1 change
to the coefficient leaves approximately −0.04195 radians of accumulated
rotation state during the following solo and finale. Capturing and replaying
the downstream generator and subsequent authored camera edits is necessary
before exposing a persistent endpoint control.
