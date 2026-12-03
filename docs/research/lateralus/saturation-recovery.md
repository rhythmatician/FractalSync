# Stored saturation recovery

The approved studio score's saturation is recovered on all 33,856 frames.
The original generator in `runtime-core/examples/rehearse_lateralus_full.rs`
sets saturation to 0.78 by default, 1.0 in its post-chorus sections, and
0.83 in its bridge sections. Its cue handoff blends adjacent values using
`smooth(x) = x³(10 − 15x + 6x²)`, with the original section-specific
durations. The cue values in the artifact are those used for this studio
render, including the detected crash and fill; they are not a general live
song tracker.

Two later historical edits alter those values:

* Session command 39272 resamples every score field through a one-second,
  septic-eased time warp over 166.2–170.8 s. Linear interpolation acts on
  saturation as well as the camera and seed.
* Commands 39746 and 39776 produce the final Human saturation: the pre-edit
  0.78 saturation fades with septic easing from 397.2 s through 400.95 s,
  then returns over 0.55 s after the fill. The longer fade in 39776 replaces
  the earlier shorter fade, rather than stacking on it.

`recover_saturation.py` reconstructs these operations and checks both the
saved generator and approved score. `test_saturation_recovery.py` separately
replays the scalar formulas for every frame without the generator snapshot or
NumPy; it checks the artifact and approved score against their SHA-256-bound
reference. Its maximum differences are 1.11e-16 for the original generator
values and 1.61e-14 for approved values. Run it with the project virtual
environment's Python interpreter.

This is a reconstruction of the **stored score field**, not proof that the
displayed color is determined by saturation alone. Rehearsal-page color
overlays and the separately rendered deep-zoom passage have their own behavior.
The recovered controls are timed; no RMS or other audio signal drives this
saturation field in the verified score.
