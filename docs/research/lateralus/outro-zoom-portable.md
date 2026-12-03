# Held-chord outro zoom

From 8:51 to the end, the original camera zoom combines a timed pullback,
a later exit, and a low-band kick-attack multiplier. At 8:51 the previous
11× zoom blends geometrically into the new curve over 0.7 seconds. Kick
gain is `0.32`, fading smoothly from 9:12.25 over 12 seconds. Pullback is
timed from 8:53; the exit begins at 9:06. The exact formulas and original
timing are in `verify_outro_zoom_portable.py`.

The saved `outro-camera-components.json` supplies the original kick attack
per frame. It was obtained with a causal envelope whose state began before
the excerpt; it is a recorded studio feature, not a self-contained live
detector. The verifier checks the score identity and reproduces all 1,996
approved frames with maximum error 1.11e-15. It also checks that removing
kick gain changes the result.

For editing, recompute the geometric blend and multiplication from the
authored timing and gain; do not fit a single curve to the mixed result.
Changing the incoming pinch camera zoom or the audio source requires
propagating those dependencies. The verifier is evidence, not yet a live
runtime implementation or a change to the approved score.
