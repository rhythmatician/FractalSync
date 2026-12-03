# Pre-chorus 2 to Chorus 2 kick zoom

The same low-band attack contributes a multiplicative camera-zoom pulse with
gain 0.24 across the chorus entrance. It ramps in over 0.36 seconds starting
at 229.12 seconds, stays active across the 231.02-second cue, and fades over
0.35 seconds after the end of the chorus's first measure. It is distinct
from the Pre-chorus 2 guitar-to-zoom contribution. The respective stored
attack sources are `pre2-post2-camera.json` and `chorus2-zoom-inputs.json`;
both come from the same hash-bound studio band stream and retain the filter
state accumulated from the start of the song.

`choreography_chorus2_kick_zoom.rs` applies a keyed source-time gain to the
original multiplier in frames 13748–14072. Default gain 0.24 is an exact
no-op. Tests show that a changed gain composes in either order with the
Pre-chorus 2 guitar zoom and the source-replayed Chorus 2 push/endpoint
control. The caller must authenticate the score and both source files,
guard other overlapping camera edits, and enforce the rotation constraint;
the existing recorded input is not a live audio detector. The seam rejects
edits that introduce or worsen an existing rotation below 2.5×.
