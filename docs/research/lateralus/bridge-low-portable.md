# Bridge low-band seed response

The original bridge adds `0.005 × low RMS` along the real axis before the
kick section and `0.045 × low RMS` after the detected kick cue at
20,327/60 seconds. Both terms are multiplied by one minus the original
kick-target alignment. The separately computed kick thump is a different
source and must not be absorbed into these gains.

`verify_bridge_low_portable.py` reproduces the source response across all
5,280 frames from 4:49 through 6:17 within 2.33e-17. It includes the
original 0.7-second section transitions, the no-blend kick cue, and the
initial held value sampled at 4:50. From 6:10.5 to 6:11 it blends toward
the low response captured at 6:11; that held endpoint then fades through
the six-second Swing journey. On an ordinary section transition, the
previous timed view receives current-frame raw low RMS, rather than low
frozen at the cue. The held values at 4:50 and 6:11 use their own sampled
studio input frames.

`bridge-low-inputs.json` captures the SHA-bound studio low input needed for
those operations. The two gains are source-backed edit candidates if the
alignment, section selection, and source-time held samples are recomputed.
The recorded studio input is not a live extractor, and changing earlier c or
the Swing endpoint can create additional downstream dependencies.

`runtime-core/src/choreography_bridge_low.rs` implements separate keyed quiet
and kick gains using these exact source times and adds edited-minus-reference
to real `c`. Tests verify all 5,280 source contributions, held-endpoint key
sampling, neutral playback and atomic rejection. Its caller must hash-check
the actual input artifact bytes and reject conflicting seed replacements;
metadata inside the input alone does not prove its contents. This seam does
not by itself add a live audio extractor or wire up the editor.
