# Chorus 2 push through Post 2 zoom

`verify_chorus2_solo_zoom_chain.py` reconstructs the original camera zoom
from the Chorus 2 cue through the first Post 2 transition. It includes the
initial 0.19 entrance factor, the independently filtered low-band kick
attack with gain 0.24, the first-measure push from 1.35× toward 20×, the
septic 20×→3.4× transition, the Solo 1 3.4× hold, and the later 3.4×→1.35×
quintic Post 2 fade. All 2,483 approved frames match within 4.94e-13.

This extends the source behind the timing-only control in
`chorus2-solo-zoom-timing.md`. An editable 20× endpoint must also reevaluate
the earlier push while retaining the kick factor. An editable 3.4× endpoint
must affect the Solo 1 hold and its Post 2 fade. Both must continue to use
the source's original timing and geometric/log-space interpolation; changing
only the middle transition would create a join error.

The kick-attack trace is recorded studio state whose filter begins before
this excerpt; it is not a live audio detector. The source reconstruction
does not rerun the recorded/stateful camera rotation or change the tracked
center. A candidate implementation must guard rotation against zoom below
2.5× and handle overlapping zoom/rotation edits explicitly. Changed framing
requires review, and frozen offline footage is a separate asset.
