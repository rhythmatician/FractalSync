# Chorus 2 push through Post 2 zoom

`verify_chorus2_solo_zoom_chain.py` reconstructs the original camera zoom
from the Chorus 2 cue through the first Post 2 transition. It includes the
initial 0.19 entrance factor, the independently filtered low-band kick
attack with gain 0.24, the first-measure push from 1.35× toward 20×, the
septic 20×→3.4× transition, the Solo 1 3.4× hold, and the later 3.4×→1.35×
quintic Post 2 fade and subsequent 1.35× hold through the bridge cue.
All 3,478 approved frames match within 4.94e-13.

This extends the source behind the timing control in
`chorus2-solo-zoom-timing.md`. An editable 20× endpoint must also reevaluate
the earlier push while retaining the kick factor. An editable 3.4× endpoint
must affect the Solo 1 hold and its Post 2 fade. Both must continue to use
the source's original timing and geometric/log-space interpolation; changing
only the middle transition would create a join error.

The canonical Rust timing evaluator now also accepts optional peak and solo
zoom values. Its full-source entry point requires the hash-bound compact
`chorus2-zoom-inputs.json` when those values differ from 20× and 3.4×. Old
timing-only plans retain their original defaults. Tests verify the whole
chain, combined timing and endpoint edits, unchanged channels, neutral
playback, and rejection when the input is unavailable. The caller must
hash-check actual input bytes; the metadata alone does not authenticate them.

The kick-attack trace is recorded studio state whose filter begins before
this excerpt; it is not a live audio detector. The source reconstruction
does not rerun the recorded/stateful camera rotation or change the tracked
center. A candidate implementation must guard rotation against zoom below
2.5× and handle overlapping zoom/rotation edits explicitly. Changed framing
requires review, and frozen offline footage is a separate asset.

The same evaluator accepts optional Post 2 fade start and end times, with
reference defaults 271.71 and 272.41 seconds. The start must be at or after
249.38 seconds and the edited first handoff end; the end must be later than
the start and no later than 289 seconds. Editing these times requires the
same bound kick source and full-chain replay through 289 seconds, even if
the earlier endpoints remain unchanged. This preserves composition with
edits to the Solo 1 zoom. Old plans omit these fields and retain defaults.
The quintic fade meets neighboring holds with zero first and second
derivatives. Reject overlapping zoom or rotation edits across the replay
range unless their composition is explicitly supported.
