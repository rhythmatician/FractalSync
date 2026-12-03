# Verse 2 routing controls

These controls reproduce the studio rehearsal's Verse 2 response between
178.68 and 203.55 seconds. They use the recorded five-column studio feature
stream, lyric cues, and original lobe-transfer paths. They are not yet a live
audio controller. The source inputs and approved score must match the hashes
checked by the rehearsal server.

| Control | Stored field | Historical value | Meaning |
| --- | --- | --- | --- |
| Cyan low-band full scale | `low_full_scale` | 0.92 | Cyan request is `clamp(low / full_scale, 0, 1)`. Lower values increase sensitivity. This is a divisor, not a gain. |
| Magenta high-band gain | `high_gain` | 0.38 | Multiplies the recorded high-band value before the combined magenta request is clamped. |
| Magenta hi-hat gain | `hihat_gain` | 1.12 | Multiplies the historical hi-hat input. In this recording that input is zero throughout Verse 2, so changing this control has no audible or visible effect. |
| Combined excursion | `excursion_gain` | 1.28 | Multiplies the combined cyan and magenta request before the lobe-bound limiter. |

The hi-hat input is silent because the historical generator reads the attack
array using the lyric-row index, not the current frame index. Preserve that
behavior for this rehearsal; correcting it is a separate change. The UI should
show the 1.12 value as **inactive in this recording**, not claim a live hi-hat
mapping. A future corrected route should have its own source and provenance.

The two requests combine before finding the lobe boundary. The limiter acts on
their combined direction and magnitude, so changing either control can alter
both Cartesian contributions. During a transfer, the generator blends responses
from two lobe targets. The trace's cyan and magenta contribution lanes are a
decomposition of that coupled result, not separate independently limited paths.

The server accepts either a fixed routing object containing all four fields or
`{"timeline": {...}}` with an `interpolation` of `linear` or `smooth` and
keyframe arrays named for the four fields. Each keyframe is
`{"time": seconds, "value": number}` on the studio clock. An empty array keeps
the historical value; nonempty arrays hold their first and last values outside
their keyframes. Times must be finite, nonnegative, and strictly increasing.
Full scale must be positive; the other values must be finite and nonnegative.
These controls change the whole Verse 2 response on that clock, including the
incoming blend; a scene marker does not reset a lane.

The preview recomputes the coupled limiter using the original five-column
features, then applies the difference between edited and default generator
replays to the approved score. Default settings reproduce the score exactly.
The server rejects overlapping seed/path edits that cannot yet be composed
with the recomputed limiter. It also rejects changes to the low/high crossover
signals during Verse 2 while the routing edit is active: the historical replay
does not yet accept retuned five-column input. Crossover edits outside this
interval remain available. Show these errors rather than silently dropping an
edit. Restore the routing to its historical values or revert the conflicting
edit to proceed.

The server freezes and verifies all five historical inputs before accepting a
routing request. If unavailable, show the controls as unavailable with a source
message; do not replace missing inputs with guessed settings. A different
historical input directory can be supplied with
`FRACTALSYNC_VERSE2_SOURCE_DIR`; its contents must still pass the same hashes.
The original score is never overwritten by a preview.
