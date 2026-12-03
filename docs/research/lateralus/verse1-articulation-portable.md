# Verse 1 articulation source

The original generator multiplies hi-hat-driven Pre-chorus 1 and low-driven
Pre-chorus 2 articulation by 0.8. It modulates the lobe motion and the
connected cardioid lead-in. The cardioid calculation is quadratic in this
amplitude; treating the final difference as a linear gain is inaccurate.
The lobe blend also creates cross terms with the cyan, magenta and timed
wander gains.

`recover_verse1_articulation.py` captures the source polynomial and three
cross terms from independently generated studio replays. A test where all
four gains vary continuously matches the original generator within
6.66e-16; the default matches the approved seed within 1.44e-15. Frozen-view
probes contribute zero on these pinned studio paths, and the source replay
does not change other channels or frames outside the captured windows.

The runtime correction accepts keyed articulation gain from 0 to 1, with
original default 0.8. Apply it after the separately recovered cyan, magenta
and wander lanes, passing their actual keyed controls so the cross terms
are recomputed. Its `verse1-articulation-inputs.json` SHA-256 is
`eac055005d4cbcca68d1fe88524e44ad30cf4feae81807f6ad8631cd35436032`.
The caller must authenticate this source, the score, and any active sibling
sources, and guard other unverified seed edits. These are recorded studio
features and paths, not a live audio detector.

The original Verse 1 branch has no Verse 2-style lobe limiter. Neither this
control nor the source probes certify that changed c remains in the intended
lobe; the candidate period audit is inconclusive.
