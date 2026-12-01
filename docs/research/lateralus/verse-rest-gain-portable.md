# Lyric-rest drift source

The original generator adds a curved rest-path bend whose amplitude is
`min(gain × rest_duration, 0.65)`, with gain 0.06. Corrected vocal onsets
give three intervals: 111.9–124.92, 191.7–192.94 and 203.45–204.47 seconds.
The first is the long Verse 1 gap. Its bend is already at the 0.65 cap at
the original setting, so increasing gain cannot make that rest bend larger.

The studio source probes reproduce a varying gain within 4.44e-16, including
the nonlinear cap. The frozen-view probe is zero; simultaneous changes to
the four recovered Verse 1/Pre-chorus drivers interact by at most 5.55e-17
in the original generator replay. The default matches the approved seed
exactly over all three captured intervals. This is a source-time keyed gain
from 0–0.12, not a new live audio analysis.

`verse-rest-gain-inputs.json` SHA-256 is
`c8d4f50d908415e3418ae02c2c015e8ba6d5ed8735ee00e39f02851619ef0d42`.
The caller must authenticate source and score bytes. Composition with the
current editable Verse 2 routing has not been established; guard that
combination until it is replayed. Other unverified seed edits also require
explicit composition. These are rest paths, so no claim of remaining within
one lyric lobe is made.
