# Source-bound typed zoom continuation

The authenticated Chorus2 fixture extends the Pre2 typed zoom provider over
frames 12213–17339, at 60 frames per second. It reconstructs the original
entrance, push, Chorus2-to-Solo1 transition, Solo1 hold and Post2 fade as a
persisted analytic authored baseline. The exact expression and reference
source descriptors remain pinned; this fixture does not claim that arbitrary
edits to that baseline are supported.

The original guitar route is active through frame 13861. The same persistent
`camera.zoom.kick` route and depth continue through frame 14072, and are then
inactive. This is source activation, not a scene boundary or a constraint on
the destination's automation. Studio responses are recorded inputs, not live
audio detection. The fixture authenticates the same score and source bytes as
the existing Pre2 provider and rejects out-of-coverage evaluation.

This is an independent provider, not an automatic migration of saved Pre2
graphs or a change to preview/export. Its baseline and evidence scope differ
from the earlier fixture; migration needs explicit validation and must preserve
user route IDs, route depths, edits and ownership before integration.
