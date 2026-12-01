# Source-bound typed zoom continuation

The separate explicit `upgrade_baseline_bindings` operation converts an
authenticated expanded graph to a bound analytic expression with stable IDs
for handoff start/end, peak and solo zoom, and Post2 fade start/end. The
provider pins the expression and binding descriptors, checks coupled timings,
and treats an unchanged upgraded graph as neutral. All six controls changed
together match the source evaluator within 2e-12 across the verified span.
These controls currently accept constants only. Their ranges and route-depth
editing do not yet cover every legacy option; preview integration and a
generic binding editor are separate work.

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

This is an independent provider and does not change preview/export. Its
explicit `migrate_pre2_document` operation first validates the old graph
against the authenticated Pre2 provider, then returns a new document with the
expanded pinned baseline and evidence. It preserves route IDs, order, topology,
depth values and envelopes, and bypass state. Existing activation intervals
are intersected with the source's verified coverage; an unrestricted route is
limited to that coverage. The old document is untouched. Loading a saved
project does not silently invoke this migration.
