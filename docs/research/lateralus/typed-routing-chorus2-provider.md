# Source-bound typed zoom continuation

Explicit legacy handoff import carries all six timing and zoom values into
source bindings, authenticates reference values and preserves other routes and
providers. An already-edited typed baseline is not overwritten. Current binding
bounds remain narrower than every positive legacy zoom value; unsupported
values are rejected rather than clamped.

The separate explicit `upgrade_baseline_bindings` operation converts an
authenticated expanded graph to a bound analytic expression with stable IDs
for handoff start/end, peak and solo zoom, and Post2 fade start/end. The
provider pins the expression and binding descriptors, checks coupled timings,
and treats an unchanged upgraded graph as neutral. All six controls changed
together match the source evaluator within 2e-12 across the verified span.
These baseline controls currently accept constants only; their ranges do not
yet cover every legacy option.

`upgrade_route_depth_range` explicitly widens authenticated source route
depths to the finite nonnegative floating-point range without changing route
values. A reference graph with widened bounds remains neutral. Song-time
depth envelopes use linear, quintic, or septic interpolation; septic matches
the legacy Smooth setting. Tests compare all three to legacy keyed kick replay
through the complete continuation. The final zoom bounds and no-worsened
rotation constraint still apply; an extreme depth can therefore be rejected
if it produces an invalid or out-of-bounds result.

`import_legacy_gains` explicitly imports either or both legacy guitar and kick
controls into their existing source routes. It checks reference gains, key
ordering, finite nonnegative values and an unedited target route; existing
target edits are not overwritten. Key times and interpolation are preserved,
and deterministic key IDs are assigned. The legacy constant gain is retained
as the typed envelope's `fallback`, even if keys are present or later removed.
Legacy Smooth maps to septic. Import returns a new graph and does not remove
fields from a saved project; a host must validate the candidate and remove only
the imported fields atomically.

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
