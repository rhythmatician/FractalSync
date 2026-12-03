# Human runaway seed amplitude

The accepted studio sequence uses a constant runaway amplitude of 0.012.
Its direction comes from the earlier pre-runaway seed path, and its held
vocal motion is reconstructed as the original quintic Hermite curve from
6:39.2 to 6:40.95. The endpoint position and its left velocity/acceleration
come from the original six-sample cubic fit documented in
`human-seed-spline.json`.

From 6:40.95 to 6:41.35, the original source takes a linear candidate from
that endpoint with velocity `(0.01298618460361745, −0.01267610733628902)`
and blends it toward the saved pre-runaway seed with seventh-degree
smoothstep. `verify_human_release_portable.py` reproduces all 24 approved
release frames within 2.78e-17. `audit_human_runaway_gain.py` reruns the full
historical source with amplitude 0.006 and 0.024; scaling the held deviation
and the linear release candidate reproduces those alternate source runs
within 6.46e-14 and 1.69e-14 respectively.

The original join is position-continuous but its fitted Hermite left velocity
differs from the analytic release right velocity by about 0.000122269 in
complex `c` per second. The left acceleration differs from the release's
zero right acceleration by about 0.0107168 in complex `c` per second squared.
These are source-derivative calculations, not visual judgments. The accepted
default is retained exactly; making that join C1/C2 would be a separate
creative change.

`runtime-core/src/choreography_human_runaway.rs` implements the original
constant amplitude as an optional control. It scales the held curve about
its source start and recomputes the original release blend against the
captured pre-runaway input. Rust tests verify neutral playback, the release,
invalid-edit atomicity and the existing period-two-minus camera tracking
after editing. The caller must hash-check `human-runaway-inputs.json`, bind
the approved score, reject conflicting seed edits, and apply the guarded
tracker after the final seed. This does not promise visible framing or live
performance tracking. The endpoint and pre-runaway trajectory are recorded
studio inputs; the original fit itself uses future samples.
