# Typed routing: bounded Pre-chorus 2 slice

This is an initial implementation of issue #326, not a whole-song project
migration. `runtime-core/src/choreography_routing.rs` defines a versioned
serializable parameter/source/route document. Parameter and per-connection
depth values are constants or song-clock envelopes. Stable route and depth
IDs survive zero depth, bypass, reordering, serialization, and evaluation.
Source descriptors distinguish raw sampled audio from semantically typed
scalar modulation and include clock, units, bounds, and provenance. This
slice rejects incompatible ports, clocks, dangling references, collisions,
invalid bounds, and unsupported versions. Its deliberately bipartite graph
has external source inputs and parameter destinations; arbitrary processor
edges and feedback are not yet supported.

The Rust projection carries the authored physical value and log value,
route contributions in log zoom, canonical stack bounds and composition index,
per-route depth and source/route
states, and an optional resolved physical value. Missing, invalid, silent,
bypassed, and zero-depth states are distinct. A missing or invalid active
source makes the output invalid rather than silently substituting zero.
Route projections preserve document display order; the evaluator accumulates
in stable route-ID order so reorder leaves the result bit-exact. Stack bounds
are null after a missing or invalid active contribution.
Optional `evidence_scope` persists provider coverage independently of scenes:
parameter and source frame ranges each carry stable IDs and an FPS clock.
`evaluate`, `evaluate_covered` and `evaluate_trace` reject full resolution
outside those ranges; `evaluate_unscoped_ratio_only` is reserved for explicit ratio-only continuation
where no complete parameter output is claimed: its projection is explicitly
`ratio_only` and has `resolved_physical:null`. The authenticated fixture
pins zoom and guitar evidence to [12213,13862), and kick evidence to
[12213,14073); changing this metadata is rejected.
Frame traces explicitly report the clock and half-open coverage. View or
lane visibility is absent from the document and cannot alter evaluation.

The generic evaluator computes `log(base) + sum(log(1 + depth*signal))`
for the supported positive zoom composition. `resolve_pinned` applies an
edited/reference log-ratio to the authenticated recorded frame; unchanged
resolution returns that saved value bit-for-bit, avoiding log/exp roundoff.
The host must authenticate source bytes, synchronize clocks, apply any
required renderer/rotation constraints, and avoid treating invalid output as
zero. No full preview/playback/export authority is claimed yet.

`choreography_pre2_routing_fixture.rs` is an adapter for two verified studio
artifacts. It hashes the actual score, pre-chorus camera evidence, and
Chorus 2 kick evidence before exposing a graph. The graph has one camera
zoom parameter, a constant 1.35× baseline, and persistent guitar/kick route
and depth IDs. Its modulation inputs are **recorded processed responses**:
guitar follow times its original transition envelope, and kick attack times
its original envelope. They are not raw audio or live detection. The graph
is valid for zoom frames 12213–13861 only; the same kick source continues
through frame 14072 under the same route ID. Outside the bounded zoom window,
the fixture refuses to resolve the camera until the next authored baseline
is migrated. It does not claim a complete saved song or editable automation
for the guitar envelope itself.

Authenticated fixture edits may reorder, add, remove, bypass, or set route
depths within 0–1 using the two verified source descriptors. They cannot
replace the pinned baseline or source descriptors in this slice. The
fixture enforces the pre-existing no-worsened rotation-floor constraint.
The original 1,649 zoom frames reproduce the saved frame bit-for-bit via
pinned no-op, and their directly composed physical zoom matches within
2e-12. An edited kick gain matches the existing source evaluator through
the full kick continuation, including Chorus 2. The deep-zoom export insert,
other source windows, arbitrary processors, dynamic audio analysis, and
save/load/preview/export migration remain separate work.

```powershell
cargo test -p runtime_core --lib choreography_routing
cargo test -p runtime_core --lib choreography_pre2_routing_fixture
```
