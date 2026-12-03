# Editing the Swing camera zoom

The stored 371.2–376 s zoom is a quintic Hermite curve in natural-log zoom.
Its start and end velocities and accelerations come from the source evidence;
the end derivatives were fitted from nine pre-edit samples. Unchanged
playback is bit-exact.

Endpoint values and interior nodes may be edited. Endpoint times and source
velocities/accelerations remain fixed. Adjacent segments share interior
tangents and zero second derivatives. Editing an endpoint also applies a
one-second quintic log-zoom difference to the neighboring recorded camera
motion. These two handoff spans are visible in the editor. The difference and
its first two derivatives meet continuously at the handoff boundaries.

The preview rejects an edit that introduces a new frame rotating below 2.5×.
The original stored shot already has 88 such frames: its historical rotation
gate used the pre-spline zoom rather than the visible smoothed zoom. Default
playback preserves those frames; the check does not claim the historical shot
already satisfies the rule. Separate offline footage remains unchanged.

The server binds the reference nodes and endpoint derivatives to the recovered
spline and approved score. Overlapping edited scene zoom curves are rejected
rather than silently combined with this source edit.

```powershell
cargo test -p runtime_core --lib choreography_swing_zoom
node scripts/lateralus/check_swing_zoom_edit_http.mjs http://127.0.0.1:3265
```
