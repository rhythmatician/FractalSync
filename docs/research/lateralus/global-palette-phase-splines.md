# Swing stored palette-phase curve

The stored score advances palette phase by 0.2 cycles per second from
373.5 to 396 seconds. `global-palette-phase-splines.json` records its two
endpoints in unwrapped cycles. The recovered line matches all 1,350 score
samples within 3.6e-15 cycles. The earlier bridge anchor, entrance envelope,
later slowdown, browser color/stretch processing, and offline insert remain
separate.

The endpoints are locked. Adding interior nodes edits the difference from the
original line; unchanged playback is bit-exact. The edited line uses cubic
Hermite segments, preserving the source slope at both boundaries and sharing
each interior tangent. Its first derivative is continuous at those joins;
second-derivative continuity is not promised.

The server binds reference nodes to the approved score and source evidence.
It rejects altered reference nodes, moved endpoints, overlapping segments,
and concurrent edited scene phase curves. Existing scene edits are retained;
resolve the overlap explicitly before applying a shared phase edit.

```powershell
.venv/Scripts/python.exe scripts/lateralus/recover_global_palette_phase.py
cargo test -p runtime_core --lib choreography_global_brightness
node scripts/lateralus/check_global_palette_phase_http.mjs http://127.0.0.1:3264
```
