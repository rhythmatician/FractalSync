# Shared outro camera rotation

`global-rotation-splines.json` captures the original camera alignment from
527 to 531 seconds as a single quintic smoothstep in unwrapped radians. It
matches the 240 stored frames within 3.6e-15 radians. Its start angle was
inherited from the preceding camera motion; its endpoint is the chosen
vertical-axis alignment. Neither endpoint can currently be moved.

Adding interior keys edits an additive difference relative to the verified
reference curve. Default playback remains bit-exact. Quintic segments have
zero first and second derivatives at each node, so the edit joins smoothly
to its unchanged neighbors. The preview rejects an overlapping scene-rotation
edit or an edited rotation segment with camera zoom below 2.5×.

The server binds the segment to the score and recovered source hashes. It
does not alter the separate offline deep-zoom footage, whose matched export
has its own camera state.

```powershell
.venv/Scripts/python.exe scripts/lateralus/recover_global_rotation.py
cargo test -p runtime_core --lib choreography_global_brightness
node scripts/lateralus/check_global_rotation_http.mjs http://127.0.0.1:3261
```
