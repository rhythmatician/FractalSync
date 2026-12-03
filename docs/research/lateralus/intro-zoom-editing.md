# Editing intro camera zoom

The approved intro zoom is a quintic smoothstep from 0.72 to 0.82 over the
first 30 seconds, in linear zoom units. It matches the saved score within
1.2e-16 at every source frame. Audio-driven motion and the later guitar swell
remain separate.

Endpoint times stay fixed, while endpoint values and interior keys can be
edited. Adjacent quintic segments have zero first and second derivatives at
each key. Moving the final endpoint also changes the displayed 30–31 s
handoff, which returns the additive zoom difference to zero with matching
first and second derivatives. The first endpoint is at the start of the song
and has no preceding handoff. Unchanged playback remains bit-exact.

The server verifies the approved score, recovered source, reference nodes and
one-second handoff. The preview rejects invalid zooms and overlapping edited
scene zoom curves. This source-specific preview field is a compatibility seam,
not the persistent typed routing graph described in issue #326.

```powershell
cargo test -p runtime_core --lib choreography_intro_zoom
node scripts/lateralus/check_intro_zoom_edit_http.mjs http://127.0.0.1:3270
node scripts/lateralus/check_intro_zoom_source_ui.mjs http://127.0.0.1:3270
```
