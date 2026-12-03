# Shared bridge and Human brightness curves

`global-brightness-splines.json` contains two brightness base curves on the
studio clock. They cross scene tags; those tags are not curve nodes.

- Bridge, 289.5–371.7 s: one quintic segment, maximum sampled base error
  0.0006262 across 4,932 frames. The final 0.3 s before Swing uses a separate
  recorded transition.
- Human rise, 398–400 s: one quadratic ease-out, maximum sampled base error
  9e-15 across 120 frames. The lead-in and subsequent hold remain separate.

These are curves through recovered authored-base components. Recorded audio
Drive remains in the score. The preview adds only the difference between an
edited curve and its unchanged reference, so both default segments preserve
every approved frame exactly. Approximation error concerns the displayed base,
not default playback.

Segment endpoint times and values are locked until neighboring transition
editing is supported. Bridge edits use quintic segments, whose endpoint slopes
are zero. Human starts with its exact quadratic; when interior nodes are added,
the edited curve uses cubic Hermite segments with the original quadratic's end
slopes and shared secant tangents at interior nodes. Thus the edit has matching
first derivatives at segment edges and at interior joins. Neither method
promises second-derivative continuity at every added node.

The server binds the reference nodes to the score and feature hashes. It
rejects a changed reference, changed endpoints, overlapping global segments,
or a simultaneous edited scene brightness base over the same interval. A
user's existing scene edit is not silently discarded. Brightness Drive routes
remain separate and may still be edited.

Rebuild and verify with the repository Python environment:

```powershell
.venv/Scripts/python.exe scripts/lateralus/recover_global_brightness.py
cargo test -p runtime_core --lib choreography_global_brightness
node scripts/lateralus/check_global_brightness_http.mjs http://127.0.0.1:3235
```
