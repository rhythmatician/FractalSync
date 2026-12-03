# Editing the Swing camera center

The source camera aims at the fixed studio target `(-0.73254, -0.24301)`.
Two independent quintic progress curves multiply that complex target: entry
from 372 to 373.1 s and aim from 372.35 to 375.55 s. The source reconstruction
matches both stored center coordinates within 7.4e-15. It is a timed fixed
target, not a moving landmark tracker.

Target coordinates, envelope endpoint values and interior keys are editable;
endpoint times remain tied to the recovered source. A changed start value
blends from the original over the preceding second. Edited end values hold,
then the combined center difference returns to zero from 398 to 399 s before
the separate Human tracking shot. These handoffs are shown in the editor.
Quintic joins preserve first and second derivatives. The edited-minus-source
difference changes both center coordinates together; unedited playback is
bit-exact and the other stored channels remain unchanged.

The server binds the source target and reference envelopes to the approved
score and source hashes. Concurrent edited scene center curves over the same
interval are rejected rather than silently merged. This source-specific
control is a compatibility seam, not the persistent typed routing graph in
issue #326.

```powershell
cargo test -p runtime_core --lib choreography_swing_center
node scripts/lateralus/check_swing_center_edit_http.mjs http://127.0.0.1:3276
node scripts/lateralus/check_swing_center_source_ui.mjs http://127.0.0.1:3276
```
