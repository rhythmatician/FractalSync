# Human gradient width preview

The historical rehearsal changes the shader's `ncycle` from 32 to 288 between
395.5 and 399 seconds, holds it until 400.95, and returns to 32 by 402. The
two transitions use septic smoothstep. Shader wavelength scales with the
square root of `ncycle`, so 288 produces three times the default wavelength,
not nine times.

The control edits positive `ncycle` values. Endpoint times remain fixed;
their values and interior keys can change. A visible one-second handoff at
each end returns the edit to the original width. Rust evaluates the edited
curve at 240 Hz for the rehearsal adapter. The unedited preview receives no
stream and retains the original continuous browser formula exactly. Stored
score frames, palette phase, saturation, and the separate hue overlay do not
change.

The original rehearsal HTML and palette formula remain unchanged and
hash-bound as source evidence. The server injects a conditional reader into
the served page; its only work is selecting a Rust-produced sample. The
archived offline-render/export path does not yet consume this stream. This is
a rehearsal-preview control, not a claim of export or live Player support.

```powershell
node scripts/lateralus/test_human_gradient_width.mjs
cargo test -p runtime_core --lib choreography_gradient_width
node scripts/lateralus/check_gradient_width_http.mjs http://127.0.0.1:3282
node scripts/lateralus/check_gradient_width_renderer.mjs http://127.0.0.1:3282
```
