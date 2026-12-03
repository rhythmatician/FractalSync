# Swing seed start offset

The verified studio seed journey uses a held start sampled at 6:11 and a
quintic smoothstep to its endpoint at 6:17. The preceding half-second fades
the moving bridge seed toward that held start. The source spline and its
reference coordinates are in `swing-seed-spline.json`; the earlier transition
is documented in `choreography-bridge-c-components.json`.

`runtime-core/src/choreography_swing_start.rs` adds an optional complex
**offset** to that original start. The offset fades in from 6:10.5 to 6:11,
then fades out under the same 6:11–6:17 quintic start weight. It does not
replace the final endpoint, so the following recorded path remains unchanged.
This offset is a new editable control over the recovered source, not a claim
that the original author used an independent offset knob. Its zero default
preserves the reference exactly.

The Rust tests verify the 360 original journey frames, both transition
boundaries, neutral and invalid edits, and composition with the separately
edited bridge anchor. If both controls change, their offsets add; the Swing
offset is not an absolute endpoint override. The captured camera center in
this interval is an authored timed target, not automatically re-tracked from
the changed seed. Changed framing and other seed-replacing operations need
explicit handling; this module alone is not an editor or visual guarantee.
