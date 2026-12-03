# Pinch-to-held camera roll timing

The accepted camera holds its inherited unwrapped angle
`29.025433138934257` radians from 8:40.8167, then aligns to the nearest
vertical dust axis `29.845130209103033` radians over 8:47–8:51 using a
quintic smoothstep. It holds the target afterward. Camera zoom is 11× over
the verified pre-roll plateau and roll in the approved score.

`runtime-core/src/choreography_outro_roll_timing.rs` exposes the original
start and end times within `520.8167 ≤ start < end ≤ 531` seconds, retaining
both angle endpoints. The original source has zero first and second
derivatives at each join; moving its timing within the verified holds
preserves those C2 joins. Tests reproduce all 611 plateau/transition frames,
verify exact neutral and atomic invalid edits, and reject a changed frame
that rotates below 2.5×.

The caller must bind the approved score and reject earlier or overlapping
rotation edits that would invalidate the inherited start angle or its
nearest-vertical target. The control does not recompute camera zoom, seed,
or the offline spiral footage; changed framing still needs visual review.
The high-resolution offline insert ends earlier than this editable
window, but that separate asset still has its own identity requirements.
