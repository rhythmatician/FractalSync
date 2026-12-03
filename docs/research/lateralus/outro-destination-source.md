# Final dust destination

The original held-chord seed moves toward `−10 + 0i` with cubic smoothstep
progress `(t − 546)/18.25`, clamped to 0–1. The movement starts at 9:06
and reaches its target at 9:24.25. Before that interpolation, the generator
retains its separately authored drift, cyan, magenta and other contributions.
The saved exit term matches `−10 × progress` over all 2,833 captured
pinch/held frames within 1.78e-15.

`runtime-core/src/choreography_outro_destination.rs` exposes the original
target as a keyed strictly negative-real source. The changed-minus-reference
target is multiplied by the same cubic weight; other seed contributions
continue to use their original complementary weight. Keeping the target on
the negative real axis preserves the generator's final dust-axis rotation,
`π/2 − arg(−target)/2 = π/2`. A general complex target would require
recomputing the camera roll and is deliberately outside this seam.

Rust tests verify the original exit term, neutral and invalid edits, keyed
endpoint, and composition with held-low and timed-drift edits. The caller
must bind the approved score identity and reject incompatible seed
replacements. Studio timing is not a live song tracker, and negative-real
validation does not promise any particular visual result after an edit.
