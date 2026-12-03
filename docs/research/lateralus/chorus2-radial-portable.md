# Chorus 2 radial entry and camera

The historical generator first adds `0.105 × smoothed_low` along the shore
normal, then eases toward the exterior-cardioid seed described in
`chorus2-exterior-portable.md`. The shore-to-exterior lean starts 0.47
seconds after the 231.02-second cue and completes 0.33 seconds later. The
incoming section's 0.7-second quintic blend multiplies this counterfactual
contribution. After the lean, low controls the exterior multiplier radius
with gain 0.012. Cymbal displacement is a separate later operation.

`verify_chorus2_radial_portable.py` reconstructs the source formula and
checks the radial-enabled versus radial-disabled diagnostic difference for
all 1,014 Chorus 2 frames. The maximum error is 3.29e-16. The capture binds
the studio feature and diagnostic file identities. It starts filter state at
the beginning of the song and saves the resulting studio smoothed-low input.

The radial-only diagnostic disables other sources; it does **not** prove that
the same delta can simply be added to the approved composite. The original
cyan heading depends on the seed formed before the lean, so a general gain
edit must rerun the ordered source operations and original section blending.
In the tracked-camera portion, apply the existing branch-guarded fixed-point
processor to the final edited seed and recorded center, using the original
weight. See `point-of-interest-processors.md`; it rejects unsupported branch
crossings and does not guarantee a visually useful landmark. Preserve the
outgoing Solo 1 camera transition as well. Studio RMS is not live detection.
