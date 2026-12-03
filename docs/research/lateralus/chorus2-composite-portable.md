# Chorus 2 coupled seed and Solo 1 handoff

The original Chorus 2 generator computes the shore seed from smoothed low
RMS, then calculates the cyan heading at that seed. The cyan scalar is
`0.034 × (raw_low − 0.55)`. The shore and cyan responses subsequently fade
under the exterior-seed lean; the original 0.7-second incoming scene blend
also applies. Cymbal displacement is added separately after that blend.
Because the cyan heading depends on the radial-shifted shore seed, changing
the radial source requires recomputing the heading, not adding a stored
radial-only counterfactual to the unchanged composite.

`verify_chorus2_composite_portable.py` reconstructs the original ordered
diagnostic composite for all 1,014 Chorus 2 frames. It agrees with the
historical default diagnostic within 3.38e-16 and that diagnostic agrees
exactly with the approved seed. The compact captured inputs bind the
studio-band and four diagnostic SHA-256 identities. The baseline includes
the incoming previous-section seed and the separate cymbal trace; it is not
an audio-free authored path or a live-input implementation.

At the Solo 1 entrance, the outgoing Chorus 2 view is evaluated at the
frozen time `247.93 − 1e−7`. Its smoothed-low index is also frozen at frame
14,876 because the generator computes the index from that view time. The
result is faded by `1 − smooth((t − 247.93)/0.7)`. The verifier checks the
radial diagnostic through all 42 owned transition frames within 1.47e-16.
An edited radius must propagate through this hold and fade, and must not be
silently dropped at the scene marker.

For camera edits, the existing branch-guarded `apply_tracking_edit` processor
uses the final edited seed, recorded center, and saved fixed-point tracking
weight. The tracking weight extends into the Solo 1 handoff; see
`point-of-interest-processors.md`. The processor rejects unsupported branch
crossings and is not a visual-visibility guarantee. The source feature trace
and diagnostic baseline are recorded studio evidence, not live detection.
