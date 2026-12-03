# Held-chord seed routing

From 8:51.7 to the end, the preserved studio seed decomposes into a spiral
anchor, timed complex drift, cyan response, magenta response, and a timed
exit toward the final dust seed. The original generator's cyan scalar is
`0.013 × low`; its magenta scalar is `0.008 × (1 − low / 1.5)`. Both
responses are attenuated by the exit blend. Thus this passage's magenta
response is driven by inverse low-band RMS; its high-band seed term belongs
to the earlier pinch section and is zero in the verified held-chord range.

The stored component trace is
`choreography-pinch-held-c-components.json`. The original generator is
`runtime-core/examples/rehearse_lateralus_full.rs`; the independent
`verify_held_seed_components_portable.py` checks the score identity and
sums the captured terms across all 1,954 frames from 8:51.7 onward. The
maximum complex-coordinate error is 3.56e-15, and both cyan and magenta
terms occur in that range. Earlier transition frames require the separate
live-spiral source and are intentionally excluded from this verification.

The scalar coefficients are candidates for editable gains. Recomputing an
edit must preserve the original basis, exit weighting, transition ordering,
and source identity; the stored component vectors and studio RMS evidence
do not by themselves establish a live feature extractor. Other audio
routing, such as kick-driven camera zoom, is separate from this seed motion.
