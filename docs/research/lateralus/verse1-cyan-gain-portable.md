# Verse 1 cyan gain

The original Verse 1 lobe response combines a timed wander, cyan response,
magenta response and an articulation-controlled blend toward a precomputed
lobe extent. The cyan coefficient is 0.48. Unlike Verse 2, this branch does
not call the later numerical coupled lobe limiter. A cyan-only counterfactual
with articulation disabled cannot be scaled as though it includes their
interaction.

The original Rust generator now accepts `FRACTALSYNC_VERSE1_CYAN_GAIN` for
source recovery, with unchanged default 0.48. Studio replays at gains 0,
0.24, 0.48 and 0.96 verify the complete source result is affine through the
authored lobe/rest paths and scene joins within 2.22e-16. The default
replay agrees with the approved seed within 1.44e-15. Other output channels
and frames outside the two captured windows do not change beyond 1e-12.
`recover_verse1_cyan_gain.py` stores those replay identities and a
per-frame gain derivative without storing the private recording.

The gain affects frames 5931–9159 and 12213–13861: it controls part of
Pre-chorus 2 as well as Verse 1 and Pre-chorus 1. The runtime seam accepts
0–0.96, the range tested against source replays, with an exact no-op at
0.48. Its source SHA-256 is
`1b934dc7de48cdd8614681e378312a62c935272393bfe1b097b9df0bd8b3c14a`.
The caller must authenticate source and score bytes and guard concurrent
seed changes until their composition is explicitly verified. The feature
input and paths are recorded studio data, not a live detector.

The original transitions can evaluate previous views at frozen cue times.
For this pinned studio path, independent current-time/frozen-time probes
found the frozen contribution below 1.11e-16, and a sinusoidally varying
source-time gain reproduced the saved derivative to 2.22e-16. The separate
`verse1-cyan-clock-proof.json` records the source and probe identities.
This supports keyed gains for these exact captured inputs; edited routes or
other performances require fresh verification.

Changing the gain is not certified to keep c in its intended attracting
lobe. A preliminary Newton audit of candidate vocal-interior annotations
recognized the requested period in 156 of 270 sampled frames at all three
gains 0, 0.48 and 0.96, with no classification disagreements. Newton failure
is inconclusive, and the sampled annotations do not establish the actual
hold/transfer intervals. This is not a lobe-containment guarantee.
