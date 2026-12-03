# Verse 1 magenta gain

The original Verse 1 branch combines a 0.14 high-band magenta term with
the cyan term and articulation-weighted lobe motion. Source-controlled
studio replays at magenta gains 0, 0.07, 0.14 and 0.28 reproduce an affine
response within 2.22e-16. Independent probes verify the frozen previous
view contributes below 1.11e-16 and a sinusoidal source-time gain matches
the captured response within 2.22e-16. These facts apply to the pinned studio
paths and inputs, not arbitrary edited paths or another performance.

A simultaneous cyan 0.96 / magenta 0.28 replay differs from the sum of
their individual source responses by at most 3.33e-16 over the full score.
The Rust source controls can therefore compose for this pinned path. Both
affect frames 5931–9159 and 12213–13861, including part of Pre-chorus 2.
The magenta default is 0.14; keyed gain is bounded to the tested 0–0.28
range. The source SHA-256 is
`144ecc072054aff5ff0c283c8e94c406f7746ccbe95ff4c447f786a9ab44d5e1`.
Caller must verify source and score bytes, and guard other seed edits unless
their interaction has been evaluated. Inputs are recorded studio data.

The original Verse 1 branch has no Verse 2-style numerical lobe limiter.
These results do not certify that an edited c stays in its intended lobe;
the separate period audit described in `verse1-cyan-gain-portable.md` is
inconclusive.
