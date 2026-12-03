# Chorus 1 lead-in and approach kick zoom

The original generator multiplies its current zoom by a low-band kick term
with gain 0.24. Its envelope begins at 150.76 seconds, remains present at
the 152.66-second chorus entrance, and releases after the first measure.
The following historical camera approach geometrically blends the previous
zoom toward 32×; therefore an edit to that prior kick term reaches the
final frame with exponent `1 − dive`, where `dive` is the original septic
approach envelope. It goes to zero at the approach landing. The later
mini-Julia section has a distinct 0.045 kick gain.

`recover_chorus1_leadin_kick.py` verifies the original five-band studio
source and generator hashes, captures the causal attack, and compares all
305 generator camera samples to the saved pre-approach camera and preceding
opening camera exactly. The generator's zoom after the cue is not simply
1.35×: it already contains authored movement. The recorded generator source
is therefore essential to the provenance of the multiplicative term.

The keyed Rust control applies that original operation over frames
9046–9350 and is an exact no-op at gain 0.24. The input SHA-256 is
`9013105655681eab3c99e0b2b5a46e3cca395278baf492b1c7a25eef6fae3325`.
The caller must authenticate score and source bytes and guard unverified
overlapping camera edits. The captured studio attack is not a live audio
detector. Tests cover default playback, keyframed gain, the landing boundary
and invalid settings.
