# Post-chorus 1 seed orbit

The stable passage from 2:50.8 to 2:58.6833 exclusive uses
`c = -1 + (0.05 + 0.09 × low) exp(0.8i × (t − 168.97))`. The 168.97-second
phase origin predates a later cue edit and must not be replaced with the
displayed section start. This motion is a radial low-band response around
the orbit, not an independently identified cyan or magenta drive.

`recover_post1_orbit_inputs.py` captures the relevant studio low-band input
only after checking its original feature-file SHA-256. Using that compact
input, `verify_post1_orbit_portable.py` reproduces all 473 pinned score
frames exactly and verifies that removing low-band gain changes the seed.
The orbit radius, low gain, angular rate, and phase origin are source-backed
edit candidates. The captured low-band values are recorded studio evidence,
not a live audio extractor.

This proof does not cover the preceding retimed chorus handoff or the
following verse transition. Editing the orbit requires propagating its
changed endpoint through those adjacent operations before claiming smooth
joins or preserving the approved result.
