# Guitar Solo 1 seed verification

`verify_solo1_seed_portable.py` checks the captured Solo 1 source terms
against the SHA-256-bound approved score without the original temporary
diagnostic files. All 1,427 frames match within 2.22e-16 per coordinate;
cyan, magenta and radial responses are each present. The verifier also
checks their saved transition weights and the fixed ratio between the two
low-band requests.

As documented in `solo1-seed-components.md`, the original low-band input
drives both a 0.0014 cyan offset and a 0.004 orbit-radius offset; high-band
input drives a 0.005 magenta offset. Those are separate source requests, but
the first 0.7 seconds mix with the preceding Chorus 2. Its recorded base
there includes that outgoing seed and is not necessarily audio-free.

The trace is evidence from the studio input, not a live feature extractor.
An edited seed can affect the tracked camera in the handoff, so a valid
control must propagate that dependency instead of leaving a recorded camera
center unchanged.
