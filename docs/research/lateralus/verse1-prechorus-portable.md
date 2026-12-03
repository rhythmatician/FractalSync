# Verse 1 and pre-chorus seed verification

`verify_verse1_prechorus_portable.py` checks the saved component evidence
against the SHA-256-bound approved studio score without temporary generator
files. Verse 1 through the first connected lead-in matches all 3,229 frames
within 1.44e-15 per coordinate; pre-chorus 2 and its lead-in match all
1,649 frames within 1.11e-16.

The captured decomposition includes cyan, magenta, articulation, bass,
rest bend, a recorded remainder, and a coupled interaction. Peak interaction
is 0.00585 and 0.000901 respectively in a coordinate. Pre-chorus 1's
articulation uses a hi-hat-sensitive input; pre-chorus 2's uses low-band
input. The original generator, controlled replay commands, and input hashes
are documented in `verse1-prechorus-seed-recovery.md`.

These component traces expose what contributed to this studio performance;
they are not independent linear gains. Editing routing or amplitude must
rerun the coupled lobe and articulation operations, including the
interaction and transition logic. The captured input does not establish a
live hi-hat detector or independently guarantee the held period after an
edit.
