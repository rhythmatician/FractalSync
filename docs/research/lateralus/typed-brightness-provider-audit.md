# Typed brightness provider and migration audit

The source-bound Chorus 2 high-band brightness provider covers frames
13862–14917 at 60 Hz. It authenticates the approved score, weighted high-band
Drive, and the Chorus 2 and Solo 1 component artifacts. It retains the original
sampled base, separately recorded held-low contribution, and high-band route.
The sampled base is pinned reference evidence; it is not an inferred analytic
or editable spline. The provider permits high-band depth edits only and enforces
the final brightness bounds.

Its test checks every frame for bit-exact unchanged playback and compares an
edited high-band gain with the legacy evaluator. The component values also
reconstruct the approved source during provider construction. Input bands and
audio are not dynamically analyzed by this provider.

`scripts/lateralus/audit_routing_migration.py` is a read-only, curated batch
inventory. It verifies pinned source and score bytes, listed component hashes,
clock, normalized half-open coverage and vector lengths. Unclassified source
modules are listed rather than assumed convertible. `--verify` runs identified
Rust tests and records whether each gate proves a typed adapter or only the
legacy evaluator. The report identifies bands hashes as artifact metadata; it
does not claim to have authenticated the user's actual audio or bands.

The Rust batch executor accepts explicitly registered adapters and stages all
requested provider documents transactionally. Each adapter supplies source
hashes, coverage and frame-by-frame neutral/edited parity evidence. Unknown,
duplicate, already-present, invalid and failed candidates are reported; any
failure leaves the input graph unchanged. The first actual adapter covers the
Chorus 2 high-band provider. Finale is not yet an adapter: its disjoint source
coverage and baseline cannot be merged into the same brightness parameter by
the current contiguous-coverage model.
