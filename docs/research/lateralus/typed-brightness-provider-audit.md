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
failure leaves the input graph unchanged. Actual adapters cover the Chorus 2
high-band, Post2 raw-low, finale low/kick, and held-chord low providers. Their disjoint 60 Hz baseline segments
and source coverage share one brightness parameter; the uncovered gap remains
unavailable. Each adapter checks authenticated source components and reruns
neutral and changed legacy parity before a batch can commit. The explicit
`/__routing-batch-providers` operation accepts a graph and selected provider
IDs; it returns the candidate graph, per-item results and parity evidence.
Project preview emits separate traces for each covered span. Applying the
returned graph is a host action, and no saved project is silently migrated.
The recorded deep-zoom export remains a separate asset and is not regenerated
by these live preview controls.

The held-chord provider uses the reusable recorded-additive factory. Its
registry descriptor identifies the component and Drive fields, score/bands
identity, source hashes and frame coverage. The factory authenticates actual
source bytes and verifies both the component contribution and the summed
reference for every frame. The held Drive already includes its recorded
entrance and final attenuation; it does not claim live or causal processing.
The Post2 instance keeps its separately captured chaos-low and chaos-high
components as read-only routes, rather than misclassifying them as baseline
automation. Its raw-low Drive retains the recorded takeover weighting; changing
the separate legacy chaos controls still requires a future joint replay.
