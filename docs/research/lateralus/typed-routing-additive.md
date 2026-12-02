# Additive typed routing foundation

Provider graphs can be merged into one persistent document with collision and
clock checks. Provider-scoped partitioning validates every node and rejects
cross-provider routes rather than silently dropping them. Optional edit-policy
descriptors tell the UI which controls are editable; the authenticated provider
remains authoritative when validating a changed graph.

An additive destination may contain non-overlapping recorded baseline segments
and multiple half-open evidence ranges. Segments are sorted by frame, validated
against the same clock and never extrapolate through a gap. Segments may hold
constant, sampled-envelope, analytic or bound-analytic values; nested segmented
values are rejected.

The shared routing document accepts a `brightness` parameter with `add`
composition and a `linear` edit coordinate. New providers can declare the
canonical timeline row with `timeline_parameter`; existing documents may omit
it. The additive evaluator reports authored coordinate, signed contribution,
canonical stack bounds and validity for each route, plus the resolved physical
value. It accepts finite signed depth and recorded control samples with explicit
source bounds, and enforces declared source/destination evidence coverage.
Missing or invalid active sources invalidate the stack; bypass, zero depth,
inactivity and explicit silence remain distinct.

`resolve_pinned` applies the difference between authenticated edited and
reference stacks to a captured frame. Identical stacks return the captured
frame bit-for-bit. The host must authenticate provenance, supply source samples,
and enforce any domain-specific final-output constraints. This core foundation
does not itself reconstruct a historical brightness baseline or migrate a song.
In particular, a captured residual after removing one Drive is not automatically
an authored Automation curve; a provider must identify any remaining drives or
label the residual honestly.
