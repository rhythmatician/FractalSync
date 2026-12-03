# Typed routing: analytic automation and activation

`bound_analytic` adds stable, uniquely identified constant bindings to an
expression. Binding references must match declared IDs exactly; duplicate,
missing, nonfinite or out-of-bounds bindings are rejected. Bindings cannot
reference other bindings, so they cannot form dependency cycles. `if_less`
selects expression branches at evaluation time. Bindings are constant values,
not keyframed envelopes; hosts enforce source-specific cross-binding constraints.

An envelope may carry a finite in-bounds `fallback`. With keys, it is retained
without affecting interpolation; with no keys, it becomes the evaluated value.
An empty envelope without fallback is invalid. Existing documents without the
optional field keep their previous behavior.

A multiplicative route may name an optional normalized weight source. Rust
then evaluates its log contribution as `weight * log(1 + depth * signal)`.
Both source samples and their evidence ranges must be valid while the route is
active; missing or invalid input cannot silently become zero. Without a weight
source, old documents retain weight one and their serialized form is unchanged.
Segmented automation also accepts bounded analytic and bound-analytic segments;
binding IDs remain unique across the entire document.

The routing document accepts an `analytic` authored value containing a typed
expression over song time in seconds. Constants, arithmetic, powers, clamps,
quintic and septic easing, and piecewise half-open time intervals can be
composed. Expressions have a depth limit of 32 and a node limit of 1,024;
nonfinite constants, invalid intervals, division by zero, nonfinite results,
and values outside the destination's bounds are rejected. This is a general
authored model; these operations do not assert evidence for any song.

Routes optionally contain `active_intervals`, each a half-open song-time
interval. Omission preserves the previous always-active behavior. An inactive
route is reported separately from bypass, zero depth, missing and silent input,
and does not require source evidence for that time. Intervals control route
activation; they do not constrain destination automation or impose scenes.

The existing authenticated Pre2 provider remains unchanged. Chorus 2 source
coverage is not widened by this model change: its original analytic baseline
and the continued kick route still require a source-bound provider and
frame-by-frame replay before the editor can claim complete coverage there.
