# Bridge and Swing seed evidence

The pinned bridge seed from 4:49 to 6:17 decomposes into a real-axis
anchor, a timed six-eighth pulse, low-band response, kick thump, boundary
holds, and interpolated Swing endpoint contributions. The six-eighth seed
pulse is a timed generator input; it is distinct from the recorded
CycleBank phase used for camera breathing.

`verify_bridge_seed_portable.py` sums the captured terms against the
SHA-256-bound approved score without the temporary historical replays. All
5,280 frames match within 4.44e-16 per coordinate. The saved held-thump and
Swing Cartesian terms happen to be zero for this studio performance; their
zero values do not prove the corresponding source can never be active.
Historical source and input hashes are carried by
`choreography-bridge-c-components.json`.

The beginning and Swing transition use captured boundary values; those
values can contain prior audio history. Editing upstream input requires
recomputing the held values and transition rather than treating them as
permanently independent gain lanes. These traces record the studio result,
not a causal CycleBank detector or an independently validated live control.
