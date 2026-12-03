# Wind audio-shaped shore source

The original generator's wind passage constructs `m = exp(iθ)` and
`shore = m/2 − m²/4`, with
`θ = 0.78 + 2.22 × smooth(age / 16.47) + 0.24 × (smoothed_mid − smoothed_high)`
and `age = max(0, t − 483.21)`. The smoothed bands use the original 0.018
one-pole filter, initialized at the beginning of the song. The shore is
weighted by the wind entry, the later spiral-settle fade, and the recorded
live-spiral overlay.

`verify_wind_shore_portable.py` recomputes that source and its three
weights from hash-bound studio features and spiral evidence. All 988
captured shore-contribution frames match exactly in Python. This checks the
shore term, not the entire edited seed or image.

The angle and audio coefficients are original authored parameters, but a
change also changes the cyan/magenta headings computed at the shore. Those
headings sit on a strict floating-point validity boundary; see
`wind-heading-conditioning.md`. A safe edit needs the original canonical
Rust calculation and explicit guard behavior, then the recorded overlay and
camera-tracking dependencies. Captured filter states are studio evidence,
not a live feature extractor; the overlay is a recorded path, not a general
causal landmark tracker.
