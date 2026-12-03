# Wind shore heading conditioning

During Following our will and wind, the generator sets
`m = exp(iθ)` and `c = m/2 − m²/4`, then requests
`fixed_point_effect_headings(c)` for the cyan and magenta offsets. For this
parameterization, `1−4c = (1−m)²`; on the relevant principal-root chart,
the marked multiplier is mathematically `m` and has magnitude exactly one.
The canonical Rust heading function requires the marked multiplier's
magnitude to be strictly greater than one. It can therefore return a heading
or reject it based on floating-point rounding at this boundary.

`verify_wind_heading_conditioning.py` recomputes the shore using captured,
SHA-bound studio mid/high filter states. All 988 checked frames are within
1e-12 of the unit-multiplier threshold. Eleven frames in the stored trace
have nonzero cyan contribution at that threshold, with peak displacement
0.019541. This is an audit of this studio trajectory, not a complete proof
of how many frames a different platform or changed audio would activate.
The original captured weighted terms live in
`choreography-wind-c-components.json`; the later compositing is recorded in
`choreography-live-spiral-c-components.json`.

A separate Python recreation of the heading guard did not reproduce the
saved cyan and magenta pulses despite reproducing the shore to roughly 1e-16.
Do not substitute that mirror or interpret a failed guard as a stable
mathematical zero. Any editable implementation must use the canonical Rust
operation with its original arithmetic and validate the reference replay;
changed inputs near this threshold need explicit handling and visual review.
Changing the guard or moving off the boundary is a behavior change, not a
lossless recovery. The stored filter states are studio evidence, not a live
feature extractor.
