# Solo 2 pit-stop source directions

The original pit-stop operation derives its cyan direction from the local
fixed-point response at the authored seed and uses a quarter-turn of that
unit vector for magenta. The low and high studio-band inputs are each
smoothed and detrended by Gaussian filters; their signed requests are
respectively scaled by 0.030 and 0.022 and by a timed entry/exit envelope.
The original operation then halves the combined displacement where needed
to stay outside the main cardioid, for up to 18 iterations. See
`recover_pitstop_full_components.py` for the complete source and its two
earlier route constructions.

`verify_pitstop_directions_portable.py` checks the captured source basis,
signed scalar requests, correction, and seed against the SHA-bound approved
score. All 420 owned frames match within 1.11e-16; basis error is at most
2.22e-16. The limiter correction happened to be zero in this studio take.
That does not guarantee a larger gain or another input will stay outside.

The two gain coefficients are candidates for controls if the fixed-point
basis, combined cardioid test, entry/exit envelopes, and neighboring routes
are recomputed. The saved source uses symmetric Gaussian filters and thus
future samples; it is not a causal live audio mapping. Nearest-route
selection and source-clock advance are additional dependencies, not static
independent Cartesian vectors.
