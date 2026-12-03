# Solo 2 analytic rotation nodes

From 406 to 437.5 seconds the original camera rotation is its captured
entry state plus a 0.46 rad/s linear term and a 0.20-radian sinusoid. The
analytic source matches 1,891 approved frames within 8.89e-14 radians. The
source is unwrapped rotation, not a fitted frame curve.

Interior nodes add a piecewise quintic C2 correction relative to that
original path; fixed endpoint values and source derivatives retain the
Human and finale-warp handoffs. Unchanged playback is exact. An independent
SciPy `BPoly` midpoint trial matches within 2e-11. These interior nodes are
new authoring choices, not historical nodes.

The runtime rejects overlapping rotation edits, newly introduced rotation
below 2.5×, and newly introduced steps beyond the original 0.032 radians per
frame gate. The caller binds the source and score; fixed studio footage and
offline export remain separate.
