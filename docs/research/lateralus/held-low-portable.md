# Held-chord low-band seed responses

At 8:51, the incoming held-chord seed adds two responses in the fixed
inverse-response basis at `c = −0.745 + 0.113i`: `0.013 × low` along cyan,
and `0.008 × (1 − low/1.5)` along magenta. Both receive the original
0.7-second incoming section weight and the later `1 − exit_mix` weight,
where exit uses cubic smoothstep from 9:06 over 18.25 seconds. The outgoing
pinch high-band motion is a separate response during that entrance.

`verify_held_low_portable.py` reconstructs both original response terms from
the SHA-bound studio low-band input for all 1,996 held-chord frames. Both
match the saved trace exactly in Python, including entry and exit. The
capture script verifies the original five-band source hash. Recorded values
are studio evidence, not a live feature extractor.

The 0.013 cyan gain and 0.008 magenta gain are source-backed control
candidates. Their original operation adds them separately before the exit
blend, so a fixed-seed gain edit can preserve the other contribution and
use these same weights. If the reference seed, timing, or source signal is
edited, recompute the direction and weights; do not assume the studio trace
is universal. Keep the pinch response and the separate kick-driven camera
zoom active on their own paths.
