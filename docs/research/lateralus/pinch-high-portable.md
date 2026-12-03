# Pinch-harmonic high-band seed response

The original pinch-harmonic generator drives the fixed magenta direction
at `c = −0.745 + 0.113i` with `0.003 × high RMS`. This response is eased
in over two seconds, multiplied by the original 0.7-second section blend,
and then attenuated by the separate recorded live-spiral release weight.
The direction comes from the generator's principal fixed-point inverse
response; it is not a per-frame heading recomputed at the moving seed.

`verify_pinch_high_portable.py` reconstructs this exact response for all
837 pinch frames and 42 held-chord entrance frames against the SHA-bound
component and spiral evidence; the
observed maximum error is 4.34e-19. `recover_pinch_high_inputs.py` captures the
original studio high-band input after verifying the five-band source hash.
These recorded values do not establish live audio detection.

At the held-chord cue, the outgoing pinch view uses the current frame's high
RMS and fades its response with `1 − smooth((t − 531)/0.7)`. This is separate
from the incoming held-chord low-band seed routing.

The 0.003 gain is a source-backed edit candidate. Preserve both timed
envelopes, the outgoing fade and the recorded spiral-release composition,
while keeping the incoming held-chord route separate. If its reference seed or spiral release is edited,
recompute the direction and/or overlay dependencies instead of treating the
captured vectors as universal. Perceptual framing still needs review.
