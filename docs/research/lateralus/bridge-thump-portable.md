# Bridge kick thump seed response

The kick-target thump is separate from the bridge's ordinary low-band
seed response. The original low-band attack first subtracts a 0.09 one-pole
body, thresholds and clamps it, applies a 0.84 peak decay, then passes it
through two 0.46 one-pole smoothing stages. The filters start at the
beginning of the song. Its seed displacement uses the filtered attack above
0.12, a 0.035 smooth knee, gain 0.365 and cap 0.074. Seventh-degree arming
and kick-alignment envelopes weight that result.

`verify_bridge_thump_portable.py` reproduces the captured source through
the bridge and Swing handoffs. All 5,280 frames match within 6.94e-18, and
zeroing gain changes the output. The original gain does not reach its cap
on frames where both arming and alignment are active in this studio take;
a changed gain or input can reach it. `bridge-thump-inputs.json` retains the
recorded filtered studio attack and the original five-band feature hash.

Gain 0.365 is a source-backed edit candidate, but recompute the knee and
cap after changing it rather than scaling the recorded thump vector. The
held boundary thump happens to be zero for this studio take. Keep it separate
from the ordinary 0.005/0.045 low-band seed responses and camera kick zoom.
The saved filter state is studio evidence, not a live feature extractor.

`runtime-core/src/choreography_bridge_thump.rs` implements a keyed version of
the original gain, evaluating its knee, cap, and envelopes again before
adding changed-minus-reference to real `c`. Its test checks all 5,280 saved
source contributions, keyed sampling, cap behavior, neutral playback, and
atomic rejection. The caller must verify actual source-artifact bytes and
guard conflicting seed replacements; the embedded metadata alone does not
authenticate the samples. This module alone is not editor integration.
