# Solo-to-finale camera clock advance

The accepted studio choreography advances zoom and camera rotation together
from 7:17.5 through 7:20 by sampling two saved pre-edit camera channels at
`t + 0.75 × S7((t−437.5)/0.75) × (1−S7(t−439))`. The two input channel
histories are separate; the same clock is applied to both. The stored
`finale-camera-warp.json` captures and hashes the original source samples.

`runtime-core/src/choreography_finale_camera_warp.rs` exposes a constant
advance amount from 0 to 0.75 seconds and keeps the original 0.75-second
default exactly. It interpolates each recorded channel at the edited and
original clocks, then applies the difference. The ease has zero derivatives
through third order at its endpoints, but the sampled camera channels are
linearly interpolated recorded frames; this is not a guarantee that the
resulting camera path is C2. Seed and camera center remain separate.

The Rust test verifies all 151 original frames, unchanged source endpoints,
neutral and invalid edits, and the user's rotation floor. For example,
0.375 seconds is rejected: it produces a frame rotating at about 2.4988×.
Zero seconds and the original 0.75-second setting pass the recorded score
check. The caller must hash the source bytes and bind the approved score,
reject overlapping camera edits, and retain the rejection rather than
silently changing rotation. Other amounts and changed framing need visual
review; this studio clock is not a live performance tracker.
