# Finale camera recovery

## Solo to finale entrance

The original session JSONL commands at lines 42112 and 42274 separately
advanced zoom and camera rotation. Both read their respective pre-edit score
and interpolate the prior channel at `t + shift(t)` over 437.5–440 seconds,
inclusive. The shift is

`0.75 * smooth7((t-437.5)/0.75) * (1-smooth7((t-439)/1.0))`,

where `smooth7(x) = u^4*(35-84u+70u²-20u³)` and `u = clamp(x, 0, 1)`.
The curve is a time warp of recorded channel values, not a fitted camera
position or a standalone zoom spline. The channel inputs differ, but the
warp is shared. `scripts/lateralus/recover_finale_camera_warp.py` reproduced
both approved channels exactly over all 151 frames. The companion
`finale-camera-warp.json` contains the pre-edit interpolation samples,
warp parameters, reference and input hashes, and error results.

## Live spiral approach and reveal

The original `tmp/live-setlist/apply-live-spiral.py` applied the live-depth
shot to `lateralus-rehearsal-camera-bridge-verified.json`. Rerunning it in
the original worktree reproduced approved seed, camera center, zoom and
rotation **exactly for all 2,220 frames from 483 to 520 seconds**. Later
palette edits do not change those values.

The source resamples the earlier offline track with fifth-degree interpolation,
limits the live peak to 24,576×, and blends lens curves in log space. Its
camera target follows a selected inverse-branch landmark as c moves, then
blends toward a repelling fixed point and finally back toward the surrounding
shot. The landmark and camera position are coupled to c; treating center x
and y as unrelated hand-drawn splines would obscure that dependency. This is
the live-depth path, not the separate 10-million-times offline footage.

The minimal extracted inputs are now retained as `live-spiral-inputs.json`:
the original 1,129-point trajectory, selected inverse-branch signs and
landmarks, and the 2,256 corresponding pre-shot seed/camera samples. They
contain no audio. `scripts/lateralus/verify_live_spiral_inputs.py` reconstructs
the tracked shot and matches the approved c, center, zoom, and rotation
bit-for-bit across all 2,256 frames, without the temporary research files.
`capture_live_spiral_inputs.py` records how those inputs were extracted.

The original source and data still live in the original worktree's
`tmp/live-setlist`; their SHA-256 hashes at verification were:

| Input | SHA-256 |
| --- | --- |
| `apply-live-spiral.py` | `9a9fca764084894c4f210de1bfb061a5912fcd7db2cdc2feda3ebb3b17d0502a` |
| `render-inner-eye-smooth-ride.py` | `00d96bc6ed142398137aa12f4e05efdbc17de924431e6e17a4fa392b0819ec09` |
| `render-inner-eye-upper-left.py` | `56630a3a2234c78300aca31bda96c5c5b3c90b91049a2d44139f0bcb38cbb0dd` |
| `render-inner-eye-flank.py` | `459daf60c3da26b860df0abaea213395fc473eacddfec4e400e23e6c21d6172c` |
| `render-inner-eye-long-arrival.py` | `8841148436808ffd9a7c5aba7be37893f1861e5e6741b80e035b7b7cf9838e67` |
| `inner-eye-courses.npz` | `594a19141915ea232bbd34128310c022ce3c23eede3c844eb0b2b307fd2ae23a` |
| `live-spiral-candidate-paths.npz` | `1529a402d520bcfd39aa6d8e3c472182fce9bf7bff67367e23ac233c1fa0eac4` |
| `lateralus-rehearsal-camera-bridge-verified.json` | `c86e9f03cd45265be10009f2d3c61658ff7fa305fec118dd5568ba828a8f8f23` |

To make this editable, extract the shared
trajectory and landmark computation into Rust, retaining the recorded result
until both the unedited replay and transition continuity are verified. No
claim is made that arbitrary changes in c remain trackable or that the
precomputed source is suitable for a new live performance.

## Pinch harmonics and held chords

From about 520.65 seconds through the end, the camera channels agree with the
Rust generator, including the held chords. The outro zoom combines timed
pullback and exit curves with a multiplicative low-band kick-attack pulse.
The generator also applies global transition blending and rotation state
limits, so a single fitted zoom or rotation spline would lose those distinct
inputs. `outro-zoom-components.json` now records the authored pullback,
kick-attack signal, faded kick gain, and multiplicative kick contribution for
the 1,954 frames from 531.7 seconds to the end; reconstructed zoom differs
from the approved score by at most `1.11e-15`. The generating verifier is
`scripts/lateralus/recover_outro_zoom_components.py`. Its low-band attack is
a causal stateful filter initialized at the beginning of the studio feature
stream, so reproducing the excerpt requires the preceding feature history.
The 531–531.7 second transition and the camera center and rotation remain
outside this decomposition; it is read-only and is not an editable lane.
