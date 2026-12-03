# Bridge six-eighth seed pulse

The original bridge moves `c` along the real axis using a timed six-eighth
pulse, separate from the camera's recorded CycleBank breathing. Its seed
contribution is `0.004 × (0.5 + 0.5 cos(2π phase/6))⁶`, with
`phase = (t − 289)/(0.705881/2)`. It is a nonnegative pulse with a period
of approximately 2.118 seconds, not a sine wave centered at zero.

`verify_bridge_six_seed_portable.py` reconstructs all 5,280 pulse
contribution frames from 4:49 through 6:17, including the original
0.7-second section blends. The previous view uses its pulse evaluated at
the section cue minus 1e-7 seconds, while the incoming view uses current
time; the kick section is an intentional no-blend exception. All frames
match within 1.3e-18. Source and historical input identities are carried in
`choreography-bridge-c-components.json`; the approved score hash is checked.

Before 4:50 the result holds the original pulse sampled at 4:50. Around the
kick, the pulse is multiplied by one minus the original seventh-degree
kick-target alignment, which starts at 5:36.65 and later releases. From
6:10.5 to 6:11 it fades toward the pulse sampled at 6:11; that held endpoint
then fades out during the six-second Swing journey. These are recomputed
source weights, not scene-tag approximations.

The 0.004 amplitude is a source-backed control candidate across this
interval if all these weights and held endpoints are reevaluated. Other
bridge and Swing components remain separate, and the final endpoint can
affect adjacent route continuity. The timed studio clock does not establish
a live beat detector.

`runtime-core/src/choreography_bridge_six.rs` implements this source as an
optional keyed amplitude. It samples each gain at its original source time,
including frozen cue views and the held 290/371-second endpoints, and adds
the edited-minus-reference contribution to real `c`. Its test checks all
5,280 recorded pulse contributions and neutral/invalid edit behavior. The
caller must bind the score identity and prevent conflicting operations that
replace the same seed; this module alone is not a complete preview or live
performance integration.
