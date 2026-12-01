# Bridge six-eighth seed pulse

The original bridge moves `c` along the real axis using a timed six-eighth
pulse, separate from the camera's recorded CycleBank breathing. Its seed
contribution is `0.004 × (0.5 + 0.5 cos(2π phase/6))⁶`, with
`phase = (t − 289)/(0.705881/2)`. It is a nonnegative pulse with a period
of approximately 2.118 seconds, not a sine wave centered at zero.

`verify_bridge_six_seed_portable.py` reconstructs this pulse and the
original 0.7-second section blends from 4:50 to 5:36.65. The previous view
uses its pulse evaluated at the section cue minus 1e-7 seconds, while the
incoming view uses the current time. All 2,799 recorded contribution frames
match within 8.67e-19. Source and historical input identities are carried in
`choreography-bridge-c-components.json`; the approved score hash is checked.

The 0.004 amplitude is a source-backed control candidate in this interval.
The entry before 4:50 contains an earlier held state. From 5:36.65 onward,
the pulse is further weighted by the kick-target alignment and eventually
mixes through the later Swing transition; those operations must also be
recomputed before extending an editable gain across the entire bridge.
The timed studio clock does not establish a live beat detector.
