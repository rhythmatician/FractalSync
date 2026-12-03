# Guitar Solo 1 source gains

The original Solo 1 route uses low-band cyan gain 0.0014, high-band magenta
gain 0.005, and low-band orbit-radius gain 0.004. These are separate source
terms. Replays at zero and twice each gain verify their seed contributions
are affine; changing all three together agrees within 1.78e-15. The default
matches the approved seed over frames 14876–16344 within 2e-12.

The 42-frame outgoing transition evaluates the Solo 1 view at frozen source
time `271.71 − 1e-7` seconds while using each output frame's recorded RMS.
The keyed runtime samples gain at that frozen time for those frames. A
sinusoidally varying source-gain probe matches the original generator within
3.33e-16; frozen-clock probes match within 2.22e-16.

The camera center tracks the minus fixed point across the incoming handoff.
The existing recorded tracker must run after the final edited seed: its
predicted center correction matches the independently changed generator
within 2.29e-16. The source controls are bounded to 0–2× their original
gains. `solo1-gains-inputs.json` SHA-256:
`e4bccefd6d090c377bccfab8530886d82df811299739a8471202c73f6087fc03`.
Caller must authenticate the score, source and tracking bytes and guard
unverified overlapping seed edits. Source bands are recorded studio data,
not live detection; this does not promise how edited framing will look.
