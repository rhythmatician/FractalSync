# Recovered Chorus 1 mini-Julia automation

The session history preserved the commands that created the first moving-mini pass and the 40× and 80× increases. The formula below has been checked against the current rehearsal at every 60 Hz sample from 2:36.00 to 2:46.20: maximum complex error was less than `5e-15` with the original low/high band data. Run `python scripts/lateralus/check_chorus1_recovery.py <score.json> <bands.txt>` to repeat that check. This verifies the seed only; it does not prove the animation reads the same on screen.

The center is `-0.6942364732799464 + 0.3690863564258329i`. Before the final 80× increase, the script constructed a seed displacement with base gain `2e-6`; the approved pass multiplied that by 80. Each RMS stream was smoothed with `state += 0.1 * (sample - state)` on the 60 Hz clock, starting from zero. During the checked interval the seed is:

```text
age = t - 155.84 seconds
window = smootherstep(age / 0.8)
delta_c = 0.00016 * window * (
    0.44 * exp(i * 0.58 * age)
  + 0.42 * (smoothed_low - 0.48)
  + i * 0.32 * (smoothed_high - 0.34)
)
c = center + delta_c
```

So the effective coefficients inside the window are `0.0000672` for the centered low band along the real axis, `0.0000512` for the centered high band along the imaginary axis, and `0.0000704` for the slow orbit. These are Cartesian contributions in this experiment; do not label them cyan and magenta without a separate direction check.

The original script also compensated zoom and camera rotation using the complex derivative product along ten forward iterations, limited its scale ratio to 0.9–1.1 and its angle to ±0.12 radians, and added a 0.045 low-band attack zoom pulse. It ramped the treatment down at 166.2–167 seconds. A later edit retimed the end of the passage, and a still later estimated RMS correction was added around the entrance. Those revisions mean this simple formula should not be assumed to describe the entire section. Recover and verify the retiming and compensation as separate steps before replacing recorded frames.

A separate history command phased each chorus by 2.5 palette cycles with a seventh-degree ease across that chorus, carrying the accumulated phase forward. The bridge breathing command selected CycleBank modes with periods between five and twelve eighth notes; it used a 0.1 zoom adjustment and stored the selected phase trace. These facts are provenance, not proof that all later edits preserved the same settings.

## Entrance continuity finding

The saved approach added the same orbit/low/high expression at amplitude
`0.00008`, with a seventh-degree fade beginning at 153.35 s, only while
`t < 155.84`. At 155.84 s the separately authored mini motion starts at
amplitude `0.00016`, but it fades in from zero over 0.8 s. The later empirical
low/high continuity correction also fades away by 155.85 s. These were distinct
edits to recorded frames, not a single gain held constant across the passage.

At the 60 Hz sample at **155.85 s**, the mini envelope is approximately
`8.29e-7`; its effective coefficients are therefore about `5.57e-11` for
centered smoothed low RMS on Re(c), and `4.25e-11` for centered smoothed high
RMS on Im(c). The prior approach contribution has already stopped. The saved
seed changes by about `3.59e-5` at this frame and by about `4.9e-8` at 155.90 s.
Those are parameter-space displacements per sample, not perceptual scores.
The user's observation that the music-driven c motion drops during the zoom
is consistent with the reconstructed operations. This finding does not change
the approved score; a continuous mapping would require a separately reviewed
change and corresponding tracking compensation.
