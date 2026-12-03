# Wind-to-spiral seed settle

The original `rehearse_lateralus_full.rs` generator's Following our will and
wind route combines a fading sawtooth, audio-dependent cardioid shore,
low/cyan and high/magenta contributions, and a timed spiral settle. The
settle starts at 8:03.55 and uses a 5.35-second quintic smoothstep `s`:
`(-0.745 + 0.113i) s + 0.42i × 4s(1−s)`. The imaginary detour is part of
the authored route. A later live-spiral operation blends a separate recorded
spiral trajectory over the generator result.

`verify_wind_settle_portable.py` reconstructs that original settle formula,
applies its captured live-spiral blend weight, and verifies the resulting
term and complete component sum against the SHA-bound approved studio score.
All 988 frames match within 1.11e-16 for the settle and 2.29e-16 for the
complete seed. It also verifies the identity of the captured spiral evidence.

Settle start, duration, destination, and detour amplitude are source-backed
parameters. An edit must pass through the ordered spiral blend and update the
camera tracking where applicable. The shore point and heading vectors depend
on audio and seed geometry; the captured studio spiral trajectory is not a
safe causal landmark tracker for arbitrary changed seeds.
