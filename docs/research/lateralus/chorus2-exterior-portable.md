# Stable Chorus 2 exterior seed

After the entrance cymbal contribution has faded, the original Chorus 2
seed uses `c = m/2 − m²/4`, with `m = r exp(iθ)`,
`r = 1.034 + 0.012 × clamp(smoothed_low/1.5, 0, 1)`, and
`θ = 2.82 + 0.105 sin(0.22 age) + 0.012 sin(1.55 age)`, where age is
measured from 231.02 seconds. The low-band one-pole smoothing coefficient
is 0.09 and its state starts at the beginning of the song. The original
generator is `runtime-core/examples/rehearse_lateralus_full.rs`.

`verify_chorus2_exterior_portable.py` checks the direct formula against the
SHA-bound approved score. The 823 frames from 3:54.2167 through 4:07.9167
match exactly in Python; setting the low-radius gain to zero changes the
result. The compact input in `chorus2-exterior-input.json` preserves the
studio smoothed-low values and source feature hash. It is not a live
detector or an independently recreated filter state for another song.

Radius gain and the angular motion are source-backed control candidates.
The earlier entrance contains distinct coupled cyan, shore, and cymbal
operations and is deliberately outside this proof. The camera tracks a
moving Julia landmark in this chorus, so edited seed motion must also update
that tracking. Recheck the desired disconnected-geometry constraint and
handoffs for changed parameter values; the original take alone does not
certify arbitrary edits.
