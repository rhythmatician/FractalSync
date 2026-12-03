# Verse 2 presentation recovery

The original generator and current approved studio score agree exactly in
Verse 2 on the stored zoom, saturation, brightness, palette index, and
camera-rotation channels. Stored hue differs by five whole cycles, carried
forward from the two earlier 2.5-cycle chorus sweeps. There are 1,492 frames
from 178.68 to 203.55 seconds on the 60 Hz clock.

## Brightness and the first 42 frames

The steady verse brightness is

```text
0.55 + 0.09 * smoothed_low + 0.18 * eighth_pulse
```

The low RMS one-pole filter starts at zero at the beginning of the song and
updates each frame by `state += 0.018 * (low - state)`. The eighth pulse is
`(0.5 + 0.5 * cos(2Ï€ * (t - 178.68) / 0.328))^5`.

The first 0.7 seconds of Verse 2 blend into that value from the outgoing
post-chorus brightness `0.65 + 0.20 * low`, using
`smooth((t - 178.68) / 0.7)` where `smooth(u) = uÂ³(10âˆ’15u+6uÂ²)` after
clamping `u` to `[0,1]`. The outgoing view is evaluated at its endpoint,
but it receives the current frame's raw low RMS. This accounts for all 42
frames that differ from the steady-verse formula. The reconstructed result
matches all 1,492 stored brightness values within `1.11e-16`.

## Stored hue and actual on-screen colors

The steady stored hue is `0.58 + 0.15 * smoothed_mid + 5`, where the mid
RMS uses the same 0.018 smoothing. Its entrance also uses the 0.7-second
scene blend: the previous post-chorus hue is evaluated at its endpoint,
using the smoothed mid value at that fixed endpoint, then blended to the
current verse hue before the five carried cycles are added. The formula
matches every stored verse hue within `8.88e-16`.

The stored palette index switches at 178.6833, 179.85 and 185.1333 seconds,
but this index does **not** tell the whole visible color story. During a
verse, `scripts/lateralus/rehearsal.html` applies its `verse-palette` SVG
color filter after the renderer, replacing the regular palette filter. Its
nested, smooth cubic mixes are:

- black to white: 179.22â€“180.37 seconds;
- white to red: 184.08â€“184.84 seconds;
- red to yellow: 184.84â€“185.95 seconds.

The table values for black, white, red, and yellow are the RGB transfer
curves in that file. This browser filter is not encoded in the score's
palette index or hue. It needs its own explicit presentation automation
before an editor can honestly expose the whole effect as editable.

## Verification

With the original local studio feature file:

```powershell
.venv/Scripts/python.exe scripts/lateralus/check_verse2_presentation_recovery.py `
  docs/research/lateralus/choreography-snapshot.json `
  C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt `
  docs/research/lateralus/choreography-verse2-brightness-components.json
```

The check uses numeric score channels. The on-screen palette description is
source-verified against the rehearsal page and has not been independently
pixel-regressed. Its source SHA-256 at this audit was
`f350255f128345b98557ccfd08fe177f7ba8b53a2bb33ffc7c24ff50eaf6125d`.

The optional contribution artifact contains four signed lanes: baseline,
smoothed low, eighth-note pulse and the scene-transition correction. Their
sum matches every stored Verse 2 brightness sample to `1.11e-16`; the
artifact is bound to the approved score and original three-band file hashes.
