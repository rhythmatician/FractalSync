# Bridge real-axis seed anchor

The original bridge anchor follows `−1.95 + 1.07 smooth(route_age/83)` on
the real axis. Its route clock is `age × 41/50` for the first 50 seconds,
then `41 + (age−50) × 42/33`, with age measured from 4:49. A separate
seventh-degree kick-target alignment blends the anchor toward
`−1.425922026` around the detected kick cue, then releases it.

`verify_bridge_anchor_portable.py` reconstructs the original route, kick
alignment, cue blends, initial held 4:50 source, and held 6:11 endpoint
fading through the Swing journey. All 5,280 captured anchor contribution
frames agree within 2.45e-15. The approved score identity is checked;
historical replay and input identities are preserved in
`choreography-bridge-c-components.json`.

The route endpoints, piecewise clock, and kick target are authored source
parameters. For editing, reevaluate the cue-time and held 4:50/6:11 source
samples along with the alignment; keep timed pulse, low, kick thump, and the
Swing endpoint as separate contributions. A changed seed may affect other
dependent controls and perceptual framing. This studio clock and score do
not themselves establish a live performance tracker.
