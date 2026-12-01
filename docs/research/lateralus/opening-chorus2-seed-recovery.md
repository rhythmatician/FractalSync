# Intro and chorus 2 seed attribution

The intro and instrumental chorus (0–98.85 s) and Chorus 2 (231.033–247.933 s) artifacts reproduce the approved `c` exactly. The original generator's default output is unchanged.

The radial inspection adds back the intro radius pulse, the instrumental-chorus shore response and Chorus 2's nonlinear radius input. The cyan inspection adds back the seed-dependent fixed-point heading response. The cymbal inspection adds back the chorus entrance displacement from the hi-hat/high-band signal. These are counterfactual changes relative to a timed orbit/shore baseline. Its entrance timing uses the audio-detected crash, and Chorus 2 retains audio-dependent outgoing-scene motion during its first 0.7 seconds. A separate interaction residual preserves the fact that changing the radial input can also change the cyan heading. The three counterfactuals should not be interpreted as independent gains.

Rebuild with original local studio evidence:

```powershell
$root = 'C:/Users/JeffHall/git/FractalSync/tmp/live-setlist'
$exe = 'target/release/examples/rehearse_lateralus_full.exe'
cargo build --release -p runtime_core --example rehearse_lateralus_full
foreach ($mode in @('base','radial','cyan','cymbal')) {
  $env:FRACTALSYNC_OPENING_TRACE = $mode
  & $exe "$root/lateralus-full-bands-guitar.txt" "$root/lateralus-finale-rehearsal.json" docs/research/lateralus/annotations/studio-rehearsal-phrases.json "$root/map-geodesic-screen.json" "$root/opening-recovery-$mode.json"
}
Remove-Item Env:FRACTALSYNC_OPENING_TRACE
& $exe "$root/lateralus-full-bands-guitar.txt" "$root/lateralus-finale-rehearsal.json" docs/research/lateralus/annotations/studio-rehearsal-phrases.json "$root/map-geodesic-screen.json" "$root/opening-recovery-default.json"
.venv/Scripts/python.exe scripts/lateralus/recover_opening_components.py docs/research/lateralus/choreography-snapshot.json "$root/lateralus-full-bands.txt" "$root/lateralus-full-bands-guitar.txt" $root docs/research/lateralus/choreography-opening-c-components.json docs/research/lateralus/choreography-chorus2-c-components.json
```
