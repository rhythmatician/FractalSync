# Verse 1 and pre-chorus seed attribution

The two component artifacts cover 98.85–152.667 and 203.55–231.033 seconds, including the original transitions between vocal sections and their instrumental lead-ins. The default studio generator matches the approved `c` throughout these ranges to 1.65e-15.

The original lobe response couples source contributions through its articulation and boundary calculation. The inspection runs remove lobe inputs, then reintroduce cyan, magenta, articulation, the cardioid-release low band, or the audio-shaped rest bend individually. Their differences from the base are counterfactuals, and the separate signed interaction accounts for the effect of enabling them together. In pre-chorus 1 articulation is driven by hi-hat-sensitive input; in pre-chorus 2 it uses low-band input. These are not independent output gains. The baseline can still contain previous-section audio during the Verse 1 entrance; rest bend and the lead-in bass response now have separate inspection terms.

Rebuild with the original local evidence:

```powershell
$root = 'C:/Users/JeffHall/git/FractalSync/tmp/live-setlist'
$exe = 'target/release/examples/rehearse_lateralus_full.exe'
cargo build --release -p runtime_core --example rehearse_lateralus_full
foreach ($mode in @('base','cyan','magenta','articulation','bass','rest')) {
  $env:FRACTALSYNC_VERSE1_TRACE = if ($mode -in @('cyan','magenta','articulation')) { $mode } else { 'base' }
  $env:FRACTALSYNC_DETAIL_TRACE = if ($mode -in @('articulation','bass','rest')) { $mode } else { 'base' }
  & $exe "$root/lateralus-full-bands-guitar.txt" "$root/lateralus-finale-rehearsal.json" docs/research/lateralus/annotations/studio-rehearsal-phrases.json "$root/map-geodesic-screen.json" "$root/verse-detail-recovery-$mode.json"
}
Remove-Item Env:FRACTALSYNC_DETAIL_TRACE
Remove-Item Env:FRACTALSYNC_VERSE1_TRACE
& $exe "$root/lateralus-full-bands-guitar.txt" "$root/lateralus-finale-rehearsal.json" docs/research/lateralus/annotations/studio-rehearsal-phrases.json "$root/map-geodesic-screen.json" "$root/verse-detail-recovery-default.json"
.venv/Scripts/python.exe scripts/lateralus/recover_verse1_prechorus_components.py docs/research/lateralus/choreography-snapshot.json "$root/lateralus-full-bands.txt" "$root/lateralus-full-bands-guitar.txt" $root docs/research/lateralus/choreography-verse1-prechorus-c-components.json docs/research/lateralus/choreography-prechorus2-c-components.json
```

These are historical recorded-studio comparisons. Before editing a source, the real coupled operation and directional bounds must be recomputed; changing a displayed difference alone does not do that.
