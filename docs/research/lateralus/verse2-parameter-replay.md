# Verse 2 parameter replay

`runtime-core/src/choreography_verse2.rs` extracts the original coupled,
attracting-lobe-constrained response from the Rust rehearsal generator. Its
`Verse2Routing` settings default to the historic coefficients:

```json
{"low_full_scale":0.92,"high_gain":0.38,"hihat_gain":1.12,"excursion_gain":1.28}
```

`low_full_scale` is the low-band RMS level that reaches one before the lobe
constraint; high and hi-hat are gains applied to high RMS and the precomputed
hi-hat attack. The generator still applies the original target selection,
normalization, lobe extent, lyric handoffs, and scene blends. Each setting may also be a song-clock keyframe lane with linear or smooth
interpolation; empty lanes retain the recovered default. The original
five-column studio features include the full-mix hi-hat-sensitive fourth
column. They are recorded rehearsal features rather than live CycleBank or
isolated hi-hat input.

The replay compiler adds the difference between an edited and original
replay to the approved recording. It checks that the original replay matches
approved `c` throughout Verse 2 within `2e-12`; validates frame clocks and
finite values; rejects changes outside Verse 2 or to other channels; and
preserves the approved `c` bit-for-bit when the replays are equal. This must
be applied to the approved reference before separately composing additional
editor routes. Source file identity must be verified by the caller.

The refactored generator produced all frame values bit-identically to the
pre-refactor generator on the original five-column input. In a trial with
`low_full_scale=1.5`, `high_gain=0.6`, `hihat_gain=0.4` and unchanged
`excursion_gain`, the compiled score changed `c` in 1,328 frames between
178.6833 and 203.5333 seconds; every other channel remained identical.
Four Rust tests exercise the lobe response, settings validation, reference
preservation, and rejection of unrelated changes.

This is the shared mathematical and replay seam. The current GUI/server has
not yet connected it to editable lanes, dynamic crossover reanalysis, or a
saveable GUI automation curve.

## Local verification

Input files below are locally generated study evidence and are not bundled:

```powershell
$root = 'C:/Users/JeffHall/git/FractalSync/tmp/live-setlist'
$bands = "$root/lateralus-full-bands-guitar.txt"
$finale = "$root/lateralus-finale-rehearsal.json"
$phrases = 'docs/research/lateralus/annotations/studio-rehearsal-phrases.json'
$routes = "$root/map-geodesic-screen.json"
# Create a settings file as JSON before running the second command.
cargo run --release -p runtime_core --example rehearse_lateralus_full -- $bands $finale $phrases $routes "$root/verse2-baseline.json"
cargo run --release -p runtime_core --example rehearse_lateralus_full -- $bands $finale $phrases $routes "$root/verse2-edited.json" "$root/verse2-settings.json"
cargo run --release -p runtime_core --example choreography_verse2_replay -- docs/research/lateralus/choreography-snapshot.json "$root/verse2-baseline.json" "$root/verse2-edited.json" "$root/verse2-comparison.json"
cargo test -p runtime_core --test choreography_verse2
```

The original five-column band file's SHA-256 is
`7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884`.
The approved recording and associated evidence are described in
`recovered-seed-mappings.md`.

An automated settings file can instead contain independent lanes:

```json
{"timeline":{"interpolation":"smooth","high_gain":[{"time":180,"value":0.38},{"time":190,"value":0.6}],"hihat_gain":[{"time":181,"value":1.12},{"time":192,"value":0.4}]}}
```

A studio replay using those lanes changed `c` on 1,258 frames from
180.0167–203.5333 seconds and preserved the other channels.
