# Verse 2 seed contribution recovery

`choreography-verse2-c-components.json` describes the approved studio
Verse 2 seed at 60 Hz. Its 1,492 samples cover 178.6833–203.5333 seconds.
For each Cartesian coordinate, the baseline, cyan, magenta and limiter
correction add to the approved `c` within `1.11e-15`. It also includes the
scalar cyan and magenta requests and the 0.7-second incoming scene weight.
The score and both historical band inputs are bound by SHA-256.

The two scalar requests are the actual generator inputs:

```text
cyan = clamp(low / 0.92, 0, 1)
magenta = clamp(0.38 * high + 1.12 * hi_hat_attack[lyric_index], 0, 1)
```

The historical generator shadows its frame index with the current lyric-row
index before reading `hi_hat_attack`. Thus this is an early-song sample, not
the current hi-hat attack. All addressed values are zero for this studio
performance, so its recorded request is exactly `0.38 * high`. The hi-hat-
sensitive band itself is from the original studio mix, not an isolated
instrument. This is a historical indexing defect; correcting playback requires
a separate intentional change. These scalars are before the lobe constraint and before scene,
rest or geodesic transfer weights. The complex direction vectors change with
the active lobe. During a transfer, there may be two active lobe frames, so
one scalar cannot by itself describe the resulting screen-space motion.

For each active lobe, form the combined requested direction `r` from both
sources and find its historical attracting-cycle extent `R`. The unlimited
cyan and magenta offsets use the **same combined `r` and `R`**. Their sum is
`R * 1.28 * r`; the actual offset replaces its magnitude with
`R * min(1, 1.28 * |r|)`. The limiter correction is the actual offset minus
the two unlimited offsets. This is an accounting decomposition of the
coupled operation, not the result of independently rerunning one source while
the other is absent.

Four generator runs carry the target-only base, the base plus cyan request,
the base plus magenta request, and the actual bounded result through the
same cue, rest, geodesic and conjugation operations. The resulting Cartesian
lanes therefore include their real spatial weights. The baseline also
includes the outgoing scene's contribution during the entrance, so it is
not necessarily audio-free. The separate `scene_transition_weight` is the
incoming 0.7-second scene blend; per-lobe geodesic weights are embodied in
the Cartesian lanes and are not exported individually. Unlimited runs are
inspection intermediates, not paths to play or render.

## Rebuild

The original studio feature file, geodesic paths and earlier finale input are
local evidence, not distributed audio. The generator accepts
`FRACTALSYNC_VERSE2_TRACE=base`, `cyan`, or `magenta` for offline inspection;
unsetting it selects the original bounded behavior. Use an isolated output
folder and do not use the unlimited intermediate runs as a rehearsal score.

```powershell
$traceRoot = 'C:/Users/JeffHall/git/FractalSync/tmp/live-setlist'
$bands = "$traceRoot/lateralus-full-bands-guitar.txt"
$finale = "$traceRoot/lateralus-finale-rehearsal.json"
$phrases = 'docs/research/lateralus/annotations/studio-rehearsal-phrases.json'
$routes = "$traceRoot/map-geodesic-screen.json"
foreach ($mode in @('base','cyan','magenta')) {
  $env:FRACTALSYNC_VERSE2_TRACE = $mode
  cargo run --release -p runtime_core --example rehearse_lateralus_full -- `
    $bands $finale $phrases $routes "$traceRoot/verse2-trace-$mode.json"
}
Remove-Item Env:FRACTALSYNC_VERSE2_TRACE
cargo run --release -p runtime_core --example rehearse_lateralus_full -- `
  $bands $finale $phrases $routes "$traceRoot/verse2-trace-limited.json"
.venv/Scripts/python.exe scripts/lateralus/build_verse2_seed_components.py `
  docs/research/lateralus/choreography-snapshot.json `
  "$traceRoot/lateralus-full-bands.txt" $bands `
  "$traceRoot/verse2-trace-base.json" "$traceRoot/verse2-trace-cyan.json" `
  "$traceRoot/verse2-trace-magenta.json" "$traceRoot/verse2-trace-limited.json" `
  "$traceRoot/verse2-components-rebuilt.json"
```

The builder validates the clock, checks the common three feature columns and
finite values, and refuses a reconstruction that differs from the approved
seed by more than `2e-12`. It cannot prove that arbitrary supplied replay
files are the stated generator modes; use the commands above and hash-bound
historical inputs. The resulting studio trace is for inspection. It is not a
runtime signal, a live audio model, or an independently editable route.
