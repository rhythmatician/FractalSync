# Guitar solo 1 seed contribution recovery

`choreography-solo1-c-components.json` separates the approved studio
Guitar solo 1 seed over 1,427 60 Hz frames, from 247.9333 through 271.7
seconds. Baseline, cyan, magenta and radial terms sum to the approved `c`
within `2.22e-16`. The original generator output remains bit-identical for
all score frames after extracting the shared Rust calculation.

The generator uses a slowly drifting authored anchor and a four-bar orbit.
Low RMS increases the orbit radius by `0.004 * low` **and** contributes a
cyan offset `0.0014 * low`; high RMS contributes a magenta offset
`0.005 * high`. These cyan and magenta directions use the original fixed
reference frame. The radial offset rotates with the orbit and is not cyan.
There is no lobe limiter in this scene.

The artifact's Cartesian contributions include the actual smooth 0.7-second
incoming scene blend. Its baseline includes the outgoing Chorus 2 contribution
at that handoff and is not necessarily audio-free. Raw cyan, magenta and
radial requests are pre-blend amplitudes in complex-c units, and the
`scene_transition_weight` is shown separately. These are historical studio
traces for inspection, not yet individually editable live routes.

Four diagnostic generator modes isolate the baseline and each contribution
while retaining the real scene transition. They are **not** alternative
performance scores: the incoming camera-center calculation depends on `c`,
so diagnostic runs alter that camera output in 105 handoff frames. The
artifact uses only their seed values. All diagnostic runs leave every frame
outside Guitar solo 1 identical to the original generator.

## Rebuild

The studio feature file, earlier finale input and geodesic paths are local
research evidence; the original audio is not distributed. Use the same
inputs and an isolated output directory:

```powershell
$root = 'C:/Users/JeffHall/git/FractalSync/tmp/live-setlist'
$bands = "$root/lateralus-full-bands-guitar.txt"
$finale = "$root/lateralus-finale-rehearsal.json"
$phrases = 'docs/research/lateralus/annotations/studio-rehearsal-phrases.json'
$routes = "$root/map-geodesic-screen.json"
foreach ($mode in @('base','cyan','magenta','radial')) {
  $env:FRACTALSYNC_SOLO1_TRACE = $mode
  cargo run --release -p runtime_core --example rehearse_lateralus_full -- `
    $bands $finale $phrases $routes "$root/solo1-trace-$mode.json"
}
Remove-Item Env:FRACTALSYNC_SOLO1_TRACE
cargo run --release -p runtime_core --example rehearse_lateralus_full -- `
  $bands $finale $phrases $routes "$root/solo1-trace-original.json"
.venv/Scripts/python.exe scripts/lateralus/build_solo1_seed_components.py `
  docs/research/lateralus/choreography-snapshot.json "$root/lateralus-full-bands.txt" $bands `
  "$root/solo1-trace-base.json" "$root/solo1-trace-cyan.json" `
  "$root/solo1-trace-magenta.json" "$root/solo1-trace-radial.json" `
  "$root/solo1-trace-original.json" "$root/solo1-components-rebuilt.json"
cargo test -p runtime_core --test choreography_solo1
```

The builder checks the source clocks and common band columns, verifies that
diagnostic runs do not alter other scenes, and compares the component sum
against the approved seed. It cannot prove arbitrary input files came from
the stated diagnostic modes; use the commands above with the hash-bound
original evidence. The original bands and score hashes are stored with the
artifact.
