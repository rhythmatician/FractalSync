# Recovered studio seed drivers: intro through Chorus 2

The current `runtime-core/examples/rehearse_lateralus_full.rs` reproduces the
approved studio score's `c` coordinates in nine scenes, from the intro through
the first connected lead-in and from Verse 2 through Chorus 2. This includes
scene transitions and lyric transfers. The largest absolute complex error over
all 13,315 checked frames is `1.65e-15`. This check concerns `c` only; it does
not establish parity for zoom, camera, color, or later edited scenes.

The detailed scene labels and per-scene errors are in
`recovered-seed-mappings.json`. Its score SHA-256 binds these observations to
`choreography-snapshot.json`; its band SHA-256 identifies the five-column
studio input used to generate the evidence. That input includes separate
hi-hat and guitar signals. The editor's current three-column RMS file does
not contain them, so the descriptions do not imply those sources can already
be retuned or replayed from the editor.

## Driver definitions

These are the generator formulas, before the surrounding scene transition,
lyric rest, and geodesic-transfer blends. Low, mid and high denote the raw
normalized RMS samples. Their controls are not always independent gains:

- Intro: the orbit radius is `1.88 + 0.19 * low / 1.5`, followed by a
  smooth approach to the swell landing. This is an orbit-radius input, not
  a cyan or magenta direction.
- Instrumental chorus: the moving main-cardioid boundary point has an
  outward normal offset `0.105 * (smoothed_low - 0.60) + 0.012 *
  sin(1.55 * age)` and a cyan offset `0.034 * (low - 0.55)`.
  `smoothed_low` has a per-frame one-pole coefficient of `0.09`. The home
  boundary point also moves slowly. High RMS drives brightness here, not `c`.
- Verse 1: the lobe-relative response combines a slow wander with
  `cyan * (0.48 * low / 1.5)` and `magenta * (0.14 * high / 1.5)`.
  The response is multiplied by the lobe radius. Rest travel and geodesic
  transfers crossfade the old and new lobe motions.
- Pre-chorus 1: the same underlying lobe response is blended toward the
  magenta lobe extent by `0.8 * min(1, 1.75 * hi_hat_attack)`, further
  faded near the next scene. The attack uses the dedicated historical
  hi-hat input, not necessarily the full-mix high band.
- Verse 2: combine `cyan * clamp(low / 0.92, 0, 1)` with `magenta *
  clamp(0.38 * high + 1.12 * hi_hat_attack, 0, 1)`. Normalize the combined
  direction, find its period-lobe extent, and scale by
  `min(1, 1.28 * combined_length)`. This is a coupled, boundary-clipped
  operation: the coefficients are not independent Cartesian output gains.
- Pre-chorus 2: the first-verse base response is blended toward the
  magenta lobe extent by `0.8 * min(1, 0.90 * low / 1.5 + 0.25 *
  low_band_attack)`, with an end fade. The guitar envelope drives camera
  zoom separately; it is not the seed input in this version.
- Both connected lead-ins: a low-band pulse acts on the cardioid multiplier
  before that multiplier is mapped to `c`. The second uses the smoothed
  low band. It is not established as a cyan/magenta route.
- Chorus 2: the entrance blends to an exterior-cardioid path with
  multiplier radius `1.034 + 0.012 * clamp(smoothed_low / 1.5, 0, 1)`.
  The tracked camera and presentation are separate.

At 60 Hz, the high-hat attack follows a one-pole baseline with coefficient
`0.09`, evaluates `clamp((hat - baseline - 0.035) / 0.24, 0, 1)`, and
holds the maximum of that attack and `0.77` times the previous output. The
low-band attack uses baseline coefficient `0.09`,
`clamp((low - baseline - 0.09) / 0.62, 0, 1)`, and decay `0.84`.

## Reproduce the comparison

The local studio audio-derived feature files and generated routes are not
committed. With the same local evidence available:

```powershell
$inputs = 'C:/Users/JeffHall/git/FractalSync/tmp/live-setlist'
cargo run --release -p runtime_core --example rehearse_lateralus_full -- `
  "$inputs/lateralus-full-bands-guitar.txt" `
  "$inputs/lateralus-finale-rehearsal.json" `
  docs/research/lateralus/annotations/studio-rehearsal-phrases.json `
  "$inputs/map-geodesic-screen.json" "$inputs/audit-mapping-generator.json"
.venv/Scripts/python.exe scripts/lateralus/check_seed_mapping_recovery.py `
  docs/research/lateralus/choreography-snapshot.json "$inputs/audit-mapping-generator.json"
```

For editable recovered parameters, the existing functions must be evaluated
with both the original and edited settings and their difference applied to
the approved recording. In particular, adding a raw `low * gain` vector
cannot reproduce edits to Verse 2's clipping and direction normalization.
The editor needs the verified hi-hat signal and consistent source identity
before offering that historical route as an editable live input. An unchanged
set of parameters must continue to produce the recorded score exactly.
