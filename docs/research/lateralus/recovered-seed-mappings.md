# Recovered studio seed drivers: verified scenes

The current `runtime-core/examples/rehearse_lateralus_full.rs` reproduces the
approved studio score's `c` coordinates in fourteen scenes, including the
intro, verses, pre-choruses, Chorus 2, Guitar solo 1, much of the bridge,
and held chords. This includes
scene transitions and lyric transfers. The largest absolute complex error over
all 19,245 checked frames is `1.65e-15`. This check concerns `c` only; it does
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
  clamp(0.38 * high + 1.12 * hi_hat_attack[lyric_index], 0, 1)`. The historical generator accidentally uses the lyric-row index for that hi-hat sample; all indexed values are zero in this studio verse. Normalize the combined
  direction, find its period-lobe extent, and scale by
  `min(1, 1.28 * combined_length)`. This is a coupled, boundary-clipped
  operation: the coefficients are not independent Cartesian output gains.
- Pre-chorus 2: the first-verse base response is blended toward the
  magenta lobe extent by `0.8 * min(1, 0.90 * low / 1.5 + 0.25 *
  low_band_attack)`, with an end fade. The guitar envelope drives camera
  zoom separately; it is not the seed input in this version.
- Both connected lead-ins: a low-band pulse is intended to act on the cardioid multiplier before it is mapped to `c`. In the second lead-in the generator accidentally indexes the smoothed low band by lyric row rather than audio frame; the indexed value is zero in this studio recording, so that pulse contributes zero. This is not a cyan/magenta route.
- Chorus 2: the entrance blends to an exterior-cardioid path with
  multiplier radius `1.034 + 0.012 * clamp(smoothed_low / 1.5, 0, 1)`.
  The tracked camera and presentation are separate.
- Guitar solo 1: a slowly drifting anchor has a four-bar orbit of radius
  `0.006 + 0.004 * low`, a `0.0014 * low` cyan offset and a
  `0.005 * high` magenta offset. The direction vectors are taken from the
  generator's chosen reference point, not recomputed at every seed.
- Bridge hi-hats through vocals: a moving real-axis anchor adds a timed
  six-eighth-note pulse of amplitude `0.004` and a `0.005 * low` pulse.
  The five-eighth pulse drives camera zoom separately. The first bridge
  entrance and the later kick/swing transition have intervening edits and
  are not included in this full-scene match.
- Held chords: the seed adds slow orbit drift, `cyan * (0.013 * low)` and
  `magenta * (0.008 * (1 - low / 1.5))` before the end-of-song outward
  fade. These are the generator's reference direction vectors.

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

## Later edits and feature lanes

The post-chorus 2 and bridge-entrance seed is a chain of later edits. The
first part uses an RMS-driven instability; from 4:40 the outside-cardioid
run derives its fine wobble from earlier recorded motion through a symmetric
Gaussian filter. That filter uses future values and is an offline effect.
With both saved intermediate scores and the original studio bands, run:

```powershell
.venv/Scripts/python.exe scripts/lateralus/check_postchorus_seed_recovery.py `
  docs/research/lateralus/choreography-snapshot.json `
  "$inputs/lateralus-before-postchorus2-redo.json" `
  "$inputs/lateralus-before-cardioid-run-20261130.json" `
  "$inputs/lateralus-full-bands-guitar.txt"
```

This verifies 4:33–4:50 with maximum `c` error `7.22e-15`. Later swing and
human sections match saved intermediate seed frames, and the solo 2 pitstop
route reproduces exactly from its session script and preserved inputs.
These do not imply all of their inherited audio contributions are separated.

`choreography-historical-signals.json` stores the two extra studio feature
lanes with the reference score and input hashes. Its hi-hat-sensitive lane is
full-mix high-frequency energy, not an isolated instrument. The separated
`other` stem is guitar-dominant and covers only 3:21–3:54; zeros outside
that interval are padding. The arrays are full-song 60 Hz reference traces,
not live inputs. To verify both arrays against the original evidence file:

```powershell
.venv/Scripts/python.exe scripts/lateralus/check_historical_signals.py `
  docs/research/lateralus/choreography-historical-signals.json `
  "$inputs/lateralus-full-bands-guitar.txt"
```
