# Editable brightness base: fitted nodes

`choreography-brightness-base-fits.json` contains one fitted brightness
base curve for each of the 30 studio scenes. A fit selects the recorded
`baseline`, `opening_lift`, `entry`, `exit`, `bridge_build`, `pre_human`,
and `human_peak` components when they exist. In Held chords, the
`baseline` already includes the timed outro fade; the low-band contribution
includes that same fade separately. These are the fixed or timed
parts of the verified brightness accounting. Other components, including
RMS, beat pulses, audio-dependent transitions and remaps, remain recorded
residuals; the fit does not claim to expose them as editable routes.

The 30 fits contain 248 keys. Their maximum error against the selected
recorded base samples is `0.000961278` brightness units, below the `0.001`
limit at every 60 Hz sample. This is a sampled error guarantee, not a claim
about the unknown original curve between frames. Most fits use seventh-degree
smooth interpolation with zero first through third derivatives at each key.
The intro and Held-chords fades use the original quintic smoothstep rule,
which has zero first and second derivatives at its endpoints. Three keys
reproduce the intro base within `3.34e-16`, and four keys reproduce the
Held-chords base within `9.44e-16`. These are editable fitted curves, not
recovered tangent handles.

Every cue boundary is represented by a key, and no segment is fitted across
scenes. An exact flat run of at least seven frames has its first and last
samples protected as hold endpoints. A jump greater than 0.04 brightness
units in one frame is protected on both sides; none was detected in these
base curves. Such a pair preserves the two sampled values but still
interpolates between them over one frame; it does not represent an
instantaneous mathematical cut. The lower-level fitter also accepts explicit
sample anchors so an authoring workflow can protect other known holds or
cuts. Independent neighboring scenes can have different endpoint values;
the fitter does not silently smooth across a cue.

Each scene stores identical `keyframes` and `reference_keyframes`. The Rust
preview applies only their difference to the saved score, preserving the
approved playback **bit-for-bit** when untouched. Editing a base node changes
that authored base while the existing recorded residual stays underneath.
Thus changing the fit does not yet independently reroute or retune audio,
and the displayed fitted base can differ from its recorded base by up to the
reported error even though the unchanged composite output is exact.

## Regenerate and verify

With the original local three-band feature file available:

```powershell
$score = 'docs/research/lateralus/choreography-snapshot.json'
$bands = 'C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt'
$scoreHash = (Get-FileHash -Algorithm SHA256 $score).Hash.ToLowerInvariant()
$bandsHash = (Get-FileHash -Algorithm SHA256 $bands).Hash.ToLowerInvariant()
cargo run --release -p runtime_core --example fit_brightness_bases -- `
  $score docs/research/lateralus $scoreHash $bandsHash `
  docs/research/lateralus/choreography-brightness-base-fits.json
.venv/Scripts/python.exe scripts/lateralus/check_brightness_base_fits.py `
  $score $bands docs/research/lateralus `
  docs/research/lateralus/choreography-brightness-base-fits.json
cargo test -p runtime_core --test choreography_fit --test choreography_fit_reference --test choreography_quintic
```

The builder checks each component artifact against the caller-supplied
hashes and verifies its components against the stored brightness. The caller
must compute those hashes from the actual inputs, as shown. The independent
checker validates hashes, all 33,856 fitted samples, cue endpoints, reference
node equality and detected hold endpoints. The reference test exercises the
actual Rust preview with every fitted scene and checks unchanged playback
and scene-scoped edits.

In the Held chords, changing a fitted blue base node currently changes only
the base. The low-band contribution retains the original fade; making a
single edited fade affect both requires a shared editable gain route.
