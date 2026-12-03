# Recovering the studio score's movement sources

This is an audit of the preserved score, not a claim that every historical
control remains editable. I regenerated the score from
`runtime-core/examples/rehearse_lateralus_full.rs` with the studio band,
phrase and route inputs, then compared every frame with
`choreography-snapshot.json` using `scripts/lateralus/audit_generated_score.py`.
The current scene boundaries are used even where the generator's cue labels
have since changed. Matching output establishes that these generator formulas
reproduce the preserved values for these inputs; it does not prove that every
later edit independently used those formulas. The comparison uses absolute
tolerance `1e-7`, with palette phase compared modulo one.

## Parameter c, scene by scene

The generated and preserved real and imaginary components both match over
each entire scene listed below:

The reusable `lobe_decomposition` in `choreography_verse2.rs` now breaks a
single stable-lobe calculation into its authored center, cyan request,
magenta request, coupled limiter correction, and final seed. The requests
are scaled by the numerical lobe extent in their **combined** direction;
they should not be interpreted as independently measured per-axis limits.
The existing `lobe_position` delegates to that same calculation. Tests check
that the terms reconstruct its result. This is not yet a full frame-by-frame
trace: transfer frames compose two lobe calculations and the authored path,
and every component must be conjugated with the final Verse 2 seed.

| Scene | Recoverable source from generator |
| --- | --- |
| Intro | Timed orbital path with a low-band RMS radial pulse; a timed approach reduces the pulse as it reaches the real-axis landing. |
| Instrumental chorus | Timed shore travel, low-band envelope and local scale response, with a separate cymbal contribution at the entrance. |
| Verse 1, pre-chorus 1 and its connected lead-in | Phrase/lobe navigation and constrained local response. The pre-chorus adds hi-hat attack motion; gains and direction are modified by lobe-boundary limiting. |
| Verse 2 | Phrase/lobe navigation with low-band scale and high-band turn response, constrained to the selected lobe during holds. A historical indexing defect reads the hi-hat attack by lyric-row index; those samples are zero for this studio verse. Transitions are separate path interpolation. |
| Pre-chorus 2 and its connected lead-in | Lobe/path navigation; low-band response drives local motion. In the later connected lead-in, a separate low-band pulse is zero in this studio bake because it reads a lyric-row index instead of the current frame. |
| Chorus 2 | Shore travel plus low-band and cymbal inputs, transitioning to its disconnected trajectory. |
| Guitar solo 1 | Generator trajectory and audio responses match; inspect the named Rust generator before exposing individual editable gains. |
| Bridge hi-hats, bridge guitar, bridge vocals | The generator's c values match. The recovered CycleBank breathing contribution is to camera zoom, not automatically a c driver; see `bridge-cyclebank-recovery.md`. |
| Finale full-band entrance and With my feet upon the ground | The rhythmic scale-direction sawtooth described below. |
| Held chords | Generator c values match. Later palette-phase edits do not affect this conclusion. |

The generator's c does **not** match the whole current scene for Chorus 1,
post-chorus 1, post-chorus 2, the quiet bridge, bridge kick and snare, Swing
on the spiral, either Human scene, guitar solo 2, the finale guitar entrance,
Following our will and wind, Ride the spiral, Spiral out, or pinch harmonics.
This does not mean every frame or every underlying idea differs; it means
the original generator cannot honestly be presented as the complete current
c routing for that scene. Chorus 1 has a separate, numerically checked
recovery in `chorus1-recovered-automation.md`.

## Finale rhythmic scale motion

From 7:23 to 8:03.21, both c components match the generator to within
`2.8e-17`. The motion is not a bass waveform: it is a time-driven, repeating
scale-direction sawtooth synchronized to the studio arrangement. The period
is `1.0588215` seconds, a dotted quarter at the reference tempo. A descending
linear segment occupies 82% of each cycle; a smooth reset occupies 18%.
The generator uses `chart_excursion = 0.025` and `bias = 0.24`, computed by
its finite escape test. It constructs the direction from the conjugate of
`other_fixed_point_inverse_response` at a slowly moving cardioid-shore anchor.
Its 721 samples span three cycles, then `rehearse_lateralus_full.rs`
interpolates those samples and compensates for anchor drift while repeating
them. The score phase is offset by `0.575` cycles relative to the 7:19 cue.
The sawtooth is therefore recoverable from the checked-in Rust generators;
presenting it as a detected bass signal would be misleading.

In this same passage low-band RMS contributes to camera zoom and brightness;
those are separate from the timed sawtooth driving c. The subsequent wind
section diverges from the unmodified generator, so its earlier cyan/magenta
audio routing is historical evidence rather than a verified description of
the complete current result. The earlier finale guitar entrance also diverges
because it includes later pit-stop choreography.

## Reproducing the audit

Use the studio features and analysis assets to run `rehearse_lateralus_full`
with `lateralus-full-bands-guitar.txt`, a regenerated finale report,
`annotations/studio-rehearsal-phrases.json`, and a geodesic routes output.
Then run:

```text
python scripts/lateralus/audit_generated_score.py docs/research/lateralus/choreography-snapshot.json <generated-score.json>
```

The generated report is input-dependent. Hash the inputs before using a
match as an editable layer, and verify default output against the preserved
score. Edited sources and changed cue timings need their own evaluation.
