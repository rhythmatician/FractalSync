# Lateralus palette and presentation: recovered history

This records the approved studio rehearsal's palette behavior, with its provenance and limits. It describes the existing implementation; it is not a proposed editable gradient format.

The reference is `choreography-snapshot.json`, SHA-256 `adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565` (33,856 frames at 60 Hz). Each frame contains a phase, saturation, brightness and preset. The rehearsal page subsequently applies additional time-dependent presentation effects. Consequently the saved phase or preset alone does not fully describe the displayed color.

History references below are event ordinals in session `01a21c0a-04da-7340-af8b-9a7740d4292a`. They identify the original edits, not inferred parameter values.

## Verse color painting

The user asked for white to enter gradually across “then, white are” and red and yellow to enter gradually, beginning with red. Event 36967 implements both verses through a grayscale SVG component-transfer filter in `scripts/lateralus/rehearsal.html`. The active cue label must be `Verse 1` or `Verse 2`; outside those cues the normal preset filter is used.

Let `S3(x) = u²(3−2u)` with `u = clamp(x,0,1)`. The five times are white start, white end, red start, yellow start, yellow end:

| Verse | White | Red | Yellow |
| --- | --- | --- | --- |
| 1 | 99.40–100.75 | 104.49–105.25 | 105.25–106.36 |
| 2 | 179.22–180.37 | 184.08–184.84 | 184.84–185.95 |

For each channel and table entry, the page computes `mix(mix(mix(black, white, S3(white time)), red, S3(red time)), yellow, S3(yellow time))` and writes four-decimal table values. It first desaturates the image, so these are transfer tables over grayscale luminance, not color-gradient stops or a simple blend of whole RGB images. The four-entry tables are:

| Target | R | G | B |
| --- | --- | --- | --- |
| Black | 0, .215, .43, .65 | 0, .215, .43, .65 | 0, .215, .43, .65 |
| White | 0, .60, 1, 1 | 0, .60, 1, 1 | 0, .60, 1, 1 |
| Red | 0, .64, 1, 1 | 0, .035, .18, .90 | 0, .025, .15, .89 |
| Yellow | 0, .82, 1, 1 | 0, .09, .90, 1 | 0, .09, .14, 1 |

Browser seeks at both sets of five boundaries produced the expected black, white, red, and yellow table endpoints. Run `node scripts/lateralus/check_palette_rehearsal.mjs` against the local rehearsal server to repeat this check. These measurements verify the current page's filter state, not the viewer's perception or the independently rendered deep-zoom insert.

## Swing and Human: phase, stretch and saturation

Event 39693 changed the Swing passage toward a five-second phase cycle, with a smooth entrance. At 60 Hz, the final score from 372 to 396 seconds matches that event's formula against the saved pre-edit checkpoint `lateralus-before-spiral-tame.json` (SHA-256 `6c594abed07310e734e562bcb58c0e99aa9e4c942fed092d4910314d2aba7874`) with maximum absolute phase residual `1.78e-15`. This formula modifies an existing phase; it is not an independently recovered absolute phase curve.

Event 39752 then writes the held-vocal phase slowdown directly into frames. For `396 ≤ t < 400.95`, with `u = clamp((t−396)/3,0,1)`:

```text
frame_phase(t) = frame_phase(396) + 0.6 (u − 7u⁵ + 14u⁶ − 10u⁷ + 2.5u⁸)
frame_phase(396) = 12.394799727691964
```

This reproduces every approved frame in that interval exactly in a double-precision check. The numeric frame phase jumps by an integer at the fill: phase is wrapped by the renderer, so an integer difference does not by itself imply a color discontinuity. The recorded saturation and brightness were also changed in that event; their final values remain separate from the later page overlay.

The earlier unknown phase baseline has since been recovered. The bridge
phase at 289–372 seconds is reconstructed from the original smoothed studio
mid band, cue joins, and 7.5 carried chorus cycles, then frozen toward its
300-second anchor with a late ramp. `recover_bridge_phase.py` verifies all
4,980 frames within `8.89e-16`. This freeze uses the 300-second value before
it has occurred and is therefore noncausal until that time. At 372–396
seconds the later edit cancels the old ramp and adds a five-second timed
phase cycle to that anchor. `recover_swing_phase.py` verifies all 1,440
absolute phase frames within `1.78e-15`. These formulas explain stored score
phase; the page's saturation and wavelength overlays remain separate.

The user then tried silver and gold, rejected a complete gold takeover, and asked instead for the existing gradient to widen and “come into alignment,” first blue and then orange. Events 40270, 40309, 40366 and 40387 show successive implementations; event 40424 moves the alignment approximately 0.3 seconds earlier and the orange phase approximately 0.4 seconds earlier. The final page computes, in continuous audio time, `S7(x)=u⁴(35−84u+70u²−20u³)` for `u=clamp(x,0,1)`:

```text
w(t) = S7((t−395.5)/3.5) × [1−S7((t−400.95)/1.05)]
ncycle(t) = 32 × (1 + 8w(t))
effective saturation = recorded saturation + (0.78 − recorded saturation) w(t)
hue addition = [0.50 S7((t−397.5)/1.5) − 0.40 S7((t−398.9)/1.65)]
               × [1−S7((t−400.95)/1.05)]
effective hue = recorded frame phase + hue addition, wrapped by the renderer
```

The shader samples the palette using `sqrt(niter)/sqrt(ncycle)`. The wavelength in that coordinate relative to the default 32 is therefore `sqrt(1+8w)`: it is 1× before the effect, reaches 3×, and returns to 1×. It is not a claim that the rendered image itself scales by that factor. The page calls `renderFrozen`, which supplies shader time zero; phase still depends on the frame and the explicit hue addition. Blue or orange dominance also depends on the distribution of visible escape values, so the parameters do not guarantee a particular color everywhere.

The shared evaluator in `scripts/lateralus/rehearsal-palette.js` is used by the current rehearsal and the editor's read-only Gradient stretch lane. Frame values are selected at `floor(audio_time × fps)`, whereas the page overlay uses the continuous audio time. The separate offline deep-zoom composite and alternative exports require their own parity check before these statements are applied to them.

`palette-human-traces.json` records the sampled phase, saturation, overlay contributions and cycle width from 372 to 402 seconds, bound to the exact score, rehearsal page and palette module hashes. `scripts/lateralus/check_palette_history.py` verifies these samples alongside the historical score comparisons. The trace is evidence for recovery, not an editable replacement or a claim about the signal between frame times.

## Choruses: cumulative phase automation

The user requested phasing across each chorus, then asked for more than one cycle. Events 39288 and 39310 show the revision from one cycle to 2.5. The second edit restores the pre-change score and adds a continuing offset, so the color reached at the end of a chorus carries into later sections instead of snapping back.

For the instrumental chorus, Chorus 1, and Chorus 2, respectively, the original edit adds `2.5 × S7((t−start)/(end−start))` to **every** frame; the clamped `S7` leaves the full 2.5-cycle offset in place after that chorus. The offsets sum. Boundaries in the approved score are 73.7667–98.85, 152.66–169.97 and 231.02–247.93 seconds.

Compared with `lateralus-before-chorus-gradient-phase.json` (SHA-256 `bc650babbfabcfd7b62230bf7bd8fa7236fcdeb401ea339ded8b39a782843d9e`), the approved score matches this cumulative formula modulo one cycle within `8.89e-16` in the checked intervals 74–98, 153–166 and 232–247 seconds. Those intervals intentionally avoid later edits around boundaries; this is not proof that every later section still consists solely of this change. The existing recovered `palette_phase` lanes represent this additive automation, with their reference curves retained for exact unchanged playback.

The original generator also assigns chorus hue `0.02 + 0.13 × mid RMS` before the cumulative phase edit. An independent check against the approved score and the original three-band studio features confirms this composition modulo one cycle in 74.5–98, 154–165 and 232–247 seconds, with maximum errors below `3.5e-14`. Run `scripts/lateralus/check_palette_chorus_sources.py` to repeat it. These windows avoid scene boundaries and the later Chorus 1 tail retiming, which need separate recovery. This verifies the recorded studio source and gain; it does not make the recorded data a live input or establish routing during excluded transitions.

The Chorus 1 tail uses a different clock across the cue boundary. Session event 39271 sampled the complete earlier score at `t − S7((t−166.2)/4.6)` for 166.2 ≤ t < 170.8, linearly interpolating continuous frame fields; the palette selector itself was taken from the left frame. The user-visible post-chorus cue then moved to 169.97. A later edit added the 2.5-cycle chorus phase using the new, actual time `t`, not the retimed source clock. Comparing both historical snapshots to the approved score verifies the retimed hue to `5.7e-14` and the subsequent phase addition modulo one cycle to `5.3e-14` throughout 166.2–170.8. Thus the old chorus's mid-band hue and its outgoing post-chorus hue are blended by the original scene transition before resampling; those terms must not be independently sampled from the new time. The verification script checks both snapshot hashes and both stages.

At the Chorus 1 and 2 entrances (152.66 and 231.02), the original generator blends the held outgoing pre-chorus hue into `0.02 + 0.13 × mid RMS` over 0.7 seconds using quintic smoothstep. The outgoing value is `0.58 + 0.15 × smoothed mid RMS + 0.27`, sampled at the cue; the smoothing is the causal update `state += 0.018 × (mid − state)`. The later 2.5-cycle automation is then added at actual time. The verification script reproduces all sampled entrance hues modulo one cycle within `1.8e-15`. This is a transition from a held outgoing value, not a second live mid-band input throughout the blend.

The instrumental chorus uses a separate swell. A studio-band transient detector places the crash at 73.766667 seconds. In the preceding 0.62 seconds, the generator accumulates `0.05 + mid RMS²` per frame and divides by the total accumulated through the crash; quintic smoothstep of this normalized progress blends the current intro hue `0.54 + 0.09 × smoothed mid` into the current chorus hue `0.02 + 0.13 × mid`. The independently reproduced sampled hue differs from the approved score by at most `4.5e-16`. Because the normalization uses the total up to the future crash, this verified studio reconstruction is not a causal runtime transition detector.

For these same checked frames the stored palette selector is zero, so the rehearsal's CSS filter is `none`; it does not apply the verse sRGB transfer tables or the post-chorus rainbow filter. The optional chorus background is a separate shader effect, enabled only when its checkbox is on and faded in and out at the cue boundaries; it can change the image even when the hue and palette selector are identical. The page sets shader time from the continuous audio clock but selects score frames by `floor(time × fps)`. These facts describe the current interactive rehearsal, not necessarily an offline deep-zoom export.

## Held-chord outro

From 531 to 531.7 seconds the original score uses a quintic transition from pinch-harmonic hue `0.58 + 0.15 × mid RMS` to held-chord hue `0.03 + 0.18 × low RMS + 0.36 × mid RMS`, with the existing 18.5-cycle phase offset added. Both formulas read the current recorded band sample during the blend: this outgoing hue is not a frozen value. Independent comparison reproduces all 42 stored frames modulo one cycle within `3.6e-15`; the same verification script checks it.

The original rehearsal generator specifies the held-chord hue as `0.03 + 0.18 × low RMS + 0.36 × mid RMS`. In the approved score, from 531.70 seconds through the final frame, the stored, unwrapped phase matches `18.53 + 0.18 × low + 0.36 × mid` within `3.56e-15`, using the original three-band file (SHA-256 `25671e10faee6c6372ed8f46e95fc80035f829254d7e515995aba4560996271a`). The 18.5-cycle accumulated offset includes later changes; integer cycles are equivalent after wrapping. The first 0.70 seconds are a transition and must not be represented by the steady formula alone.

Over that same verified interval, the stored saturation is 0.78 and preset index is zero. The renderer still applies its normal Julia palette and shader lighting, and the page-side Human overlay is inactive. The outro brightness fade and kick zoom are distinct controls and should not be inferred from the hue formula. These are verified studio features and gains, not evidence of a live instrument-separated signal.

## Human treatment in the offline composite

The archived `final cardioid run` full-song export uses `export-lateralus-snapshot.mjs` to render the archived rehearsal page and shader frame by frame. Its separately rendered 10-million× spiral insert occurs later than Human, so Human is rendered by the full-song page, not the high-precision insert. The archived page has the same Human saturation, phase and `ncycle` formulas as the current rehearsal. All 60 Hz score fields from 395 to 402 seconds are identical between that archived score (SHA-256 `555b71e5a38143094b5fee693aa46ff7c127335f8833cea6c64f7327e82ee405`) and the approved current score.

`node scripts/lateralus/check_human_export_parity.mjs` runs both archived page/shader and current page/shader in the same headless browser using the archived score and the exporter's `(index + 0.01) / fps` clock. At 396, 397.5, 398.5, 399, 400, 400.9 and 401.5 seconds their canvas screenshots matched byte-for-byte at a 960 × 600 browser viewport. This verifies sampled browser renders before video encoding, not every frame, the final MP4 compression, a 1920 × 1080 render, or the separate high-precision spiral. The archived shader has a 1500-iteration cap and an additional offline-style control, whereas the current shader caps at 1024; the archived score's offline-style field is absent during Human and the renderer uses its normal 500-iteration setting. Those differences were inactive for the seven checked images, not a general proof of shader equivalence.

## Human fill and Solo 2 score phase

`recover_human_palette_score.py` derives stored Human phase from the recovered
Swing anchor through the hold, then restores the original mid/high-driven
phase across the fill using the saved wrapped offset. It also reproduces the
stored saturation fade and restoration. The phase from 396–405.3 seconds
matches within `1.78e-15` and saturation matches exactly. Page-side palette
and wavelength effects remain separate.

`recover_solo2_phase.py` reconstructs the original feature-driven phase
baseline and the later accelerating phase, hold and restart through 443
seconds. All 2,263 frames match within `7.11e-15`. Its amplitude was solved
using the future 443-second baseline and rate, so this recorded studio
automation is not a causal live Drive.

## Ranked remaining work

1. **Make the verified page-side presentation editable without changing playback.** Human hue, saturation and stretch and the verse color transfers are applied after the stored score. Preserve their composition order and continuous audio clock when moving them to a shared runtime contract; the historical traces are read-only evidence, not editable drivers.
2. **Check the color representation and export.** Verse tables are sRGB component transfers applied after grayscale, not editable OKLCH gradient stops. A replacement needs image comparison across intermediate values, not just matching endpoints. The independent deep-zoom composite and exports need separate parity checks.
3. **Recover unresolved sources before exposing more gains.** The 372–396
phase's timed ramp and studio anchor are now source-backed, but the anchor's
earlier bridge use is noncausal. Other song-wide phase changes and preset
filters remain to be audited. A saved frame establishes an output reference,
not its source.
