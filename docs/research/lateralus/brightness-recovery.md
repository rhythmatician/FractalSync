# Studio brightness recovery

The 30 `choreography-*-brightness-components.json` files decompose the
approved studio score's brightness parameter. They cover all 33,856 frames
exactly once. At each frame the signed components sum to the recorded
brightness within `9.52e-14`.

The artifacts expose **recorded studio contributions** for inspection. They
are not yet independent editable routes, and they are not measurements of
on-screen luminance. The renderer and later browser palette and echo effects
can change the displayed image after this parameter is applied.

Examples of recovered structure include the intro's timed lift and
mid-band-driven swell; the Verse 2 low-RMS and eighth-note contributions
with the 42-frame scene blend; the retimed high-to-low chorus/post-chorus
handoff; the bridge's timed brightness build; the held-vocal parabolic peak;
and the finale's low RMS and kick attack. Transition and remap lanes are
signed corrections: they preserve the full crossfade while showing the
underlying terms. The component grouping is an accounting choice, not a
claim that the original program exposed each component as an editable knob.

The artifacts are bound to the approved score and the original three-band
studio feature file by SHA-256. A missing or different reference should not
be presented as verified historical decomposition. The chorus-end time warp
and some of the recovered processing are offline; the artifacts do not claim
causal availability on a live performance.

## Rebuild and verify

The following script derives component samples from the score, original
bands, and artifact metadata templates. It uses the templates' lane IDs,
labels, descriptions, and clocks, but does not read their sample values.
It writes a separate directory for comparison. The second script checks all
source hashes, finite values, exact one-time frame coverage, and sum error.

```powershell
$bands = 'C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt'
$out = 'C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/brightness-rebuilt'
.venv/Scripts/python.exe scripts/lateralus/rebuild_brightness_components.py `
  docs/research/lateralus/choreography-snapshot.json $bands docs/research/lateralus $out
.venv/Scripts/python.exe scripts/lateralus/check_all_brightness_components.py `
  docs/research/lateralus/choreography-snapshot.json $bands $out
```

The local feature file is generated from the supplied studio master and is
not included in the repository. See `verse2-presentation-recovery.md` for the
Verse 2 reconstruction and browser-only verse palette treatment.
