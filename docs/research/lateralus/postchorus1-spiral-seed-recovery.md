# Post-chorus 1 and live spiral seed recovery

The stable post-chorus from 170.800 to 178.683 seconds is exactly `-1 + (0.05 + 0.09 * low_rms) * exp(0.8 i * (t - 168.97))`, with the original 168.97-second phase origin retained after a later edit moved the displayed section cue. The accompanying artifact separates the timed orbit from the low-band radial contribution. Maximum error against the approved score is 2.22e-16. The preceding retimed chorus handoff remains outside this artifact.

The live rehearsal spiral from 483.2167 to 520.8000 seconds uses a saved studio seed plus an offline spiral seed track blended using the original seventh-degree approach and release curves. Its artifact exposes the unseparated recorded input, dependent compositing adjustment, and the blend weight. It reconstructs 2,256 approved seed samples with zero observed error. The recorded input can include audio-driven motion and the overlay subtracts part of that input: they are not independent authored and Drive components. This is the live-depth rehearsal track, distinct from the high-precision offline render.

Rebuild using the original local studio evidence:

```powershell
$root = 'C:/Users/JeffHall/git/FractalSync/tmp/live-setlist'
$score = 'docs/research/lateralus/choreography-snapshot.json'
$bands3 = "$root/lateralus-full-bands.txt"
$bands5 = "$root/lateralus-full-bands-guitar.txt"
.venv/Scripts/python.exe scripts/lateralus/recover_postchorus1_components.py $score $bands3 $bands5 docs/research/lateralus/choreography-postchorus1-c-components.json
.venv/Scripts/python.exe scripts/lateralus/recover_live_spiral_seed.py $score $bands3 $bands5 $root docs/research/lateralus/choreography-live-spiral-c-components.json
```

The spiral recovery runs the original local historical track scripts, which in turn read local course data. The artifact records the snapshot and top-level track-script hashes but does not yet fingerprint that entire transitive script and data dependency chain. Use the recorded track as review evidence, and verify against the score on every regeneration.
