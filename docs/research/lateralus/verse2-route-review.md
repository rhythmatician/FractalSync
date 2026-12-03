# Verse 2 route review evidence

`choreography-verse2-route-review.json` keeps the recovered 60 Hz `c` baseline samples for review, together with the original lyric candidate onsets, applied overrides, and transfer timing. It is a recording of the baseline contribution from the four-way generator replay; the incoming 0.7-second blend includes the previous scene, which can itself depend on audio. Adding the existing cyan, magenta, and coupled-limiter contributions reconstructs the approved seed to 1.3e-15.

The eleven transfer windows come from the generator's original timing rules, including its per-cue departure overrides and padding. Padding can extend beyond an onset. The two long rests instead use a curved rest-drift calculation; they are labeled separately. These lyric annotations are candidates, with the four 2/1/1/2 vocal phase annotations explicitly unverified in their source.

The stored conjugated guide points are the original coarse map-route inputs. The original generator plans a `SteeringPath` through those points and applies other contributions; the guides are not themselves the evaluated curve. The original 60 Hz baseline samples are therefore the review authority, and no approximate path fit is represented as the original.

Rebuild with local original route inputs:

```powershell
.venv/Scripts/python.exe scripts/lateralus/recover_verse2_route_review.py `
  docs/research/lateralus/choreography-snapshot.json `
  docs/research/lateralus/choreography-verse2-c-components.json `
  docs/research/lateralus/annotations/studio-rehearsal-phrases.json `
  docs/research/lateralus/annotations/studio-vocal-onsets.json `
  C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/map-geodesic-screen.json `
  docs/research/lateralus/choreography-verse2-route-review.json
```

The output records hashes of the score, band identities, recovered component trace, annotation files and map-route inputs. Rebuilding with the same inputs produces byte-identical output.
