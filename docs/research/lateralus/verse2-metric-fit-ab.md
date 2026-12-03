# Verse 2 metric-grid fit A/B

The comparison uses the approved studio score as the reference. The fitted candidate replaces only the recovered 60 Hz Verse 2 baseline with the fitted metric-grid trajectory, while retaining the original recorded Drive and every other score field. Two additional choices render the original and fitted baselines with recorded Drive suppressed. All four share the original studio clock and presentation settings. The candidate is not a new model performance.

The current fit uses 280 waypoints, joined by piecewise-linear routes over a bounded 13-by-13 metric grid. Each interval uses seventh-degree ease. Its maximum difference from the historical baseline is 0.0557834 in complex `c`, at 179.1333 seconds; RMS is 0.0070564. The fit's maximum local tangent metric estimate is 0.14708; that number is not an exact geodesic distance. Visual playback is needed to judge the result.

The historical transfer is a different construction: the generator selects the shortest of the saved coarse route guides, makes a rounded cubic Bézier `SteeringPath`, approximates intrinsic arc length with 8,192 samples, and uses quintic smoothstep pacing. Lobe response blends at either end, the distinct long-rest drift, conjugation and the incoming scene blend also affect the saved baseline. The grid fit does not replay those original operations; neither method proves an exact geodesic.

Rebuild locally with original studio evidence:

```powershell
.venv/Scripts/python.exe scripts/lateralus/build_verse2_fit_ab.py tmp/verse2-fit-ab.json
```

The builder checks source hashes, verifies unchanged fields outside the requested interval and verifies that all non-seed channels remain unchanged. The normal path editor deliberately preserves the original when control points match their reference, so that no-op preview must not be mistaken for a direct comparison of the fitted trajectory.
