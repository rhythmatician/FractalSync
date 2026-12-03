# Chorus 1 Cartesian seed evidence

`choreography-chorus1-c-components.json` describes the historical studio seed from 152.667 through 169.950 seconds, on the 60 Hz clock. Its terms sum to the approved score. The recorded remainder is a residual and can itself contain audio-dependent motion; it is not an independently recovered authored path.

The mini-Julia motion starts at 155.84 s as a 0.00016-amplitude combination of a slow orbit and centered, 0.1-smoothed low/high RMS on the real/imaginary axes. Earlier approach motion uses the same shape with 0.00008 amplitude, active from 153.35 to 155.84 s. The original snapshots verify both terms. From 166.2 to 170.8 s the historical edit resamples the entire passage with a seventh-degree time warp; each recovered mini term is resampled on that same clock, including interpolated endpoints.

A later entrance edit adds a separately identified empirical low/high correction between approximately 153.55 and 155.85 s. It uses a two-channel regression on high-pass residuals from 156–167 s, Gaussian smoothing over 18 frames, and a three-frame shift. It is an offline, noncausal studio correction, not a live audio mapping. Regression coefficients and all input fingerprints are stored in the artifact.

Rebuild and check, with the original local evidence available:

```powershell
.venv/Scripts/python.exe scripts/lateralus/recover_chorus1_components.py `
  docs/research/lateralus/choreography-snapshot.json `
  C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands.txt `
  C:/Users/JeffHall/git/FractalSync/tmp/live-setlist/lateralus-full-bands-guitar.txt `
  C:/Users/JeffHall/git/FractalSync/tmp/live-setlist `
  docs/research/lateralus/choreography-chorus1-c-components.json
```

Recovery checks compare each identified edit to the actual historic input and output snapshots. The mini motion differs by at most 4.9e-15, approach by 6.1e-17, and empirical correction by 6.0e-17. The score, band streams, and historical snapshots are fingerprinted. Camera tracking, zoom, and rotation are coupled to the seed and are outside this seed-only evidence.
