# Verified candidates for editable automation

Ranked by how directly an authored time curve can be recovered without
pretending a computed or audio-reactive result is a spline. Frame intervals
below are half-open and do not imply that scene boundaries are automation
boundaries.

1. **Swing camera zoom, 371.2–376 s.** This is a standalone quintic Hermite
   polynomial in log zoom, followed by exponentiation. The start and end
   zooms are `1.4317048483120958` and `3.423950441115409`. Initial log-zoom
   velocity and acceleration are zero; final velocity is
   `0.09095297337022241` and acceleration `0.03756660074998019`. The endpoint
   derivatives came from a cubic fit to neighboring pre-edit samples; once
   recorded they are authored curve parameters. The nine original endpoint-fit
   samples now travel with `swing-zoom-spline.json`;
   `verify_swing_fit_portable.py` reproduces the fit exactly and
   `test_swing_zoom_spline.py` verifies all 288 approved frames without the
   original temporary score. Best first spline lane.
2. **Swing c journey, 371–377 s.** A quintic smoothstep between two complex
   endpoints exactly reproduces all 360 frames. It is a time-authored route,
   but changing c may affect the visual target and its camera, so retain
   their relationship and evaluate the result rather than claiming that
   the fixed recorded center is always correct.
3. **Bridge brightness build, 289–372 s.** The saved intermediate matches
   all 4,980 approved brightness frames exactly. A timed smoothstep across
   the whole interval, plus a half-second entry envelope, blends the incoming
   recorded brightness toward the value at 372 s. This is one automation
   modifier spanning several cues, not an independently authored brightness
   curve: preserving or editing it requires retaining the input baseline.
   The formula is captured in session command 39650 in
   `session-automation-provenance.json`.
4. **Human held vocal, 399–400.95 s.** Exact replay for 117 c and camera-center
   frames comes from a hold until 399.2 and a quintic Hermite c curve with
   matched endpoint position, velocity and acceleration. The center is
   derived from the moving repelling fixed point, not an independent camera
   spline. `check_human_seed_recovery.py` verifies both outputs; changing the
   seed should recompute the tracked center.

These checks use the saved intermediate studio files in `tmp/live-setlist`.
Before building a durable import, capture and bind their hashes and the
approved score hash. The 10-million-times deep-zoom footage remains its own
special case. Palette cycling, RMS contributions, lobe clipping, and
CycleBank breathing should remain identifiable as their actual processes;
an interpolating curve through their final frames would conceal their inputs.
