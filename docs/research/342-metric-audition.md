# Native Shore / quartic metric audition

This experiment selects an authored move whose Julia images differ visibly when
only the planning metric changes. It follows the opt-in native planner in PR
#364. It adds an offline experiment and presentation adapters; runtime geometry,
solver tolerances, the Julia shader, and the editor renderer are unchanged.

## Selected move and observed difference

The selected route starts at `c = -0.25 + 0.10i` and ends at
`c = -0.25 + 0.63i`. Both versions hold for one second, travel from 1 to 9
seconds, and hold for the final second. The native `map-path/1` geodesic compiler
and its C3 stopped-anchor timing law evaluate both projects at 30 fps.

At five seconds, the native frame values are:

| Metric | Re(c) | Im(c) |
| --- | ---: | ---: |
| Shore | -0.2389085388585429 | 0.5784185439761230 |
| Quartic sensitivity | -0.23571139642376457 | 0.39974690821042674 |

In the rendered overview, the Shore image has pronounced notches and branches
while the sensitivity image retains a broader, rounder outline. Both reach the
exact same final parameter at 9 seconds. This is predominantly a difference in
the allocation of motion through the route, with a smaller change in route
shape. Maximum simultaneous parameter separation is `0.20549410433720386` at
4.3 seconds. Parameter separation is a screening diagnostic, not a perceptual
quality score.

The delivered video has two consecutive ten-second views of this one move:

| View | Fixed camera center | Fixed zoom |
| --- | --- | ---: |
| Full Julia set, video seconds 0–10 | `[0, 0]` | 0.9 |
| Boundary detail, video seconds 10–20 | `[0, 0.8]` | 4.0 |

Each view uses exactly the same camera on its two sides. The second view repeats
the same native route and timing. There is no camera tracking, rotation,
soundtrack, audio modulation, time offset between sides, or altered playback
rate in the video. The HTML auditions additionally provide synchronized
scrubbing, single-frame stepping, and shared playback-speed controls.

The canonical shader contains `hueShift = u_hue + 0.02 * u_time`. A native C3
Taylor spline authors `color.palette_phase = 0.35 - 0.02t` to cancel that shared
drift without editing the shader or substituting timestamps. The resulting hue
input is 0.35 within binary64 roundoff at every exported sample. Saturation is
0.85 and brightness is 0.65 on both sides.

## Geometry and selection

Both projects retain the same raster identity and the same authoring precision
policy, `geometry-provider/1;authoring-f64/1`. Shore uses its existing defaults:
`epsilon = 0.0001`, `lambda_sq = 1`, and `quality = raster_bridge`. Sensitivity
adds only:

```json
"sensitivity_metric": {
  "provider_version": "experimental-quartic-response-field/1;conformal",
  "epsilon": 0.5,
  "policy": "operational_continuation"
}
```

The two epsilon parameters regularize different fields. The sensitivity floor
remains 0.5 throughout the screen; it was not tuned separately for the winning
route. Constant scaling of a metric alone would not create this fixed-endpoint
geodesic comparison's difference. The spatial variation and connection matter.

The screen covered 54 distinct directed endpoint pairs. Twenty-six compiled
under both metrics; 27 were refused by Shore and two by sensitivity, with one
route refused by both. Refusals retain the native error, including singular
raster samples, shooting failures, and domain or tolerance checks. No refusal
was repaired by weakening checks or substituting a straight line. Some reversed
routes compile where their forward shooting initialization fails, so these
counts describe the implemented solver's screen, not mathematical existence of
geodesics.

Initial small and broad interior examples produced images that looked too
similar. The selected route approaches the cardioid boundary more closely and
produces a conspicuous branching-versus-rounded-shape difference in the actual
shader output. A period-two bulb example also compiled but was less visually
distinct and was omitted from the delivered video.

All candidate inputs and actual compiler results are retained in
[screened-candidates.json](342-metric-audition/screened-candidates.json) and
[screening.json](342-metric-audition/screening.json). The chosen camera variants
are in [selected-candidates.json](342-metric-audition/selected-candidates.json),
and their native diagnostics are in
[selected-results.json](342-metric-audition/selected-results.json). The four
small `.fractalsync` files under that directory are directly editable native
projects.

## Verification and limits

The packaging adapter requires the complete authored projects to agree after
removing the metric selection and top-level identity/display metadata. It also
requires equal duration, fps, complete frame count, frame timestamps, every
non-seed parameter, and effective camera center. Deliberately truncated exports
and altered camera, timestamp, and duration inputs were rejected.

The selected native projects preserve their exact departure and arrival
coordinates. Their paired rendered pixel buffers are identical at 0, 1, 9, and
9.966666666666667 seconds in both camera views. At five seconds, 15.89% of
overview pixels and 27.58% of detail pixels differ by more than 8/255 in at least
one RGB channel. Those are descriptive image differences, not a smoothness or
preference score.

The experimental integration tests passed locally: seven tests with
`experimental-sensitivity-atlas` enabled and two with it disabled. The new
generator compiled and executed against the same native core. JavaScript and
Python adapter syntax checks passed, and the final H.264 video was decoded and
inspected: 1152 by 648 pixels, 30 fps, 600 frames, 20 seconds, no audio.

The environment lacked a usable Chromium binary, and downloading Playwright's
Chromium returned HTTP 403. The delivered MP4 therefore uses the unchanged GLSL
ES shader in an offscreen Mesa EGL/GLES context. Static uniforms are read from
the canonical browser adapter; its audited dynamic bindings are protected by
an exact source hash. Render audit files identify this backend and explicitly
record `browser_validated: false`. The portable HTML embeds the existing
browser renderer and shader, but browser execution was not validated here.
Pixel equality between EGL and other GPU/browser implementations is not claimed.

The Shore span uses 256 integration steps, with step-doubling error
`9.143917163045803e-6` and dense-output error `6.866388463862353e-6`, against
tolerance `1.06e-5`. It reports 6,265 unresolved provider queries under the
explicit raster-bridge policy. The sensitivity span uses 64 steps, with
step-doubling error `3.326391807765144e-7`, dense-output error
`3.5306986791181325e-7`, and no unresolved queries. These are numerical
diagnostics of the implementations, not formal error certificates or a
comparison against an exact signed-distance metric.

The quartic field remains an operational marked-response construction. This
selected audition demonstrates a substantial visible consequence and supplies
a concrete motion-preference test. It does not establish that this field
measures whole-image sensitivity or produces better motion in general. No
production default changes follow from the example.

## Reproduce

From the repository root, generate the native exports:

```bash
cargo run --locked -p runtime_core --release \
  --features experimental-sensitivity-atlas \
  --example metric_planning_audition -- \
  /tmp/fractalsync-audition \
  docs/research/342-metric-audition/selected-candidates.json
```

Use `screened-candidates.json` instead to reproduce the full screen. A refused
rerun removes that metric's old output files, so an earlier successful export
cannot be mistaken for the latest result.

Build an offline viewer and optionally render with Playwright/Chromium:

```bash
node scripts/project/metric-audition.mjs \
  --shore /tmp/fractalsync-audition/cardioid-overview/shore-performance.json \
  --sensitivity /tmp/fractalsync-audition/cardioid-overview/sensitivity-performance.json \
  --output /tmp/fractalsync-overview.html \
  --video /tmp/fractalsync-overview.mp4 \
  --width 1152 --height 648 \
  --title 'Boundary approach: full Julia set'
```

Omit `--video` to create only the self-contained HTML. The Node video path uses
the frontend's Playwright installation and respects
`PLAYWRIGHT_EXECUTABLE_PATH`. Repeat with `cardioid-detail` for the fixed close-up.

The Linux offscreen fallback used for the delivered MP4 requires system
EGL/GLES, FFmpeg, NumPy, and Pillow:

```bash
python3 scripts/project/metric-audition-egl.py \
  /tmp/fractalsync-overview.html \
  --output /tmp/fractalsync-overview.mp4 --video
```

Both render routes consume native exported frames; neither evaluates a second
geometry or choreography implementation. The EGL adapter is an offline
presentation diagnostic, not a training or production renderer.
