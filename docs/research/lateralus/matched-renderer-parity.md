# Historical handoff renderer checks

The 960x540 matched-joins export used Chrome, the Intel UHD 770 Direct3D11
renderer, the matched score/page/shader, and 30 fps H.264. Session line 38637
records the pre/post video-frame ranges: `[14378,14496)` and
`[15625,15691)`. `render-matched-pre-diagnostic.mjs` recreates either range
without changing the original export. On the same GPU with Chrome 157, FFmpeg
`psnr=shortest=1` reports infinite Y/U/V PSNR for all 118 pre and 66 post
decoded frames against `matched-pre-v3.h264` and `matched-post-v3.h264`.

The newer full-HD export is a **different** matched-score version. It used a
1920x1080 insert and encoded its entire preceding song as one session. The
first 120 decoded frames of its post stream reproduce exactly with the same
browser/GPU when the original 120-frame flush batch is reproduced. A restarted
96-frame pre-tail encode is not pixel-identical to the archived tail (about
31.19 dB average PSNR); a one-frame shift reduces it to about 15.69 dB. The
original pre stream's prior encoder state is a possible cause, not an
established diagnosis. Preserve archived media for an unchanged export.

`check-matched-renderer.mjs` records a separate screenshot-versus-lossy-video
comparison, `matched-renderer-diagnostic.json`. Its raw-image differences do
not contradict the decoded-video parity above: H.264 compression changes the
raw pixels. Comparisons use explicit frame timing; use `psnr=shortest=1` when
one input is longer, since FFmpeg otherwise repeats the shorter stream's final
frame and reports a misleading non-identical aggregate.

These are environment-specific diagnostics, not a cross-GPU guarantee or
proof of visual continuity across the float64 offline renderer and WebGL.
`render-validated-handoffs.mjs` therefore checks the actual asset hashes,
renderer source, Chrome version and GPU, and emits new full-HD segments only
for an explicit validated edit. It does not assemble video or alter the
frozen clip. The new segments require visual review; no-op rendering is
rejected so the original archived material can be reused.
