# Camera-aware visual timing of fixed native routes

2026-12-03. Research-only follow-up to #364 and #378; relates to #342, #150, #308, #320, and implementation issue #380. **No production timing or geometry changes.**

## Result

The fixed-floor Map Surface metric remains a geometric planning choice, not a universal visual clock. With fixed Julia seed routes the left-vertical baseline preference in #378 reverses with camera framing. Applying a bounded monotone clock to either route reduces the mismatch against the stopped-anchor timing envelope. For a moving camera a shared clock is substantially more effective than simply applying that correction to seed alone. It preserves the entire joint configuration-space curve, whereas a seed-only correction against a locked camera changes the relative synchronization.

The final rerun compiled the actual Rust CompiledProject at commit 6d71d619a651976855a564d7e4b7e8fc6319d61f using locked dependencies and the experimental-sensitivity-atlas feature (38.36 seconds, cached crates offline). Across 7,800 forward samples the maximum Euclidean seed discrepancy from the independent reconstruction was 3.919279910040356e-14, with all 15,600 float32 seed components bit-identical. A further 6,692 forward/reverse probes, including near dense knots, agreed and the four native solver diagnostic records matched #378. Reverse Shore retains 72 accepted resolution-limited geometry queries, not failed frames.

Native-verified full-resolution measurements (555×490, 30 fps):

| View | Geometry | Original E (pp) | Matched / shared E (pp) |
| --- | --- | ---: | ---: |
| Overview | Shore | 3.695903 | 0.219532 |
| Overview | Sensitivity | 2.176135 | 0.173060 |
| Detail | Shore | 1.429386 | 0.181941 |
| Detail | Sensitivity | 4.367118 | 0.373281 |
| Moving | Shore | 2.130538 | 0.775080 |
| Moving | Sensitivity | 2.532897 | 0.896605 |

E is 100 times the integrated absolute cumulative raw RGB activity mismatch against the stopped-anchor septic S(u)=35u^4-84u^5+70u^6-20u^7, u=(t-1)/8. The activity curve uses adjacent uncompressed per-channel absolute pixel differences normalized by their own total over 1–9 seconds. Both camera and seed hold on either side. Palette phase cancels the shader's time drift; the presentation wall clock remains unchanged. Lower E means closer agreement to this particular envelope, not calibrated perception, aesthetic quality, or musical fit. No audio was evaluated. The shared-clock improvement survives half-resolution averaging and 15 fps subsampling. The locked-camera optimization is a small search, not an optimality result.

## Mathematics and authoring seam

Use a degree-eight Bernstein clock w(u) with endpoint coefficients 0 and 1 and 0.35 ≤ 8(b[k+1]-b[k]) ≤ 2.5. The derivative is a degree-seven Bernstein polynomial whose coefficients are these differences. Nonnegative partition-of-unity basis weights guarantee the relative clock-rate bounds on the whole interval. Composition of smooth clocks with the native C³ stopped-anchor path preserves zero first, second and third derivatives at departure/arrival. Non-rest joins require composed jet matching in physical time, not just matching positions. A fixed joint path Q=(c,a) is reparameterized by Q(w); with separate clocks the joint path generally changes. Keep #308 continuity, #295 replay semantics, #326 typed identities and the #320 editor contract. #380 owns the implementation; the clock primitive should be independent of the choice of image diagnostic.

## Committed evidence and scope

- [native-rerun.txt](native-rerun.txt) is the historical native verification report, including environment, build commands, provenance, all moving variants, and portability correction. Its archive-relative paths refer to the original package, not to this compact repository directory.
- [result-summary.json](result-summary.json) is the original numerical summary (trailing newline normalized); [native-audit.json](native-audit.json) preserves the original numerical audit and content hashes, with scratch paths replaced by original/native-relative names.
- [reference-scores.json](reference-scores.json) retains the exact primary score and total-activity pairs from all 26 full-resolution forward renders and 10 lower-resolution moving renders. [clocks.json](clocks.json) contains the recorded coefficients, without refitting. Each entry is [seed clock, camera clock].
- [native_query.rs](native_query.rs) is the exact native runner that was compiled and executed (SHA-256 ec73744166aa20a58c4422dacddb10d357358cf5fb1c22feba997d04f39df0dc).
- [replay.py](replay.py) is a compact new reproduction driver for the frozen forward conditions plus baseline reverse seed queries. It is not the original archive harness. It evaluates exact native paths rather than interpolating frame samples and reuses the pinned canonical EGL adapter. It saves fresh raw adjacent RGB sequences, cumulative curves and primary scores. It does not refit clocks, generate videos, or reproduce every archived secondary diagnostic.

The complete original archive (FractalSync-native-timing-verified.zip, SHA-256 6f018a68695831a8878c24ed9ba1429ad1b8480d85c2dcda914164074531b98a) includes reconstruction and fitting scripts, original and native query/frame arrays, dense probe runner, archived raw RGB series, build/test logs, the portability patch, raster and videos. The archive was verified against its SHA256SUMS before publication. It remains an offline deliverable; large binary assets and raw arrays are deliberately not duplicated in Git. The archived videos were not re-encoded with native samples; native replay produced identical measured streams at the retained sampling conditions.

The new compact driver's syntax, generated query manifest, shader-input construction and score computation were tested against the archived native outputs locally: all 7,800 frame shader inputs have identical float32 components, recomputed forward query timestamps differ by at most 1.7763568394002505e-15 seconds, and all 26 archived full-resolution primary scores and total RGB values are reproduced from their raw deltas exactly. No new Cargo build or new renderer run of this compact driver was performed during publication; the native build and actual rendering described in the archived report were performed in the preceding experiment. Do not relabel this as current-main, cross-platform or native camera-group verification.

## Reproduce the compact fixture

Use Linux with EGL/GLES (Mesa), Python and Cargo; the local repository must contain both pinned commits. If the original #378 branch is not present locally, fetch the PR ref before replaying (see the pinned report source below). From a checkout containing this evidence directory:

```sh
python -m venv /tmp/fractalsync-timing-venv
. /tmp/fractalsync-timing-venv/bin/activate
python -m pip install -r docs/research/380-joint-visual-timing/requirements.txt
python docs/research/380-joint-visual-timing/replay.py . /tmp/native-timing-replay --width 555 --height 490
```

Use an empty output directory. Add --offline when Cargo's locked dependencies are cached. The script uses a disposable shared clone at the pinned native base, writes only an example there, and never changes the caller's checkout. It verifies shader/adapter identities, validates coefficient bounds, exact anchors/holds and matching endpoint RGB buffers, and exports actual query timestamps and seed coordinates. Compare results.json E_pp and total_rgb against reference-scores.json; differences across toolchains and graphics backends should be reported, not silently tuned away. The 278×246 moving subset can also be compared. The exact previous audit was made using saved source timestamps, not recomputed coefficients.

References: [PR #378 report](https://github.com/rhythmatician/FractalSync/blob/243c3a5043e09d7a72ac46c338d25828b4fc7f7c/docs/research/342-metric-validation.md), [pinned native summary](https://github.com/rhythmatician/FractalSync/blob/243c3a5043e09d7a72ac46c338d25828b4fc7f7c/docs/research/342-metric-validation/native-summary.json), [native seed planner](https://github.com/rhythmatician/FractalSync/blob/6d71d619a651976855a564d7e4b7e8fc6319d61f/runtime-core/src/project_map_path.rs).
