# Camera evidence coverage

`camera-evidence-coverage.json` indexes the pinned 33,856-frame studio score
at 60 Hz. `scripts/lateralus/audit_camera_coverage.py` validates reference
hashes, audits available frame ranges, checks selected saved values and
independently replays the live-spiral inputs. It reports zero uncovered
frames for center, zoom, and rotation. This means there is verified evidence
for every output frame; it does **not** mean every control has been
reconstructed or made editable.

When artifacts overlap, the manifest retains the first evidence assignment;
it is not an exhaustive list of redundant sources. An `operation` may use
pinned studio features. `hybrid`, `recorded_state`, and `generator_output`
explicitly retain dependencies or outputs that are not fully decomposed.
`derived_tracking` is a coupled trajectory, not an independently authored
camera path. Individual artifact verifiers are still the authority for their
exact formulas and frame-by-frame comparisons; the coverage script does not
re-execute every original operation.

The previously missing 150 center frames at 437.5–440 seconds now have an
explicit proof: `recover_finale_entrance_center.py` compares the approved
score with the pinned original generator, and both camera-center components
are exactly zero at every frame. The zoom and rotation time warp does not
modify the center.

The bridge zoom from 289–371.2 seconds is now factored into the original
generator's timed five-eighth pulse and geometric scene joins, the historical
breathing revisions, and the recorded CycleBank phase replacement. The full
formula reproduces the approved zoom within `3.11e-15`; see
`bridge-zoom-baseline.json` and `verify_bridge_zoom_portable.py`. Its selected
CycleBank phase is studio-specific evidence, not a live causal selector.
Swing center and rotation from 289–399 seconds now have their original timed
target and zoom-gated state recurrence in `swing-camera-target.json`; the gate
still depends on captured pre-spline zoom and incoming rotation state.
`verify_swing_camera_portable.py` reproduces that camera without the temporary
generator score. The Human hold, Human fill, Swing spline, and Chorus 1 also
have portable verifiers against their captured minimal inputs; those inputs
remain labeled recorded when their upstream source has not been decomposed.
Post-chorus 2 rotation is likewise decomposed into its previous solo target,
timed fade, and zoom-gated state in `pre2-post2-camera.json`. These remain
read-only evidence rather than editable controls. Source-specific
recorded audio phases, tracked landmark inputs, stateful rotation, and the
noncausal studio log-zoom smoothing also remain explicit dependencies.
