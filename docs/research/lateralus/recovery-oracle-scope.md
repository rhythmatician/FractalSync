# Historical recovery oracle scope

The architecture manifest distinguishes scripts that only assert or report
from producers whose saved evidence is consumed by the editor or Rust tests.
Neither group is the runtime evaluator. The `runtime-core` modules named in
each entry retain authority for playback, geometry and tracking.

Eleven independent assertion/report scripts are registered as diagnostics.
They check saved evidence or preview responses, or assess precision and
initialization limits. Their computed values are not accepted playback or
training inputs. In particular, the arbitrary-precision and future-informed
experiments remain independent diagnostics, rather than being replaced with
the binary64 implementation they are investigating.

Six fixture producers are registered as behavioral mirrors with executable
checks in `backend/tests/test_lateralus_recovery_parity.py`:

| Producer | Executed parity scope |
| --- | --- |
| `capture_spiral_branch_path.py` | Regenerate the historical trajectory from checked-in `live-spiral-inputs.json`; compare seed path and inverse landmarks with the fixture replayed by `runtime-core/tests/inverse_branch.rs`. |
| `assess_seeded_causal_spiral.py` | Regenerate the cached inverse levels and synthetic perturbed trajectory; compare both with the fixtures replayed by `runtime-core/tests/seeded_inverse_branch.rs`. |
| `recover_solo1_gains.py` | Execute its fixed-point displacement kernel and compare with Rust principal fixed points, including zero displacement and weighted edits. |
| `recover_chorus2_solo_camera.py` | Execute the fixed-point kernel used for both camera passages and compare with Rust principal fixed points. |
| `recover_pitstop_components.py` | Execute its heading kernel and compare with Rust Scale/Turn headings on the regular marked repelling chart. |
| `recover_pitstop_full_components.py` | Execute its heading kernel against the same Rust authority; importing the module does not run archival file IO. |

The four archival `recover_*` commands require historical full-score and
studio-band inputs that are not all committed. Their new tests cover the
extracted geometry kernels, not full regeneration of every route, filter,
limiter or gain vector. They preserve the original NumPy expressions and
their use in the recovery commands. Probe points cover both half-planes,
deep exterior points, and both sides near the principal square-root cut.
The heading parity check applies only where the Rust repelling chart is
defined; separate binding assertions preserve Rust's rejection of invalid,
neutral and branch-cut inputs.

The two Python bindings used by these checks are thin calls to existing
`point_of_interest::principal_landmark` and
`model_io::fixed_point_effect_headings`. No geometry formula, chart policy,
controller version or historical score is changed by this registration.
