# #342: Quartic sensitivity metric and the current authoring provider

Reconciliation of PR #351 against main 8b69dc693d06d26c7f052c0efd7b719566a491fa.

## Keep the meanings separate

The current geometry-provider/1 and geometry-provider/1;authoring-f64/1
contracts return coherent signed-distance raster jets. The authoring mode
retains binary64 interpolation before differentiation; it does not supply
greater spatial resolution, verified derivative fidelity, or a new metric.
The native MapPath versions persist those provider identities, the raster
content hash, and a geometry-quality policy. None of those identities may
silently select the sensitivity field.

The experimental quartic response metric instead evaluates h=-log(|Z|²+
epsilon^4)/4, with G=exp(2h) I. It is a conformal metric, not the
signed-distance graph metric. Z is the analytic squared reciprocal of the
marked preimage response. A regularization floor does not make Z a signed
distance, and no eikonal or raster-resolution check is appropriate for it.

A feature-gated query is exported from geometry_provider:

    query_quartic_sensitivity_metric(c, epsilon, policy)

Its version is experimental-quartic-response-field/1;conformal. The
returned sample contains the coherent log-gain jet at fixed epsilon, the
positive metric, and explicit evidence. OperationalContinuation is a
deliberate permission to evaluate the analytic candidate without asserting
natural gain fidelity. RequireAtlas takes a prepared atlas and refuses
uncovered, unresolved, or otherwise failed queries. Its evidence records
the existing mathematical unregularized k/|B| value envelope, not
derivative fidelity, a floating-point bound, or perceptual fidelity.
Changing epsilon does not change the natural-response evidence.

There is no global radius-two restriction in this metric query; its
analytic domain is Re(c)<0 subject to numerical representability. The
existing raster providers keep their own domain and all existing validity
and selection rules. Neither policy installs a global provider or changes
a project, force controller, distance raster, or legacy replay.

## Native project integration boundary

The current native project already has its own intrinsic path and
authoring machinery (map-path/1, /2, /3, and scale-twist-map-path/1).
It uses a signed-distance GeometryJet, provider/raster identity, and
a connection derived via manifold.rs. The new query deliberately does
not construct a fake GeometryJet. A future native planner must introduce
an explicit metric-level dispatch and a distinct persisted geometry
identity/coverage policy before accepting this candidate. Such dispatch
must preserve current path versions and handle the new domain rather than
blindly extending the old disk. Regional derivative bounds in the
round-3 report are for the chosen operational formula.

The previous metric-only work experiment remains valid for its specified
Lagrangian model. It does not impose a mechanical energy ledger on
directly prescribed continuous trajectories. Epsilon can affect the
geometric route, pacing, or cost according to which role the planner
assigns it.

## Reconciliation checks

The merge retains main's evidence byte-identity rules, authoring-f64
provider, native project dependencies and research index; adds the
round-3 example declarations and generated-file annotations. Tests in
the sensitivity_atlas library suite exercise metric positivity, endpoint
and far-exterior queries, refusal of invalid values, preservation of the
existing authoring provider's version/domain, and the same replayed
near-Shore certificate under both explicit policies. The existing
v1/v2 replay and v3 proof gates remain in place.

This reconciliation uses the GitHub repository API; the previous local
development checkout and Cargo toolchain are unavailable. The new tests
and whole-repository compatibility must be established by CI on the
published head. No additional Lean proof or new field-fidelity result is
claimed.
