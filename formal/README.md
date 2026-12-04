# Lean research contracts

For a generated declaration catalog, local search and dependency neighborhoods,
see [catalog tooling](tools/CATALOG.md). For browsable Lean documentation, see
the separate [doc-gen4 workspace](docbuild/README.md). The curated
[principal results index](../docs/research/principal-results.md) explains selected
results and their limitations.

Issue #283: the [recursive architecture and flight note](../docs/research/283-recursive-architecture.md)
maps 250 new explicit proved declarations across 28 modules to the seven
prospective 3D research directions. These include the complete binary
connectedness criterion, actual uniform-address metric derivation, recursive
motion/clearance, coherent localized deformation and bounded LOD contracts.

Issue #247: [GestureExecution.lean](FractalSync/GestureExecution.lean) checks
the actual derivative of a time-varying continuous linear map applied to a
time-varying vector, and its specialization to a parameterized curve with an
independent phase. See the [research note](../docs/research/247-gesture-execution-development.md)
for the hypotheses, conventional gauge and moving-anchor arguments, and the
unverified Physics, rendering, and perceptual questions.

This is a development-time mathematical proof package, independent of Rust
execution, Python training, the browser, and Aeneas/Charon. The generated
catalog includes declarations of all kinds and identifies Lean internal details;
its counts include helpers and attributed upstream backports.

The conventional statements, proofs, counterexamples, and originality assessment
are in [the research notes](../docs/research/README.md). Those notes contain more
mathematics than the Lean files. Check the formal declarations for the exact
machine-checked statements and hypotheses.

## Reproducible environment

| Component | Pin used for verification |
| --- | --- |
| Lean | `leanprover/lean4:v4.24.0` |
| Mathlib | `f897ebcf72cd16f89ab4577d0c826cd14afaafc7` (v4.24.0) |
| Source snapshot for the AC analysis backport | Mathlib `aad247f928b1eb7c58478742119fdd15a37f0ffd`; not a dependency-pin change |
| Transitive Lean dependencies | `lake-manifest.json` |
| Toolchain installation | Original setup: Elan 4.4.0. Julia-morphology verification: official Lean 4.24.0 Linux binary release directly. |
| Authoring guidance consulted | `leanprover/skills`, commit `7d3da0282e7b724b07620e45cf212f2e05e19334`, especially `lean-proof` and `mathlib-build` |
| Optional Lean LSP/MCP server | `lean-lsp-mcp` 0.33.0, source commit `7932203d79db213852db215835bd79c943bb99b0` |

Agents own installation and maintenance. If Elan is absent, obtain it from the
[official installer](https://github.com/leanprover/elan). Respect these pins when
reproducing the proofs; no latest-version assumption is required. From `formal/`:

```sh
elan toolchain install leanprover/lean4:v4.24.0
MATHLIB_NO_CACHE_ON_UPDATE=1 lake update
lake exe cache get
lake build --wfail
lake env lean Audit.lean
```

Mathlib's precompiled cache avoids rebuilding its dependencies from source.
For a smaller download, pass the `Mathlib.*` import roots appearing in the
project's Lean files to `lake exe cache get`. In the working environment some
downloads received HTTP 429 responses; retrying the missing files with curl's
`parallel-max = 1` and `retry-delay = 5` in a temporary `CURL_HOME/.curlrc`
completed successfully. No Mathlib source changes were required.

`lake-manifest.json` is committed so all resolved dependencies are reviewable.
The package treats warnings as errors. The GitHub workflow builds this package
and runs the same axiom audit only for changes touching `formal/` or its workflow;
it is not a training preflight requirement.

### Optional agent authoring tools

The pinned server passed the stdio smoke check. It exposed 22 tools,
reported clean diagnostics for `DistanceToSet.lean`, and accepted
`FractalSync.DistanceGraph.exists_nearest_segment` with standard axioms only.
The stdio check also passed using the transport returned by a fresh `codex mcp get`
from this checkout. On Windows the server emitted an asyncio cleanup warning
after verification and the check exited successfully. Run the smoke check
from the repository root with an isolated Python environment:

```sh
python -m pip install -r formal/tools/requirements-mcp.txt
python formal/tools/check_mcp.py
```

Use the interpreter belonging to the environment where the server is installed.
The server needs Elan's binaries on `PATH` and the Lean package built. A fresh
Codex CLI launch from the repository root loads the
[project MCP configuration](../.codex/config.toml) when the checkout is trusted.
Make `uvx` available on the client's `PATH`. Run `codex mcp get fractalsync-lean`
from the root to check recognition. Open a new project session to load the
server if the active session predates the configuration. The
[VS Code MCP template](tools/vscode-mcp.json) has a matching pinned `servers`
entry for `.vscode/mcp.json`. Proof CI and the kernel audit run independently
of the authoring server.

The official `lean-proof`, `mathlib-build` and `lean-setup` skills were
installed from the pinned `leanprover/skills` revision and verified in the
Codex skill directory. Keep the skills and proof tools on the development
side of the project.

## Theorem catalog

Generate the [declaration catalog](tools/CATALOG.md) from the checked Lean
environment for current names, statements, dependencies, and axiom sets. The
[historical inventory](HISTORICAL-INVENTORY.md) preserves the manual list at
revision `e0bee31c`; it is not a current completeness claim.

## Trust boundary and audit

`Audit.lean` imports the umbrella module and traverses the checked environment's
transitive dependencies for every declaration in a `FractalSync` module, as
well as every declaration in namespace `FractalSync`. Module provenance
includes adopted upstream namespaces and generated/private helpers.
It rejects every axiom except `propext`, `Classical.choice`, and `Quot.sound`,
the standard classical Lean/Mathlib foundations used here. It also fails if the
project root set is empty. This detects imported or indirect `sorryAx` and additional
axioms, not merely source-text placeholders. Every proof module must be imported
by `FractalSync.lean` so the audit sees it.

The traversal uses Lean's own checked-environment collector with a shared
visited set across all project roots. A negative control with an unapproved
axiom outside the namespace and an indirect project dependency was rejected.
This is the same transitive allowlist check without repeated Mathlib traversal.

The audit covers all project declarations, including theorem and lemma declarations,
definitions, and compiler-generated support declarations. No `sorry`, `admit`,
new axiom, or native-evaluation axiom is accepted. Exact real arithmetic is
distinct from IEEE 754 computation, and the formal statements do not certify
an implementation's correspondence to their definitions.

## Independent numerical checks

The scripts under `checks/` are standalone mathematical experiments.
Three use the Python standard library. The sensitivity and exterior-jet
checks use the optional libraries pinned in `checks/requirements.txt`.
The steering comparison calls the project's compiled Rust bindings.

Use the project Python environment from the repository root:

```sh
python -m pip install -r formal/checks/requirements.txt
python formal/checks/check_distance_geometry.py
python formal/checks/check_sensitivity_models.py
python formal/checks/check_normalized_distance_fields.py
python formal/checks/check_covariant_statistics.py
python formal/checks/check_exterior_ruler_jets.py
python formal/checks/check_trap_steering_budget.py
python formal/checks/check_navigation_fields.py --images tmp/navigation-185
python formal/checks/check_exterior_navigation.py
python formal/checks/check_effect_rhythm.py --out tmp/effect-rhythm --stimuli
```

Activate the repository's environment or replace `python` with its explicit
interpreter path. See the [verification record](../docs/research/verification.md),
the [exterior jet intervals](../docs/research/184-exterior-ruler-jets.md#interval-experiment),
and the [steering comparison](../docs/research/185-matched-metric-steering.md).

## Julia effect directions and route response

`JuliaEffectDirections` establishes first-order constrained response bounds in an orthonormal frame. `JuliaEffectPersistence` bounds changes to a response from covector and heading drift. `JuliaRouteRates` states composition and rate results under explicit differentiability hypotheses. These statements do not establish that rendered features can be tracked or that sampled estimates hold uniformly over a region. See `docs/research/261-262-julia-orientation.md`.
