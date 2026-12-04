# 0005: Continuous trajectory execution for the visual instrument

Status: Accepted architecture direction, 2026-12-02, authorized by the repository
owner. Consumer migration is in progress.

Related: [#308](https://github.com/rhythmatician/FractalSync/issues/308),
[#320](https://github.com/rhythmatician/FractalSync/issues/320),
[#342](https://github.com/rhythmatician/FractalSync/issues/342),
[ADR 0001](0001-rust-first-parity.md),
[Domain Contract](../DOMAIN_CONTRACT.md).

## Problem

Force-based motion originally supplied smoothness, persistence, and hands-off
behavior. Authored choreography now specifies trajectories directly, and the
accepted regularity requirement is C³ continuity of the executed output. Requiring
every trajectory to pass through thrust, gravity, friction, and energy accounting
adds a second motion model without establishing the desired continuity.

The existing implementations do not already meet that contract. The direct
steering helper preserves position and velocity at a retarget. Its rounded cubic
routes and sampled arc-length clock do not establish C³ temporal motion.
Spatial B-splines in the operational geometry provider describe a field; they
are not temporal motion splines. A sequence of smooth-looking rendered samples
does not define the interpolation between samples.

## Decision

Rust-owned continuous trajectory execution is the primary architecture for new
visual-instrument motion. A trajectory specifies actual values as a function of
time. The executor evaluates that function and preserves its required derivative
state when a causal command changes the future trajectory.

The Map Surface retains its geometric role. Its metric can measure movement cost,
guide route selection, or pace a trajectory. Signed Shore semantics still
distinguish connected and disconnected Julia regimes where that distinction is
useful. Neither a metric nor a regularization floor requires a force integrator.

Thrust, gravity, friction, mechanical energy ledgers, and the gamified cockpit are
not prerequisites for the new instrument. Existing force consumers remain
supported under their old versions while they migrate. Geometry and mechanical
integration currently coexist in some modules; this decision does not authorize
deleting useful geometry with its old consumer. The Manual Flight log bowl is
part of that legacy execution profile, not an obsolete secant-wall assumption.

## Executed-motion contract

For the complex Julia parameter, execution state contains the Cartesian jet

$$
J(t)=\bigl(c(t),\dot c(t),\ddot c(t),c^{(3)}(t)\bigr).
$$

At a join or retarget, the incoming and outgoing values of all four components
agree. A future target is not a replacement for the current executed state.
Initialization and offline seeking create a new execution context; they are not
continuity-preserving live commands.

The first kernel uses degree-seven polynomial segments to match position,
velocity, acceleration, and jerk at both endpoints. Analytic evaluation supplies
the values and derivatives between observations. A terminal constant hold is
valid only when its terminal velocity, acceleration, and jerk are zero. The
immutable score evaluator and the causal live executor share this kernel.

The causal executor only changes unexecuted motion. It rejects invalid inputs and
time reversal without partially replacing its current plan. Live rest-target
commands match the current jet and arrive at the requested position with zero
velocity, acceleration, and jerk. The finite-precision implementation validates
its representable segment and clock; tests support the implementation. This ADR
does not claim a new Lean theorem or an interval-certified rounding-error bound.

Continuity and derivative magnitude are distinct. The contract does not introduce
an arbitrary universal jerk threshold. A planner can add justified limits for a
particular gesture, device, or presentation, provided its handling preserves the
executed continuity. Clamping an evaluated curve after the fact can violate that
requirement.

There is no universal `|c| < 2` execution domain. Geometry providers and coordinate
charts must report their own validity domains. A finite Cartesian trajectory may
extend beyond them, including the approved rehearsal's `c = -10` destination.
Absence of a valid local metric estimate is not permission to claim sensitivity
certification there.

## Composition, authoring, and geometry

For a geometric path and progress clock, $c(t)=\gamma(s(t))$, the third time
derivative is

$$
c^{(3)}(t)=\gamma'''(s)\dot s^3
  +3\gamma''(s)\dot s\ddot s+\gamma'(s)s^{(3)}.
$$

Clock changes and modulation therefore belong to the executed-motion contract.
Adding raw audio modulation after a C³ base curve does not establish C³ output.
The same requirement extends to continuous camera, zoom, rotation, color, and
other presentation controls under #308. This first seed-path implementation does
not certify those consumers.

Scale and Twist remain useful authoring coordinates for one shared intrinsic
path. Independent Euclidean lane splines are not the definition of that path.
The initial Cartesian kernel provides the execution primitive; it does not claim
to implement the future intrinsic planner, geodesic optimization, or a particular
metric pacing policy.

The effect of a modulated regularization floor depends on the metric's role:

| Metric use | Effect of changing the floor |
| --- | --- |
| Score a fixed trajectory | Changes its measured cost. |
| Choose progress timing | Can change the future execution clock. |
| Choose a future route | Can change future segments. |

The latter two uses must preserve the executed jet when replanning. The
metric-only work terms of a particular time-dependent Lagrangian are not a
universal obligation of kinematic execution. A planner that deliberately selects
that same variational model must state the resulting mechanics explicitly.

The quartic sensitivity extension remains a useful smooth field candidate.
Its regularity and separately certified fidelity domains remain meaningful
regardless of which consumer uses it. A nonsmooth cost formula alone does not
prevent an independently constructed trajectory from being C³; the planner's
own derivative requirements determine which field regularity it needs.

## Initial implementation and compatibility

The initial `trajectory/1` slice contains:

- A versioned two-dimensional Cartesian jet and shared analytic segment kernel.
- An immutable score with continuous joins and stationary endpoint holds.
- A causal executor with derivative-preserving rest-target retargeting.
- Thin Rust-owned WASM and Python interfaces.
- An explicit continuous seed-path audition in the existing Lateralus rehearsal.

The default approved recorded replay remains unchanged. Selecting the audition
creates a separate comparison; it does not overwrite the approved bake or
retroactively assert C³ behavior of historical samples. The executor does not
change the pending choreography editor schema or reinterpret existing automation
routes. Those consumers can adopt the shared contract explicitly.

Legacy `OrbitController::step`, force controls, model metadata, and their golden
vectors retain their existing semantics. The new trajectory version is separate
from `CONTROLLER_VERSION`; old model outputs must not silently become trajectory
commands. All deterministic execution and state semantics belong in Rust under
ADR 0001. Bindings transport inputs and outputs without independently implementing
interpolation, retargeting, or clock rules.

## Remaining migration

Live Patchbay, Manual Flight, new choreography editor execution, audio modulation,
and continuous presentation controls still require consumer-specific adoption and
validation. Their continued existence does not make force simulation mandatory
for the new architecture. Retire ordinary force controls and cockpit surfaces as
their active consumers migrate; retain historical proofs and reproducible replay.

Evaluation should compare the executed trajectory and rendered Julia morphology,
including intentional Shore crossings, timing, retargets, and far-exterior
phrases. Matching thrust or mechanical energy budgets is not a required comparison
for the direct executor. Perceptual quality and sensitivity conditioning remain
questions for rendered evidence, even when trajectory continuity is established.

### Reconciliation with the merged choreography editor

The continuous seed audition is served at `/trajectory-rehearsal`, derived from the current `/rehearsal` page by the server after its presentation adapters. The captured `rehearsal.html`, evidence-byte manifest, approved score, and default editor iframe remain unchanged. On the derived page an active seed path overrides only the seed; restoring it returns to the current base (recorded score or accepted same-origin editor preview). The editor's existing automation contract is not replaced by this audition.
