# Native sensitivity-metric planning (experimental)

> Historical v5 integration report. Native v6 now adopts this geometry by
> default and adds time-varying Shore permeability to the shared Scale/Twist
> path. See [the current native workflow](../project-format.md#sensitivity-choreography-and-shore-permeability).

Refs #342, #308, #320, merged #351. The native project's CompiledProject
remains the only execution authority. This is an opt-in planning metric, not a
new force engine, a new trajectory format, a signed-distance provider, or a
global optimizer.

## Selection

In a native v5 project, add the following object to the existing geometry
object of instrument.scale_twist_path (or retained instrument.c_path):

```json
"sensitivity_metric": {
  "provider_version": "experimental-quartic-response-field/1;conformal",
  "epsilon": 0.5,
  "policy": "operational_continuation"
}
```

Build the native host with `--features experimental-sensitivity-atlas`.
Feature-disabled builds refuse this field even on constant paths. Missing
field retains old behavior and serialization. Legacy project migrations
refuse the new field. The old provider, raster SHA and configuration remain
pinned project dependencies; they do not supply the sensitivity metric.
The new floor is fixed for the compiled path, distinct from the raster
epsilon. There is no automatic fallback or atlas mode. Atlas evidence
certifies selected exterior value envelopes only; the operational mode makes
no maximum-Julia sensitivity or derivative-fidelity claim.

Existing native authoring domain |c| < 2 is retained, intersected with
Re(c) < 0. This is narrower than the analytic provider domain. Existing
Scale/Twist and modulation chart guards remain in force. Node and handle
queries refuse unsupported points, and the compiled dense position hulls
must remain in the open left half-plane. This domain screen is not a
certificate of floating-point evaluation error or derivative fidelity.
Switching metrics on existing coupled non-rest handles may require a
deliberate handle edit/reprojection; no silent repair is performed.

## One connection, one clock

For G = exp(2h) I, the Cartesian connection is

    Gamma^i_jk = delta^i_j h_k + delta^i_k h_j - delta_jk h_i
    (D_v Gamma)^i_jk = delta^i_j (Hh v)_k
                     + delta^i_k (Hh v)_j - delta_jk (Hh v)_i.

The existing geodesic/log/exp, parallel transport, Riemannian polynomial,
and control-polygon solvers consume that connection. The second expression
replaces the raster-specific directional finite-difference stencil only
when the sensitivity metric is selected. Shared endpoint Cartesian jets,
the existing Hermite dense output, and the native clock are retained.

The geodesic equation is c'' = |c'|^2 grad(h) - 2 (grad(h) dot c') c'.
With affine parameter s, G(c',c') is constant. The stopped path already
uses a septic progress law S on a normalized interval t/T; intrinsic
speed is therefore L S'(t/T)/T and Cartesian speed is
exp(-h(c)) L S'(t/T)/T. High gain reduces local Cartesian motion at the
same intrinsic speed, without changing the exact arrival. In the
Riemannian polynomial the parallel frame E satisfies E^T G E = G(start)
and c' = E P. Hence intrinsic speed is the norm of P under G(start);
changing h changes how the prescribed covariant jets and control polygon
develop into c coordinates. The version-3 cubic clock is still authoritative,
so free handles do not assert constant intrinsic speed or impose a second
arc-length warp. Score-quarter-note conversion retains its existing
tempo-discontinuity checks. Audio drive after the authored path remains
separate; no fidelity or speed bound is claimed for the modulated path.

Independent scalar quadrature using Z=4q/(1/d-1)^2,
d=sqrt(1-4c), p=(1+d)/2, q=-(c+2)p/(p+1), gives for epsilon=0.5,
from -1.85 to -1.65: length 0.16176461026603825, half-length point
-1.7606298144710595. The Euclidean midpoint is -1.75. CI tests the
compiled path against these values, tests off-axis bending, tests floor
change/cache invalidation, and exercises actual native Scale/Twist
project evaluation at fractional score-quarter-note times, a stopped score
path across a hard tempo change, and the analytic connection derivative
against centered finite differences. The native project JSON requires
explicit selection; no editor selector is included in this slice.

The existing convergence screens remain numerical, not proof of shortest
paths, unique geodesics, C3 rendered-image regularity, or perceptual
uniformity. No Physics, replay, recorded score, renderer, or canonical
golden semantics are changed. Native compilation/test execution is
pending CI; the development environment could not clone the repository
or run Cargo.
