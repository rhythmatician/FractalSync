import FractalSync.JuliaMotionSeries
import FractalSync.QuadraticJuliaSet
import Mathlib.Analysis.Calculus.Deriv.Add

/-!
# Actual derivatives underlying quadratic infinitesimal motion

The orbit product is the spatial complex derivative of the literal quadratic
iterate. A locally valid, differentiable quadratic conjugacy has the response
recurrence used by the inverse-orbit series. Existence of such a conjugacy and
boundedness of its derivative remain separate analytic hypotheses.
-/

namespace FractalSync.JuliaMotionDifferential

open Filter Topology
open FractalSync.ExteriorRulerBounds (orbitTail)
open FractalSync.JuliaMotionSeries (orbitDerivative)
open FractalSync.QuadraticJuliaSet (quadratic)

/-- The product in the response series is the actual spatial derivative. -/
theorem hasDerivAt_orbitTail (c z : ℂ) (n : ℕ) :
    HasDerivAt (fun w => orbitTail c w n) (orbitDerivative c z n) z := by
  induction n with
  | zero => simpa [orbitTail, orbitDerivative] using hasDerivAt_id z
  | succ n ih =>
    simpa [orbitTail, orbitDerivative, Finset.prod_range_succ, mul_assoc, mul_comm,
      mul_left_comm] using (ih.pow 2).add_const c

/-- Differentiating the local quadratic relation includes both spatial motion
and the direct derivative of the parameter term. -/
theorem quadratic_parameter_response {p q : ℂ → ℂ} {c v w : ℂ}
    (hp : HasDerivAt p v c) (hq : HasDerivAt q w c)
    (hrel : q =ᶠ[𝓝 c] fun a => (p a) ^ 2 + a) :
    w = 2 * p c * v + 1 := by
  have hpoly := (hp.pow 2).add (hasDerivAt_id c)
  simpa using hq.unique (hpoly.congr_of_eventuallyEq hrel)

/-- A normalized local conjugacy yields the physical-point response equation.
The equality is required near the parameter, rather than only at its center. -/
theorem conjugacy_response {H : ℂ → ℂ → ℂ} {V : ℂ → ℂ} {c z : ℂ}
    (hbase : H c z = z)
    (hz : HasDerivAt (fun a => H a z) (V z) c)
    (hfz : HasDerivAt (fun a => H a (quadratic c z)) (V (quadratic c z)) c)
    (hconj : (fun a => H a (quadratic c z)) =ᶠ[𝓝 c]
      fun a => quadratic a (H a z)) :
    V (quadratic c z) = 1 + 2 * z * V z := by
  have h := quadratic_parameter_response hz hfz hconj
  simpa only [hbase, add_comm] using h

/-- Actual parameter derivatives along a normalized orbit conjugacy satisfy
the exact recurrence required by `motion_eq_tsum`. -/
theorem orbit_conjugacy_response {H : ℂ → ℂ → ℂ} {v : ℕ → ℂ} {c z : ℂ}
    (hbase : ∀ n, H c (orbitTail c z n) = orbitTail c z n)
    (hderiv : ∀ n, HasDerivAt (fun a => H a (orbitTail c z n)) (v n) c)
    (hconj : ∀ n, (fun a => H a (orbitTail c z (n + 1))) =ᶠ[𝓝 c]
      fun a => quadratic a (H a (orbitTail c z n))) (n : ℕ) :
    v (n + 1) = 1 + 2 * orbitTail c z n * v n := by
  have h := quadratic_parameter_response (hderiv n) (hderiv (n + 1)) (hconj n)
  simpa only [hbase n, add_comm] using h

end FractalSync.JuliaMotionDifferential
