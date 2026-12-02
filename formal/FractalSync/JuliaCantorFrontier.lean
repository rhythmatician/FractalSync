import FractalSync.JuliaMotionDifferential
import FractalSync.JuliaCantorEnclosure
import Mathlib.Analysis.Complex.Liouville

/-!
# Empty interior from actual quadratic expansion

Cauchy's derivative estimate prevents a uniformly bounded family of polynomial
iterates from having derivatives that diverge at an interior point. This gives
the analytic step identifying the bounded-orbit set with its frontier on the
explicit expanding parameter rectangle.
-/

namespace FractalSync.JuliaCantorFrontier

open Set Filter Topology
open FractalSync.QuadraticJuliaSet
open FractalSync.ExteriorRulerBounds (orbitTail)
open FractalSync.JuliaMotionSeries (orbitDerivative)
open FractalSync.JuliaMotionDifferential (hasDerivAt_orbitTail)
open FractalSync.JuliaCantorRectangle

/-- Actual spatial derivative growth excludes an interior point whenever all
bounded orbits share a uniform spatial bound. -/
theorem not_mem_interior_of_derivative_growth {c z : ℂ}
    (horbit : ∀ w ∈ filledJulia c, ∀ n, ‖orbitTail c w n‖ ≤ 2)
    (hgrowth : Tendsto (fun n => ‖orbitDerivative c z n‖) atTop atTop) :
    z ∉ interior (filledJulia c) := by
  intro hz
  obtain ⟨R, hR, hball⟩ := Metric.nhds_basis_closedBall.mem_iff.mp
    (mem_interior_iff_mem_nhds.mp hz)
  have hderiv (n : ℕ) : ‖orbitDerivative c z n‖ ≤ 2 / R := by
    simpa only [(hasDerivAt_orbitTail c z n).deriv] using
      Complex.norm_deriv_le_of_forall_mem_sphere_norm_le hR
        (show Differentiable ℂ (fun w => orbitTail c w n) from
          fun w => (hasDerivAt_orbitTail c w n).differentiableAt).diffContOnCl
        (fun w hw => horbit w (hball (Metric.sphere_subset_closedBall hw)) n)
  obtain ⟨n, hn⟩ := (hgrowth.eventually_gt_atTop (2 / R)).exists
  exact (not_lt_of_ge (hderiv n)) hn

/-- Every derivative product on the actual filled set expands uniformly. -/
theorem orbitDerivative_expansion {c z : ℂ} (hc : c ∈ parameterPatch)
    (hz : z ∈ filledJulia c) (n : ℕ) :
    (4 / 3 : ℝ) ^ n ≤ ‖orbitDerivative c z n‖ := by
  simpa only [show (2 : ℝ) * (2 / 3) = 4 / 3 by norm_num] using
    FractalSync.JuliaMotionSeries.orbitDerivative_norm_lower
      (by norm_num : (0 : ℝ) ≤ 2 / 3)
      (fun k => norm_lower_of_mem_filledJulia hc (orbitTail_mem_filledJulia hz k)) n

/-- The certified filled Julia set has empty interior. -/
theorem interior_filledJulia_eq_empty {c : ℂ} (hc : c ∈ parameterPatch) :
    interior (filledJulia c) = ∅ := by
  refine Set.eq_empty_iff_forall_notMem.mpr fun z hz => ?_
  refine not_mem_interior_of_derivative_growth
    (fun w hw n => norm_le_two_of_mem_filledJulia (norm_parameter_lt_two hc).le
      (orbitTail_mem_filledJulia hw n)) ?_ hz
  exact tendsto_atTop_mono (orbitDerivative_expansion hc (interior_subset hz))
    (tendsto_pow_atTop_atTop_of_one_lt (by norm_num : (1 : ℝ) < 4 / 3))

/-- On this patch, the bounded-orbit set is exactly its topological frontier. -/
theorem julia_eq_filledJulia {c : ℂ} (hc : c ∈ parameterPatch) :
    julia c = filledJulia c := by
  rw [julia, frontier, (isClosed_filledJulia (norm_parameter_lt_two hc).le).closure_eq,
    interior_filledJulia_eq_empty hc, diff_empty]

end FractalSync.JuliaCantorFrontier
