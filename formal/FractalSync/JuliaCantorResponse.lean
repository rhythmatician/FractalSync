import FractalSync.JuliaCantorHolomorphic
import FractalSync.JuliaMotionSeries

/-!
# The actual Cantor-motion derivative equals the inverse-orbit series

The holomorphic address construction supplies the response itself. Its bounded
derivatives and the certified orbit expansion discharge all response-series
hypotheses on the open parameter rectangle.
-/

namespace FractalSync.JuliaCantorResponse

open Filter Topology
open FractalSync.JuliaCantorRectangle
open FractalSync.JuliaCantorCoding
open FractalSync.JuliaCantorHolomorphic
open FractalSync.QuadraticJuliaSet
open FractalSync.ExteriorRulerBounds (orbitTail)
open FractalSync.JuliaMotionSeries

theorem addressPoint_tail {c : ℂ} (hc : c ∈ parameterPatch)
    (ω : ℕ → Bool) (n : ℕ) :
    addressPoint c (fun j => ω (j + n)) = orbitTail c (addressPoint c ω) n := by
  rw [addressPoint_eq hc, orbitTail_eq_iterate, iterate_addressPoint hc]
  simpa only [Nat.zero_add] using congrArg Subtype.val
    ((branchSystem c hc).orbit_shift ω n 0)

theorem response_orbit_recurrence {c : ℂ} (hc : c ∈ parameterInterior)
    (ω : ℕ → Bool) (n : ℕ) :
    response c (fun j => ω (j + (n + 1))) =
      1 + 2 * orbitTail c (addressPoint c ω) n * response c (fun j => ω (j + n)) := by
  simpa only [Nat.add_assoc, Nat.add_comm 1 n,
    addressPoint_tail (parameterInterior_subset hc)] using
      response_recurrence hc (fun j => ω (j + n))

theorem orbitDerivative_expansion {c : ℂ} (hc : c ∈ parameterPatch)
    (ω : ℕ → Bool) (n : ℕ) :
    (4 / 3 : ℝ) ^ n ≤ ‖orbitDerivative c (addressPoint c ω) n‖ := by
  simpa only [show 2 * (2 / 3 : ℝ) = 4 / 3 by norm_num] using
    orbitDerivative_norm_lower (by norm_num : (0 : ℝ) ≤ 2 / 3)
      (fun j => norm_lower_of_mem_filledJulia hc
        (orbitTail_mem_filledJulia (addressPoint_mem_filledJulia hc ω) j)) n

/-- The inverse-orbit series is the derivative of the constructed motion,
without an assumed motion or response field. -/
theorem response_eq_tsum {c : ℂ} (hc : c ∈ parameterInterior) (ω : ℕ → Bool) :
    response c ω = ∑' n, motionTerm c (addressPoint c ω) n := by
  have h := motion_eq_tsum (c := c) (z := addressPoint c ω)
    (fun n => response c (fun j => ω (j + n))) (C := 1) (Λ := 4 / 3) (B := 3)
    (by norm_num) (by norm_num)
    (fun n => by simpa only [one_mul] using
      orbitDerivative_expansion (parameterInterior_subset hc) ω n)
    (response_orbit_recurrence hc ω)
    (fun n => norm_deriv_addressPoint_le hc (fun j => ω (j + n)))
  simpa only [Nat.add_zero] using h

theorem response_truncation_bound {c : ℂ} (hc : c ∈ parameterInterior)
    (ω : ℕ → Bool) (N : ℕ) :
    ‖response c ω - ∑ n ∈ Finset.range N, motionTerm c (addressPoint c ω) n‖ ≤
      3 * (3 / 4 : ℝ) ^ N := by
  have h := motion_truncation_bound (c := c) (z := addressPoint c ω)
    (fun n => response c (fun j => ω (j + n))) (C := 1) (Λ := 4 / 3) (B := 3)
    (by norm_num) (by norm_num)
    (fun n => by simpa only [one_mul] using
      orbitDerivative_expansion (parameterInterior_subset hc) ω n)
    (response_orbit_recurrence hc ω)
    (fun n => norm_deriv_addressPoint_le hc (fun j => ω (j + n))) N
  convert h using 1
  norm_num [div_eq_mul_inv, mul_inv_rev, ← inv_pow]

/-- A positive ruler derived from the certified expansion of the actual orbits. -/
noncomputable def radialRuler (c : ℂ) : ℝ := 2 * Real.sqrt (c.re - 1) - 1

theorem radialRuler_pos {c : ℂ} (hc : c ∈ parameterPatch) : 0 < radialRuler c := by
  have h := half_lt_sqrt_re_sub_one hc
  linarith [show radialRuler c = 2 * Real.sqrt (c.re - 1) - 1 from rfl]

/-- A varying response envelope supplied by the actual quadratic expansion. -/
theorem response_norm_le_radialRuler {c : ℂ} (hc : c ∈ parameterInterior)
    (ω : ℕ → Bool) : ‖response c ω‖ ≤ 1 / radialRuler c := by
  have h := motion_norm_le_of_orbit_lower (c := c) (z := addressPoint c ω)
    (B := 3) (fun n => response c (fun j => ω (j + n)))
    (half_lt_sqrt_re_sub_one (parameterInterior_subset hc))
    (fun n => sqrt_re_sub_one_le_norm (parameterInterior_subset hc)
      (orbitTail_mem_filledJulia
        (addressPoint_mem_filledJulia (parameterInterior_subset hc) ω) n))
    (response_orbit_recurrence hc ω)
    (fun n => norm_deriv_addressPoint_le hc (fun j => ω (j + n)))
  simpa only [radialRuler, Nat.add_zero] using h

end FractalSync.JuliaCantorResponse
