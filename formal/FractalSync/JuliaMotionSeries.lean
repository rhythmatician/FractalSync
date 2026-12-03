import FractalSync.ExteriorRulerBounds
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Normed.Group.InfiniteSum
import Mathlib.Topology.Algebra.InfiniteSum.NatInt

/-!
# Quadratic infinitesimal motion from inverse orbit derivatives

These are conditional analytic contracts for the literal quadratic orbit.
Expansion and a bounded solution of the differentiated conjugacy equation
imply the convergent inverse-derivative series, with an explicit truncation
error. This module does not construct a Julia set or a holomorphic motion,
and does not certify expansion or point sampling for a numerical provider.
-/

namespace FractalSync.JuliaMotionSeries

open Filter Topology
open FractalSync.ExteriorRulerBounds (orbitTail)

noncomputable section

/-- Product of the actual spatial quadratic derivatives along the first `n` steps. -/
def orbitDerivative (c z : ℂ) (n : ℕ) : ℂ :=
  ∏ j ∈ Finset.range n, 2 * orbitTail c z j

/-- The `n`th term starts with the inverse derivative of the first iterate. -/
def motionTerm (c z : ℂ) (n : ℕ) : ℂ := -(orbitDerivative c z (n + 1))⁻¹

theorem inverse_orbit_norm_bound {c z : ℂ} {C Λ : ℝ} (hC : 0 < C) (hΛ : 1 < Λ)
    (hexpand : ∀ n, C * Λ ^ n ≤ ‖orbitDerivative c z n‖) (n : ℕ) :
    ‖(orbitDerivative c z n)⁻¹‖ ≤ (C * Λ ^ n)⁻¹ := by
  simpa only [norm_inv, one_div] using
    one_div_le_one_div_of_le (mul_pos hC (pow_pos (zero_lt_one.trans hΛ) n)) (hexpand n)

theorem inverse_expansion_hasSum {C Λ : ℝ} (hC : 0 < C) (hΛ : 1 < Λ) (N : ℕ) :
    HasSum (fun n : ℕ => (C * Λ ^ (n + N + 1))⁻¹)
      (C * Λ ^ N * (Λ - 1))⁻¹ := by
  convert (hasSum_geometric_of_lt_one (inv_nonneg.mpr (zero_lt_one.trans hΛ).le)
    ((inv_lt_one₀ (zero_lt_one.trans hΛ)).mpr hΛ)).mul_left
      ((C * Λ ^ (N + 1))⁻¹) using 1
  · simp [pow_add, mul_inv_rev, inv_pow, mul_assoc, mul_comm]
  · field_simp [hC.ne', (zero_lt_one.trans hΛ).ne', pow_succ]
    rw [pow_succ]

theorem motion_summable {c z : ℂ} {C Λ : ℝ} (hC : 0 < C) (hΛ : 1 < Λ)
    (hexpand : ∀ n, C * Λ ^ n ≤ ‖orbitDerivative c z n‖) :
    Summable (motionTerm c z) := by
  refine (inverse_expansion_hasSum hC hΛ 0).summable.of_norm_bounded (fun n => ?_)
  simpa only [motionTerm, norm_neg, Nat.add_zero] using
    inverse_orbit_norm_bound hC hΛ hexpand (n + 1)

/-- The actual infinite tail after `N` terms has a certified geometric bound. -/
theorem motion_tail_bound {c z : ℂ} {C Λ : ℝ} (hC : 0 < C) (hΛ : 1 < Λ)
    (hexpand : ∀ n, C * Λ ^ n ≤ ‖orbitDerivative c z n‖) (N : ℕ) :
    ‖∑' n, motionTerm c z (n + N)‖ ≤ 1 / (C * Λ ^ N * (Λ - 1)) := by
  rw [one_div]
  refine tsum_of_norm_bounded (inverse_expansion_hasSum hC hΛ N) (fun n => ?_)
  simpa only [motionTerm, norm_neg] using
    inverse_orbit_norm_bound hC hΛ hexpand (n + N + 1)

theorem finite_motion_identity {c z : ℂ} (v : ℕ → ℂ)
    (hne : ∀ n, orbitDerivative c z n ≠ 0)
    (hrec : ∀ n, v (n + 1) = 1 + 2 * orbitTail c z n * v n) (N : ℕ) :
    v 0 = v N / orbitDerivative c z N + ∑ n ∈ Finset.range N, motionTerm c z n := by
  induction N with
  | zero => simp [orbitDerivative]
  | succ n ih =>
    rw [Finset.sum_range_succ, hrec n, ih]
    simp only [motionTerm]
    field_simp [hne]
    rw [show orbitDerivative c z (n + 1) =
      orbitDerivative c z n * (2 * orbitTail c z n) from Finset.prod_range_succ _ _]
    ring

theorem motion_remainder_tendsto_zero {c z : ℂ} (v : ℕ → ℂ) {C Λ B : ℝ}
    (hC : 0 < C) (hΛ : 1 < Λ)
    (hexpand : ∀ n, C * Λ ^ n ≤ ‖orbitDerivative c z n‖)
    (hbound : ∀ n, ‖v n‖ ≤ B) :
    Tendsto (fun n => v n / orbitDerivative c z n) atTop (𝓝 0) := by
  have hΛ0 : 0 < Λ := zero_lt_one.trans hΛ
  have hnorm (n : ℕ) : ‖v n / orbitDerivative c z n‖ ≤ B / (C * Λ ^ n) := by
    rw [norm_div]
    exact (div_le_div_of_nonneg_left (norm_nonneg _) (mul_pos hC (pow_pos hΛ0 n))
      (hexpand n)).trans (div_le_div_of_nonneg_right (hbound n)
        (mul_nonneg hC.le (pow_nonneg hΛ0.le n)))
  apply squeeze_zero_norm hnorm
  simpa [div_eq_mul_inv, mul_inv_rev, inv_pow, mul_assoc, mul_left_comm, mul_comm] using
    (tendsto_pow_atTop_nhds_zero_of_lt_one (inv_nonneg.mpr hΛ0.le)
      ((inv_lt_one₀ hΛ0).mpr hΛ)).const_mul (B / C)

/-- A bounded infinitesimal conjugacy is the actual convergent inverse-derivative series. -/
theorem motion_eq_tsum {c z : ℂ} (v : ℕ → ℂ) {C Λ B : ℝ}
    (hC : 0 < C) (hΛ : 1 < Λ)
    (hexpand : ∀ n, C * Λ ^ n ≤ ‖orbitDerivative c z n‖)
    (hrec : ∀ n, v (n + 1) = 1 + 2 * orbitTail c z n * v n)
    (hbound : ∀ n, ‖v n‖ ≤ B) :
    v 0 = ∑' n, motionTerm c z n := by
  have hsum := (motion_summable hC hΛ hexpand).hasSum.tendsto_sum_nat
  have hne (n : ℕ) : orbitDerivative c z n ≠ 0 :=
    norm_pos_iff.mp ((mul_pos hC (pow_pos (lt_trans zero_lt_one hΛ) n)).trans_le (hexpand n))
  have hlim := (tendsto_const_nhds (x := v 0)).sub
    (motion_remainder_tendsto_zero v hC hΛ hexpand hbound)
  have heq (n : ℕ) : v 0 - v n / orbitDerivative c z n =
      ∑ i ∈ Finset.range n, motionTerm c z i :=
    sub_eq_iff_eq_add.mpr ((finite_motion_identity v hne hrec n).trans (add_comm _ _))
  exact tendsto_nhds_unique (by simpa only [heq, sub_zero] using hlim) hsum

/-- Geometric truncation error for the bounded solution itself. -/
theorem motion_truncation_bound {c z : ℂ} (v : ℕ → ℂ) {C Λ B : ℝ}
    (hC : 0 < C) (hΛ : 1 < Λ)
    (hexpand : ∀ n, C * Λ ^ n ≤ ‖orbitDerivative c z n‖)
    (hrec : ∀ n, v (n + 1) = 1 + 2 * orbitTail c z n * v n)
    (hbound : ∀ n, ‖v n‖ ≤ B) (N : ℕ) :
    ‖v 0 - ∑ n ∈ Finset.range N, motionTerm c z n‖ ≤
      1 / (C * Λ ^ N * (Λ - 1)) := by
  rw [motion_eq_tsum v hC hΛ hexpand hrec hbound]
  rw [← (motion_summable hC hΛ hexpand).sum_add_tsum_nat_add N, add_sub_cancel_left]
  exact motion_tail_bound hC hΛ hexpand N

/-- A uniform lower bound on the actual orbit radii gives exponential
expansion of the derivative product. -/
theorem orbitDerivative_norm_lower {c z : ℂ} {r : ℝ} (hr : 0 ≤ r)
    (horbit : ∀ n, r ≤ ‖orbitTail c z n‖) (N : ℕ) :
    (2 * r) ^ N ≤ ‖orbitDerivative c z N‖ := by
  induction N with
  | zero => simp [orbitDerivative]
  | succ n ih =>
    rw [pow_succ, orbitDerivative, Finset.prod_range_succ, norm_mul]
    apply mul_le_mul ih _ (mul_nonneg (by norm_num) hr) (norm_nonneg _)
    simpa [norm_mul] using
      mul_le_mul_of_nonneg_left (horbit n) (by norm_num : (0 : ℝ) ≤ 2)

/-- The actual orbit lower bound supplies the sharp geometric response
majorant for a bounded solution of the quadratic infinitesimal recurrence. -/
theorem motion_norm_le_of_orbit_lower {c z : ℂ} {r B : ℝ} (v : ℕ → ℂ)
    (hr : 1 / 2 < r) (horbit : ∀ n, r ≤ ‖orbitTail c z n‖)
    (hrec : ∀ n, v (n + 1) = 1 + 2 * orbitTail c z n * v n)
    (hbound : ∀ n, ‖v n‖ ≤ B) :
    ‖v 0‖ ≤ 1 / (2 * r - 1) := by
  have hexpand : ∀ n, 1 * (2 * r) ^ n ≤ ‖orbitDerivative c z n‖ :=
    fun n => by simpa only [one_mul] using
      orbitDerivative_norm_lower (by linarith : 0 ≤ r) horbit n
  simpa using motion_truncation_bound v (by norm_num : (0 : ℝ) < 1)
    (by linarith : 1 < 2 * r) hexpand hrec hbound 0

end

end FractalSync.JuliaMotionSeries
