import Mathlib.Analysis.Complex.Basic
import Mathlib.Topology.MetricSpace.Contracting
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Finite certificates for quadratic landmarks

The contraction solves `w² + d*w + e = 0` in a specified disk. It supports
both fixed points and genuine period-two points, including a nonzero residual
at a rational approximate center. No floating-point computation is trusted.
-/

namespace FractalSync.JuliaRootCertificate

open Metric Set
open scoped NNReal

noncomputable def correction (d e w : ℂ) : ℂ := -(e + w ^ 2) / d

theorem correction_fixed_iff {d e w : ℂ} (hd : d ≠ 0) :
    correction d e w = w ↔ w ^ 2 + d * w + e = 0 := by
  rw [correction, div_eq_iff hd]
  constructor <;> intro h <;> linear_combination -h

theorem correction_mapsTo {d e : ℂ} {r : ℝ}
    (hd : 0 < ‖d‖) (hbudget : ‖e‖ + r ^ 2 ≤ ‖d‖ * r) :
    MapsTo (correction d e) (closedBall 0 r) (closedBall 0 r) := by
  intro w hw
  simp only [mem_closedBall, dist_zero_right, correction, norm_div, norm_neg] at hw ⊢
  apply (div_le_iff₀ hd).mpr
  have hsq : ‖w ^ 2‖ ≤ r ^ 2 := by
    simpa only [norm_pow] using pow_le_pow_left₀ (norm_nonneg w) hw 2
  exact (norm_add_le e (w ^ 2)).trans ((add_le_add_left hsq _).trans
    (hbudget.trans_eq (mul_comm _ _)))

theorem correction_dist_le {d e x y : ℂ} {r : ℝ}
    (hx : ‖x‖ ≤ r) (hy : ‖y‖ ≤ r) :
    dist (correction d e x) (correction d e y) ≤
      (2 * r / ‖d‖) * dist x y := by
  simp only [dist_eq_norm, correction, ← sub_div]
  rw [show -(e + x ^ 2) - -(e + y ^ 2) = -(x - y) * (x + y) by ring,
    norm_div, norm_mul, norm_neg]
  have hsum : ‖x + y‖ ≤ 2 * r := (norm_add_le x y).trans (by linarith)
  exact (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hsum (norm_nonneg _))
    (norm_nonneg d)).trans_eq (by ring)

theorem correction_root_unique {d e x y : ℂ} {r : ℝ}
    (hgap : 2 * r < ‖d‖) (hx : ‖x‖ ≤ r) (hy : ‖y‖ ≤ r)
    (hxeq : x ^ 2 + d * x + e = 0) (hyeq : y ^ 2 + d * y + e = 0) : x = y := by
  have hd : 0 < ‖d‖ := by linarith [norm_nonneg x]
  have hdist := correction_dist_le (d := d) (e := e) hx hy
  rw [(correction_fixed_iff (norm_pos_iff.mp hd)).mpr hxeq,
    (correction_fixed_iff (norm_pos_iff.mp hd)).mpr hyeq] at hdist
  by_contra hne
  exact (mul_lt_of_lt_one_left (dist_pos.mpr hne) ((div_lt_one hd).mpr hgap)).not_ge hdist

/-- A complete, finite-radius existence and uniqueness certificate. -/
theorem exists_unique_correction {d e : ℂ} {r : ℝ} (hr : 0 ≤ r)
    (hgap : 2 * r < ‖d‖) (hbudget : ‖e‖ + r ^ 2 ≤ ‖d‖ * r) :
    ∃! w : ℂ, ‖w‖ ≤ r ∧ w ^ 2 + d * w + e = 0 := by
  have hd : 0 < ‖d‖ := lt_of_le_of_lt (mul_nonneg (by norm_num) hr) hgap
  have hmaps := correction_mapsTo hd hbudget
  let K : ℝ≥0 := ⟨2 * r / ‖d‖, div_nonneg (mul_nonneg (by norm_num) hr) hd.le⟩
  have hc : ContractingWith K (hmaps.restrict (correction d e) _ _) := by
    refine ⟨(div_lt_one hd).mpr hgap, LipschitzWith.of_dist_le_mul ?_⟩
    exact fun x y => correction_dist_le
      (by simpa only [mem_closedBall, dist_zero_right] using x.property)
      (by simpa only [mem_closedBall, dist_zero_right] using y.property)
  obtain ⟨w, hw, hfw, -, -⟩ := hc.exists_fixedPoint' isClosed_closedBall.isComplete hmaps
    (mem_closedBall_self hr) (edist_ne_top (0 : ℂ) (correction d e 0))
  have hweq := (correction_fixed_iff (norm_pos_iff.mp hd)).mp hfw
  exact ⟨w, ⟨by simpa using hw, hweq⟩, fun v hv =>
    correction_root_unique hgap hv.1 (by simpa using hw) hv.2 hweq⟩

theorem monic_translate (a b p w : ℂ) :
    (p + w) ^ 2 + a * (p + w) + b =
      w ^ 2 + (2 * p + a) * w + (p ^ 2 + a * p + b) := by
  ring

/-- The center may be approximate: the actual polynomial residual enters the budget. -/
theorem exists_unique_monic_root {a b p : ℂ} {r : ℝ} (hr : 0 ≤ r)
    (hgap : 2 * r < ‖2 * p + a‖)
    (hbudget : ‖p ^ 2 + a * p + b‖ + r ^ 2 ≤ ‖2 * p + a‖ * r) :
    ∃! z : ℂ, ‖z - p‖ ≤ r ∧ z ^ 2 + a * z + b = 0 := by
  obtain ⟨w, hw, hu⟩ := exists_unique_correction hr hgap hbudget
  refine ⟨p + w, ⟨by simpa using hw.1, by rw [monic_translate]; exact hw.2⟩, ?_⟩
  intro z hz
  have heq : (z - p) ^ 2 + (2 * p + a) * (z - p) +
      (p ^ 2 + a * p + b) = 0 := by
    linear_combination hz.2
  have hzw := hu (z - p) ⟨hz.1, heq⟩
  linear_combination hzw

/-- A common isolating ball gives a denominator floor for finite root motion. -/
theorem monic_secant_denominator {a p x y : ℂ} {r : ℝ}
    (hx : ‖x - p‖ ≤ r) (hy : ‖y - p‖ ≤ r) :
    ‖2 * p + a‖ - 2 * r ≤ ‖x + y + a‖ := by
  have h : ‖2 * p + a‖ ≤ ‖x + y + a‖ + ‖x - p‖ + ‖y - p‖ := by
    calc
      ‖2 * p + a‖ = ‖(x + y + a) - (x - p) - (y - p)‖ := by congr 1; ring
      _ ≤ ‖(x + y + a) - (x - p)‖ + ‖y - p‖ := norm_sub_le _ _
      _ ≤ ‖x + y + a‖ + ‖x - p‖ + ‖y - p‖ :=
        add_le_add_right (norm_sub_le _ _) _
  linarith

/-- A finite displacement bound, from polynomial equations and one isolating ball. -/
theorem monic_root_displacement {a b₁ b₂ p x y : ℂ} {r : ℝ}
    (hgap : 2 * r < ‖2 * p + a‖)
    (hx : ‖x - p‖ ≤ r) (hy : ‖y - p‖ ≤ r)
    (hxroot : x ^ 2 + a * x + b₁ = 0) (hyroot : y ^ 2 + a * y + b₂ = 0) :
    ‖x - y‖ ≤ ‖b₂ - b₁‖ / (‖2 * p + a‖ - 2 * r) := by
  have hdiff : (x - y) * (x + y + a) = b₂ - b₁ := by
    linear_combination hxroot - hyroot
  apply (le_div_iff₀ (sub_pos.mpr hgap)).mpr
  calc
    ‖x - y‖ * (‖2 * p + a‖ - 2 * r) ≤ ‖x - y‖ * ‖x + y + a‖ :=
      mul_le_mul_of_nonneg_left (monic_secant_denominator hx hy) (norm_nonneg _)
    _ = ‖b₂ - b₁‖ := by rw [← norm_mul, hdiff]

/-- The first-order root predictor has an exact, quadratic remainder. -/
theorem monic_predictor_identity {a b₁ b₂ p q : ℂ} (hd : 2 * p + a ≠ 0)
    (hp : p ^ 2 + a * p + b₁ = 0) (hq : q ^ 2 + a * q + b₂ = 0) :
    q - (p - (b₂ - b₁) / (2 * p + a)) = -(q - p) ^ 2 / (2 * p + a) := by
  apply (eq_div_iff hd).mpr
  rw [sub_mul, sub_mul, div_mul_cancel₀ _ hd]
  linear_combination hq - hp

theorem monic_predictor_error {a b₁ b₂ p q : ℂ} (hd : 2 * p + a ≠ 0)
    (hp : p ^ 2 + a * p + b₁ = 0) (hq : q ^ 2 + a * q + b₂ = 0) :
    ‖q - (p - (b₂ - b₁) / (2 * p + a))‖ = ‖q - p‖ ^ 2 / ‖2 * p + a‖ := by
  rw [monic_predictor_identity hd hp hq, norm_div, norm_neg, norm_pow]

end FractalSync.JuliaRootCertificate
