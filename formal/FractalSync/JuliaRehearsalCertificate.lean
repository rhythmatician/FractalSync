import FractalSync.JuliaRootCertificate
import FractalSync.PeriodTwoAttachment
import FractalSync.JuliaTracking

/-!
# A rational certificate for the Lateralus period-two anchor

The authored seed is interpreted as an exact rational complex number. A finite
contraction certificate isolates a root of `z² + z + c + 1`, uniformly on a
specified parameter disk. These are exact-real statements, not certificates
for floating-point square roots, a renderer, or the manually selected eyes.
-/

namespace FractalSync.JuliaRehearsalCertificate

open JuliaRootCertificate

noncomputable section

def rehearsalParameter : ℂ := ⟨-(745 / 1000 : ℝ), 113 / 1000⟩

def anchorApprox : ℂ :=
  ⟨-(7324979197513622 / 10 ^ 16 : ℝ), 2430129269991843 / 10 ^ 16⟩

theorem anchor_denominator_floor : (67 / 100 : ℝ) ≤ ‖2 * anchorApprox + 1‖ := by
  have hsq : (67 / 100 : ℝ) ^ 2 ≤ ‖2 * anchorApprox + 1‖ ^ 2 := by
    rw [Complex.sq_norm]
    norm_num [Complex.normSq_apply, anchorApprox, Complex.mul_re, Complex.mul_im]
  nlinarith [norm_nonneg (2 * anchorApprox + 1)]

theorem anchor_residual_bound :
    ‖anchorApprox ^ 2 + anchorApprox + (rehearsalParameter + 1)‖ ≤ (4 / 10 ^ 17 : ℝ) := by
  refine (Complex.norm_le_abs_re_add_abs_im _).trans ?_
  norm_num [anchorApprox, rehearsalParameter, pow_two, Complex.mul_re, Complex.mul_im]

theorem parameter_residual_bound {c : ℂ} (hc : ‖c - rehearsalParameter‖ ≤ 1 / 2000) :
    ‖anchorApprox ^ 2 + anchorApprox + (c + 1)‖ ≤ (4 / 10 ^ 17 : ℝ) + 1 / 2000 := by
  calc
    ‖anchorApprox ^ 2 + anchorApprox + (c + 1)‖ =
        ‖(anchorApprox ^ 2 + anchorApprox + (rehearsalParameter + 1)) +
          (c - rehearsalParameter)‖ := by congr 1; ring
    _ ≤ ‖anchorApprox ^ 2 + anchorApprox + (rehearsalParameter + 1)‖ +
        ‖c - rehearsalParameter‖ := norm_add_le _ _
    _ ≤ (4 / 10 ^ 17 : ℝ) + 1 / 2000 := add_le_add anchor_residual_bound hc

/-- Every parameter in the stated disk has exactly one root in the anchor disk. -/
theorem exists_unique_rehearsal_root {c : ℂ}
    (hc : ‖c - rehearsalParameter‖ ≤ 1 / 2000) :
    ∃! z : ℂ, ‖z - anchorApprox‖ ≤ 1 / 1000 ∧ z ^ 2 + z + (c + 1) = 0 := by
  have hgap : 2 * (1 / 1000 : ℝ) < ‖2 * anchorApprox + 1‖ := by
    linarith [anchor_denominator_floor]
  have hbudget : ‖anchorApprox ^ 2 + 1 * anchorApprox + (c + 1)‖ +
      (1 / 1000 : ℝ) ^ 2 ≤ ‖2 * anchorApprox + 1‖ * (1 / 1000) := by
    simp only [one_mul]
    nlinarith [parameter_residual_bound hc, anchor_denominator_floor]
  simpa only [one_mul] using exists_unique_monic_root (by norm_num) hgap hbudget

/-- The same rational center is accurate to `10⁻¹⁶` at the exact authored seed. -/
theorem exists_unique_precise_anchor :
    ∃! z : ℂ, ‖z - anchorApprox‖ ≤ 1 / 10 ^ 16 ∧
      z ^ 2 + z + (rehearsalParameter + 1) = 0 := by
  have hgap : 2 * (1 / 10 ^ 16 : ℝ) < ‖2 * anchorApprox + 1‖ := by
    linarith [anchor_denominator_floor]
  have hbudget : ‖anchorApprox ^ 2 + 1 * anchorApprox + (rehearsalParameter + 1)‖ +
      (1 / 10 ^ 16 : ℝ) ^ 2 ≤ ‖2 * anchorApprox + 1‖ * (1 / 10 ^ 16) := by
    simp only [one_mul]
    nlinarith [anchor_residual_bound, anchor_denominator_floor]
  simpa only [one_mul] using exists_unique_monic_root (by norm_num) hgap hbudget

/-- Uniform finite sensitivity for any two certified roots, not only a derivative. -/
theorem rehearsal_root_displacement {c₁ c₂ p q : ℂ}
    (hpball : ‖p - anchorApprox‖ ≤ 1 / 1000)
    (hqball : ‖q - anchorApprox‖ ≤ 1 / 1000)
    (hp : p ^ 2 + p + (c₁ + 1) = 0) (hq : q ^ 2 + q + (c₂ + 1) = 0) :
    ‖q - p‖ ≤ (3 / 2 : ℝ) * ‖c₂ - c₁‖ := by
  have hgap : 2 * (1 / 1000 : ℝ) < ‖2 * anchorApprox + 1‖ := by
    linarith [anchor_denominator_floor]
  have h := monic_root_displacement hgap hpball hqball
    (by simpa only [one_mul] using hp) (by simpa only [one_mul] using hq)
  rw [norm_sub_rev p q, add_sub_add_right_eq_sub] at h
  apply h.trans
  apply (div_le_iff₀ (sub_pos.mpr hgap)).mpr
  nlinarith [norm_nonneg (c₂ - c₁),
    mul_le_mul_of_nonneg_right anchor_denominator_floor (norm_nonneg (c₂ - c₁))]

theorem rehearsal_root_denominator {p : ℂ} (hpball : ‖p - anchorApprox‖ ≤ 1 / 1000) :
    (2 / 3 : ℝ) ≤ ‖2 * p + 1‖ := by
  have h := monic_secant_denominator (a := 1) hpball hpball
  rw [show p + p + 1 = 2 * p + 1 by ring] at h
  linarith [anchor_denominator_floor]

/-- Exact-root first-order prediction, with an explicit whole-disk remainder constant. -/
theorem rehearsal_predictor_error {c₁ c₂ p q : ℂ}
    (hpball : ‖p - anchorApprox‖ ≤ 1 / 1000)
    (hqball : ‖q - anchorApprox‖ ≤ 1 / 1000)
    (hp : p ^ 2 + p + (c₁ + 1) = 0) (hq : q ^ 2 + q + (c₂ + 1) = 0) :
    ‖q - (p - (c₂ - c₁) / (2 * p + 1))‖ ≤ (27 / 8 : ℝ) * ‖c₂ - c₁‖ ^ 2 := by
  have hden := rehearsal_root_denominator hpball
  have hd : 2 * p + 1 ≠ 0 := norm_pos_iff.mp (lt_of_lt_of_le (by norm_num) hden)
  have heq := monic_predictor_error hd
    (by simpa only [one_mul] using hp) (by simpa only [one_mul] using hq)
  simp only [add_sub_add_right_eq_sub] at heq
  rw [heq]
  have hsq := pow_le_pow_left₀ (norm_nonneg (q - p))
    (rehearsal_root_displacement hpball hqball hp hq) 2
  calc
    ‖q - p‖ ^ 2 / ‖2 * p + 1‖ ≤ ((3 / 2 : ℝ) * ‖c₂ - c₁‖) ^ 2 / (2 / 3) :=
      div_le_div₀ (sq_nonneg _) hsq (by norm_num) hden
    _ = (27 / 8 : ℝ) * ‖c₂ - c₁‖ ^ 2 := by ring

theorem rehearsal_real_lower {c : ℂ} (hc : ‖c - rehearsalParameter‖ ≤ 1 / 2000) :
    -(1491 / 2000 : ℝ) ≤ c.re := by
  have h := (Complex.re_le_norm (rehearsalParameter - c)).trans
    (by simpa only [norm_sub_rev] using hc)
  norm_num [rehearsalParameter] at h
  linarith

theorem rehearsal_not_attachment {c : ℂ} (hc : ‖c - rehearsalParameter‖ ≤ 1 / 2000) :
    c ≠ -(3 / 4 : ℂ) := by
  intro heq
  have h := rehearsal_real_lower hc
  rw [heq] at h
  norm_num at h

theorem rehearsal_multiplier_floor {c : ℂ}
    (hc : ‖c - rehearsalParameter‖ ≤ 1 / 2000) :
    (509 / 500 : ℝ) ≤ ‖PeriodTwoAttachment.multiplier c‖ := by
  have h := Complex.re_le_norm (PeriodTwoAttachment.multiplier c)
  have hre : (PeriodTwoAttachment.multiplier c).re = 4 * (c.re + 1) := by
    norm_num [PeriodTwoAttachment.multiplier, Complex.mul_re]
  rw [hre] at h
  linarith [rehearsal_real_lower hc]

theorem rehearsal_root_periodTwo {c p : ℂ}
    (hc : ‖c - rehearsalParameter‖ ≤ 1 / 2000)
    (hp : p ^ 2 + p + (c + 1) = 0) :
    PeriodTwoAttachment.quadratic c (PeriodTwoAttachment.quadratic c p) = p ∧
      PeriodTwoAttachment.quadratic c p ≠ p := by
  exact (PeriodTwoAttachment.periodTwo_iff c p).mpr
    ⟨by linear_combination hp, rehearsal_not_attachment hc⟩

theorem rehearsal_root_repelling {c p : ℂ}
    (hc : ‖c - rehearsalParameter‖ ≤ 1 / 2000)
    (hp : p ^ 2 + p + (c + 1) = 0) :
    1 < ‖(2 * PeriodTwoAttachment.quadratic c p) * (2 * p)‖ := by
  rw [PeriodTwoAttachment.cycle_multiplier c p (by linear_combination hp)]
  exact lt_of_lt_of_le (by norm_num) (rehearsal_multiplier_floor hc)

/-- The certified parameter chart. This exact-real branch is not executable GPU code. -/
abbrev ParameterDisk := {c : ℂ // ‖c - rehearsalParameter‖ ≤ 1 / 2000}

def anchor (c : ParameterDisk) : ℂ :=
  Classical.choose (exists_unique_rehearsal_root c.property).exists

theorem anchor_spec (c : ParameterDisk) :
    ‖anchor c - anchorApprox‖ ≤ 1 / 1000 ∧ (anchor c) ^ 2 + anchor c + (c.val + 1) = 0 :=
  Classical.choose_spec (exists_unique_rehearsal_root c.property).exists

def baseParameter : ParameterDisk := ⟨rehearsalParameter, by simp⟩

theorem anchor_base_accuracy : ‖anchor baseParameter - anchorApprox‖ ≤ 1 / 10 ^ 16 := by
  obtain ⟨z, hz, -⟩ := exists_unique_precise_anchor
  have hbig : ‖z - anchorApprox‖ ≤ 1 / 1000 ∧
      z ^ 2 + z + (baseParameter.val + 1) = 0 :=
    ⟨hz.1.trans (by norm_num), hz.2⟩
  have heq := (exists_unique_rehearsal_root baseParameter.property).unique hbig
    (anchor_spec baseParameter)
  simpa only [heq] using hz.1

theorem anchor_lipschitz : LipschitzWith (3 / 2) anchor := by
  apply LipschitzWith.of_dist_le_mul
  intro c₁ c₂
  simpa [Subtype.dist_eq, dist_eq_norm] using
    rehearsal_root_displacement (anchor_spec c₂).1 (anchor_spec c₁).1
      (anchor_spec c₂).2 (anchor_spec c₁).2

/-- A 1080-minimum-dimension viewport, with the renderer's zoom clamp inactive. -/
theorem rehearsal_stale_pixel_error (c₁ c₂ : ParameterDisk) (camera : ℂ)
    (zoom error step : ℝ) (hzoom : 0 ≤ zoom)
    (hcamera : ‖anchor c₁ - camera‖ ≤ error)
    (hstep : ‖c₂.val - c₁.val‖ ≤ step) :
    JuliaTracking.screenError (1080 * zoom / (27 / 10)) (anchor c₂) camera ≤
      400 * zoom * (error + (3 / 2) * step) := by
  rw [show 1080 * zoom / (27 / 10 : ℝ) = 400 * zoom by ring]
  apply JuliaTracking.stale_screen_error _ _ _ (anchor c₁) _ _
    (mul_nonneg (by norm_num) hzoom) hcamera
  exact (rehearsal_root_displacement (anchor_spec c₁).1 (anchor_spec c₂).1
    (anchor_spec c₁).2 (anchor_spec c₂).2).trans
    (mul_le_mul_of_nonneg_left hstep (by norm_num))

/-- One-sixtieth-second *staleness*, not a consequence of refresh rate alone. -/
theorem held_frame_error (c₁ c₂ : ParameterDisk) (zoom speed : ℝ) (hzoom : 0 ≤ zoom)
    (hstep : ‖c₂.val - c₁.val‖ ≤ speed / 60) :
    JuliaTracking.screenError (1080 * zoom / (27 / 10)) (anchor c₂) (anchor c₁) ≤
      10 * zoom * speed := by
  have h := rehearsal_stale_pixel_error c₁ c₂ (anchor c₁) zoom 0 (speed / 60) hzoom
    (by simp) hstep
  exact h.trans_eq (by ring)

theorem held_frame_one_pixel (c₁ c₂ : ParameterDisk) (zoom speed : ℝ) (hzoom : 0 < zoom)
    (hstep : ‖c₂.val - c₁.val‖ ≤ speed / 60) (hbudget : speed ≤ 1 / (10 * zoom)) :
    JuliaTracking.screenError (1080 * zoom / (27 / 10)) (anchor c₂) (anchor c₁) ≤ 1 := by
  apply (held_frame_error c₁ c₂ zoom speed hzoom.le hstep).trans
  simpa only [mul_comm] using (le_div_iff₀ (mul_pos (by norm_num) hzoom)).mp hbudget

theorem predictor_pixel_error (c₁ c₂ : ParameterDisk) (zoom : ℝ) (hzoom : 0 ≤ zoom) :
    JuliaTracking.screenError (1080 * zoom / (27 / 10)) (anchor c₂)
      (anchor c₁ - (c₂.val - c₁.val) / (2 * anchor c₁ + 1)) ≤
      1350 * zoom * ‖c₂.val - c₁.val‖ ^ 2 := by
  have h := mul_le_mul_of_nonneg_left
    (rehearsal_predictor_error (anchor_spec c₁).1 (anchor_spec c₂).1
      (anchor_spec c₁).2 (anchor_spec c₂).2)
    (mul_nonneg (by norm_num : (0 : ℝ) ≤ 400) hzoom)
  rw [JuliaTracking.screenError, show 1080 * zoom / (27 / 10 : ℝ) = 400 * zoom by ring]
  exact h.trans_eq (by ring)

theorem predictor_one_pixel (c₁ c₂ : ParameterDisk) (zoom : ℝ) (hzoom : 0 < zoom)
    (hbudget : ‖c₂.val - c₁.val‖ ^ 2 ≤ 1 / (1350 * zoom)) :
    JuliaTracking.screenError (1080 * zoom / (27 / 10)) (anchor c₂)
      (anchor c₁ - (c₂.val - c₁.val) / (2 * anchor c₁ + 1)) ≤ 1 := by
  apply (predictor_pixel_error c₁ c₂ zoom hzoom.le).trans
  simpa only [mul_comm] using (le_div_iff₀ (mul_pos (by norm_num) hzoom)).mp hbudget

end

end FractalSync.JuliaRehearsalCertificate
