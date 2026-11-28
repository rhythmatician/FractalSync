import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Module
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Perspective and similarity contracts for prospective recursive 3D flight

Issue #283 research only. A pinhole point has transverse coordinates in an
arbitrary real normed space and a separate depth; choose a two-dimensional
Euclidean transverse space for the ordinary three-dimensional camera.

These are exact real geometric statements. They neither identify a perceptual
metric nor certify visibility, occlusion, floating-point rendering or frame time.
-/

namespace FractalSync.RecursiveFlight

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Pinhole projection with fixed focal length, defined algebraically at all depths.
Physical uses below explicitly require a positive near plane. -/
noncomputable def pinhole (f : ℝ) (u : E) (z : ℝ) : E := (f / z) • u

/-- A near-plane and transverse-size bound give a quantitative screen-space
error certificate. Both points must remain on the visible side of the near plane. -/
theorem pinhole_error_bound (f : ℝ) (u v : E) {z w delta M : ℝ}
    (hd : 0 < delta) (hz : delta ≤ z) (hw : delta ≤ w) (hv : ‖v‖ ≤ M) :
    ‖pinhole f u z - pinhole f v w‖ ≤
      |f| * (‖u - v‖ / delta + M * |z - w| / delta ^ 2) := by
  have hz0 : 0 < z := hd.trans_le hz
  have hw0 : 0 < w := hd.trans_le hw
  have hsplit : pinhole f u z - pinhole f v w =
      (f / z) • (u - v) + (f / z - f / w) • v := by
    unfold pinhole
    module
  have hcoef : |f / z| ≤ |f| / delta := by
    simpa only [abs_div, abs_of_pos hz0] using
      div_le_div_of_nonneg_left (abs_nonneg f) hd hz
  have hdiff : f / z - f / w = f * (w - z) / (z * w) := by
    field_simp
  have hprod : delta ^ 2 ≤ z * w := by
    simpa only [pow_two] using mul_le_mul hz hw hd.le hz0.le
  have hdiffbound : |f / z - f / w| ≤ |f| * |z - w| / delta ^ 2 := by
    simpa only [hdiff, abs_div, abs_mul, abs_of_pos hz0, abs_of_pos hw0,
      abs_sub_comm] using div_le_div_of_nonneg_left
        (mul_nonneg (abs_nonneg f) (abs_nonneg (w - z))) (sq_pos_of_pos hd) hprod
  have hnorm : ‖pinhole f u z - pinhole f v w‖ ≤
      |f / z| * ‖u - v‖ + |f / z - f / w| * ‖v‖ := by
    simpa only [hsplit, norm_smul, Real.norm_eq_abs] using
      norm_add_le ((f / z) • (u - v)) ((f / z - f / w) • v)
  have hbound := hnorm.trans (add_le_add
    (mul_le_mul_of_nonneg_right hcoef (norm_nonneg (u - v)))
    (mul_le_mul hdiffbound hv (norm_nonneg v)
      (div_nonneg (mul_nonneg (abs_nonneg f) (abs_nonneg (z - w))) (sq_nonneg delta))))
  convert hbound using 1
  ring

/-- A common geometric error budget gives an explicit pixel-space multiplier.
This is suitable for substituting a certified recursive tail bound for `eta`. -/
theorem pinhole_error_of_geometric_error (f : ℝ) (u v : E) {z w delta M eta : ℝ}
    (hd : 0 < delta) (hz : delta ≤ z) (hw : delta ≤ w) (hv : ‖v‖ ≤ M)
    (huv : ‖u - v‖ ≤ eta) (hzw : |z - w| ≤ eta) :
    ‖pinhole f u z - pinhole f v w‖ ≤
      (|f| / delta + |f| * M / delta ^ 2) * eta := by
  have hM : 0 ≤ M := (norm_nonneg v).trans hv
  have hbound := (pinhole_error_bound f u v hd hz hw hv).trans
    (mul_le_mul_of_nonneg_left (add_le_add
      (div_le_div_of_nonneg_right huv hd.le)
      (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hzw hM)
        (sq_nonneg delta))) (abs_nonneg f))
  convert hbound using 1
  ring

/-- Positive depth without a uniform near plane admits arbitrarily large
projection amplification, even with zero depth error. -/
theorem no_uniform_pinhole_bound (L : ℝ) (hL : 0 ≤ L) :
    ∃ z : ℝ, 0 < z ∧
      L * |(1 : ℝ) - 0| < |pinhole 1 (1 : ℝ) z - pinhole 1 0 z| := by
  refine ⟨1 / (L + 1), one_div_pos.mpr (add_pos_of_nonneg_of_pos hL zero_lt_one), ?_⟩
  simp [pinhole, one_div, abs_of_nonneg (add_nonneg hL zero_le_one)]

/-- Uniform rescaling of camera-relative transverse coordinates and depth leaves
pinhole projection unchanged. Positive scales are the physical specialization. -/
theorem pinhole_scale (f : ℝ) (u : E) (z : ℝ) {s : ℝ} (hs : s ≠ 0) :
    pinhole f (s • u) (s * z) = pinhole f u z := by
  simp only [pinhole, smul_smul, div_mul_eq_mul_div, mul_comm f s, mul_div_mul_left f z hs]

/-- Common world/camera translations cancel before perspective projection. -/
theorem relative_similarity (s : ℝ) (x c b : E) :
    (s • x + b) - (s • c + b) = s • (x - c) := by
  module

/-- A similarity rebase of both scene and camera preserves each projected point.
Coordinates here are already expressed in the common camera orientation. -/
theorem pinhole_camera_rebase (f : ℝ) (x c b : E) (z cz bz : ℝ)
    {s : ℝ} (hs : s ≠ 0) :
    pinhole f ((s • x + b) - (s • c + b))
      ((s * z + bz) - (s * cz + bz)) = pinhole f (x - c) (z - cz) := by
  simpa only [add_sub_add_right_eq_sub, ← mul_sub, ← smul_sub] using
    pinhole_scale f (x - c) (z - cz) hs

end FractalSync.RecursiveFlight
