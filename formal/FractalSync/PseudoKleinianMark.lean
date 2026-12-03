import FractalSync.PseudoKleinianGeometry
import FractalSync.PseudoKleinianPlane
import FractalSync.PseudoKleinianChart
import Mathlib.Tactic.Module

/-!
# The native coordinates construct an actual marked fixed point

An ordered orthonormal pair fixes the reflection axis and transverse Julia
direction. The point constructed below is a fixed point of the actual extended
inversion-branch map at the chart's parameters, with expansion `k`. Membership
in a chosen finite-width fold branch is still a separate admissibility condition.
-/

namespace FractalSync.PseudoKleinianMark

noncomputable section

open PseudoKleinianGeometry PseudoKleinianPlane PseudoKleinianChart

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The marked point when the folded transverse coordinate is `v`. -/
def point (e f : E) (m v r : ℝ) : E := (m - v * r) • e + v • f

/-- The chart's Julia constant, with fixed transverse component `-ρ • f`. -/
def julia (e f : E) (m ρ k r : ℝ) : E := parameterX m ρ k r • e - ρ • f

theorem folded_point (e f : E) (m v r : ℝ) (hef : inner ℝ e f = 0) :
    (ℝ ∙ e)ᗮ.reflection (point e f m v r) + m • e = v • (r • e + f) := by
  rw [point, axis_reflection e f (m - v * r) v hef]
  module

theorem normSq_folded (e f : E) (v r : ℝ)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1)
    (hef : inner ℝ e f = 0) :
    ‖v • (r • e + f)‖ ^ 2 = v ^ 2 * (1 + r ^ 2) := by
  rw [norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, normSq_plane e f r he hf hef]

/-- The chart's inversion size gives exactly the prescribed branch expansion. -/
theorem size_div_normSq (e f : E) (ρ k r : ℝ)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1) (hef : inner ℝ e f = 0)
    (hρ : 0 < ρ) (hk : 1 < k) :
    parameterSize ρ k r / ‖(ρ / (k - 1)) • (r • e + f)‖ ^ 2 = k := by
  rw [normSq_folded e f (ρ / (k - 1)) r he hf hef, parameterSize, sizeCoefficient]
  field_simp [hρ.ne', (sub_pos.mpr hk).ne',
    (add_pos_of_pos_of_nonneg zero_lt_one (sq_nonneg r)).ne']

theorem fixedPoint_balance (e f : E) (m ρ k r : ℝ) (hk : 1 < k) :
    k • ((ρ / (k - 1)) • (r • e + f)) + julia e f m ρ k r =
      point e f m (ρ / (k - 1)) r := by
  unfold julia point parameterX axisCoefficient
  match_scalars
  all_goals field_simp [(sub_pos.mpr hk).ne']
  all_goals ring

/-- The chart parameters construct a fixed point of the actual spatial branch. -/
theorem chart_mark_fixed (e f : E) (m ρ k r : ℝ)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1) (hef : inner ℝ e f = 0)
    (hρ : 0 < ρ) (hk : 1 < k) :
    branchMap (ℝ ∙ e)ᗮ.reflection (m • e) (julia e f m ρ k r)
      (Real.sqrt (parameterSize ρ k r)) (point e f m (ρ / (k - 1)) r) =
        point e f m (ρ / (k - 1)) r := by
  rw [branchMap_sqrt_size _ _ _ (parameterSize_pos ρ k r hρ hk).le,
    folded_point e f m (ρ / (k - 1)) r hef,
    size_div_normSq e f ρ k r he hf hef hρ hk]
  exact fixedPoint_balance e f m ρ k r hk

/-- The same marked point is fixed by the actual inverse branch. -/
theorem chart_mark_inverse_fixed (e f : E) (m ρ k r : ℝ)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1) (hef : inner ℝ e f = 0)
    (hρ : 0 < ρ) (hk : 1 < k) :
    inverseBranch (ℝ ∙ e)ᗮ.reflection (m • e) (julia e f m ρ k r)
      (Real.sqrt (parameterSize ρ k r)) (point e f m (ρ / (k - 1)) r) =
        point e f m (ρ / (k - 1)) r := by
  simpa only [chart_mark_fixed e f m ρ k r he hf hef hρ hk] using
    inverseBranch_branchMap (ℝ ∙ e)ᗮ.reflection (m • e) (julia e f m ρ k r)
      (Real.sqrt_pos.mpr (parameterSize_pos ρ k r hρ hk)).ne'
      (point e f m (ρ / (k - 1)) r)

theorem point_sub_julia (e f : E) (m ρ k r : ℝ) (hk : 1 < k) :
    point e f m (ρ / (k - 1)) r - julia e f m ρ k r =
      (k * (ρ / (k - 1))) • (r • e + f) := by
  simpa only [sub_eq_iff_eq_add, smul_smul] using
    (fixedPoint_balance e f m ρ k r hk).symm

theorem forward_scale (e f : E) (ρ k r : ℝ)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1) (hef : inner ℝ e f = 0)
    (hρ : 0 < ρ) (hk : 1 < k) :
    (Real.sqrt (parameterSize ρ k r) / ‖(ρ / (k - 1)) • (r • e + f)‖) ^ 2 = k := by
  rw [div_pow, Real.sq_sqrt (parameterSize_pos ρ k r hρ hk).le,
    size_div_normSq e f ρ k r he hf hef hρ hk]

theorem inverse_scale (e f : E) (ρ k r : ℝ)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1) (hef : inner ℝ e f = 0)
    (hρ : 0 < ρ) (hk : 1 < k) :
    (Real.sqrt (parameterSize ρ k r) /
      ‖(k * (ρ / (k - 1))) • (r • e + f)‖) ^ 2 = 1 / k := by
  rw [div_pow, Real.sq_sqrt (parameterSize_pos ρ k r hρ hk).le,
    normSq_folded e f (k * (ρ / (k - 1))) r he hf hef, parameterSize, sizeCoefficient]
  field_simp [hρ.ne', (sub_pos.mpr hk).ne', (lt_trans zero_lt_one hk).ne',
    (add_pos_of_pos_of_nonneg zero_lt_one (sq_nonneg r)).ne']

/-- The native coordinates are the actual inverse-return scale and signed angle
at the spatial fixed point constructed from those same parameters. -/
theorem inverse_derivative_at_mark (e f : E) (m ρ k r a b : ℝ)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1) (hef : inner ℝ e f = 0)
    (hρ : 0 < ρ) (hk : 1 < k) :
    fderiv ℝ (inverseBranch (ℝ ∙ e)ᗮ.reflection (m • e) (julia e f m ρ k r)
      (Real.sqrt (parameterSize ρ k r))) (point e f m (ρ / (k - 1)) r)
        (a • e + b • f) =
      (1 / k) • ((Real.cos (inverseAngle r) * a - Real.sin (inverseAngle r) * b) • e +
        (Real.sin (inverseAngle r) * a + Real.cos (inverseAngle r) * b) • f) := by
  rw [fderiv_inverseBranch_angle e f r (k * (ρ / (k - 1)))
    (Real.sqrt (parameterSize ρ k r)) a b (m • e) (julia e f m ρ k r)
    (point e f m (ρ / (k - 1)) r) he hf hef
    (mul_ne_zero (lt_trans zero_lt_one hk).ne' (div_ne_zero hρ.ne' (sub_pos.mpr hk).ne'))
    (point_sub_julia e f m ρ k r hk), inverse_scale e f ρ k r he hf hef hρ hk]

/-- The inverse scale is `1/k` in every spatial direction, including the axis. -/
theorem norm_inverse_derivative_at_mark (e f : E) (m ρ k r : ℝ) (w : E)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1) (hef : inner ℝ e f = 0)
    (hρ : 0 < ρ) (hk : 1 < k) :
    ‖fderiv ℝ (inverseBranch (ℝ ∙ e)ᗮ.reflection (m • e) (julia e f m ρ k r)
      (Real.sqrt (parameterSize ρ k r))) (point e f m (ρ / (k - 1)) r) w‖ =
        (1 / k) * ‖w‖ := by
  rw [norm_fderiv_inverseBranch (ℝ ∙ e)ᗮ.reflection (m • e) (julia e f m ρ k r)
    (Real.sqrt (parameterSize ρ k r))
    (by simpa only [point_sub_julia e f m ρ k r hk, smul_ne_zero_iff] using
      And.intro (mul_ne_zero (lt_trans zero_lt_one hk).ne'
        (div_ne_zero hρ.ne' (sub_pos.mpr hk).ne')) (planeNormal_ne_zero e f r hf hef)) w,
    point_sub_julia e f m ρ k r hk, inverse_scale e f ρ k r he hf hef hρ hk]

end

end FractalSync.PseudoKleinianMark
