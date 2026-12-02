import Mathlib.Algebra.Field.Periodic
import Mathlib.Analysis.Calculus.FDeriv.Add
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.Topology.MetricSpace.Lipschitz
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Palette wavelength: spatial derivatives and distribution-free envelopes

These exact-real statements concern a scalar field followed by a palette.
Periodicity removes `Int.fract` before differentiation. A Lipschitz envelope
shrinks with wavelength; the actual color derivative also samples the palette
at a different phase, so this is not an exact scaling claim for color speed.
No lighting, pixel filtering, floating-point, or perceptual model is assumed.
-/

namespace FractalSync.PaletteSpatial

open scoped NNReal BigOperators

/-- A genuinely one-periodic palette removes the fractional-part wrap exactly. -/
theorem periodic_fract {Y : Type*} (P : ℝ → Y)
    (hP : Function.Periodic P 1) (q : ℝ) : P (Int.fract q) = P q := by
  simpa only [Int.fract, mul_one] using hP.sub_int_mul_eq (x := q) ⌊q⌋

/-- The same cancellation applies when the shader adds phase after wrapping. -/
theorem periodic_fract_add {Y : Type*} (P : ℝ → Y)
    (hP : Function.Periodic P 1) (q phase : ℝ) :
    P (Int.fract q + phase) = P (q + phase) := by
  simpa only [Int.fract, sub_add_eq_add_sub, mul_one] using
    hP.sub_int_mul_eq (x := q + phase) ⌊q⌋

/-- The unwrapped spatial differential scales inversely with fixed wavelength. -/
theorem hasFDerivAt_coordinate {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {u : E → ℝ} {du : E →L[ℝ] ℝ} {x : E} (hu : HasFDerivAt u du x)
    (wavelength phase : ℝ) :
    HasFDerivAt (fun y => u y / wavelength + phase) (wavelength⁻¹ • du) x := by
  simpa only [div_eq_mul_inv, smul_eq_mul, mul_comm] using
    (hu.fun_const_smul wavelength⁻¹).add_const phase

/-- The derivative of the actual unwrapped color field includes the palette
differential at its current phase, not only the inverse-wavelength factor. -/
theorem hasFDerivAt_color {E F : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    {u : E → ℝ} {du : E →L[ℝ] ℝ} {x : E} (hu : HasFDerivAt u du x)
    (wavelength phase : ℝ) {P : ℝ → F} {dP : ℝ →L[ℝ] F}
    (hP : HasFDerivAt P dP (u x / wavelength + phase)) :
    HasFDerivAt (fun y => P (u y / wavelength + phase))
      (dP.comp (wavelength⁻¹ • du)) x := by
  exact hP.comp x (hasFDerivAt_coordinate hu wavelength phase)

/-- Periodic composition has the same derivative even at a coordinate wrap.
There is no requirement that the unwrapped coordinate avoid the integers. -/
theorem hasFDerivAt_wrapped_color {E F : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    {u : E → ℝ} {du : E →L[ℝ] ℝ} {x : E} (hu : HasFDerivAt u du x)
    (wavelength phase : ℝ) {P : ℝ → F} {dP : ℝ →L[ℝ] F}
    (hperiod : Function.Periodic P 1)
    (hP : HasFDerivAt P dP (u x / wavelength + phase)) :
    HasFDerivAt (fun y => P (Int.fract (u y / wavelength + phase)))
      (dP.comp (wavelength⁻¹ • du)) x := by
  simpa only [periodic_fract P hperiod] using hasFDerivAt_color hu wavelength phase hP

/-- Source-order variant: `fract` is applied before the phase offset, as in the
shader base palette. Integer coordinate crossings still need no exclusion. -/
theorem hasFDerivAt_shader_wrapped_color {E F : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F]
    {u : E → ℝ} {du : E →L[ℝ] ℝ} {x : E} (hu : HasFDerivAt u du x)
    (wavelength phase : ℝ) {P : ℝ → F} {dP : ℝ →L[ℝ] F}
    (hperiod : Function.Periodic P 1)
    (hP : HasFDerivAt P dP (u x / wavelength + phase)) :
    HasFDerivAt (fun y => P (Int.fract (u y / wavelength) + phase))
      (dP.comp (wavelength⁻¹ • du)) x := by
  simpa only [periodic_fract_add P hperiod] using hasFDerivAt_color hu wavelength phase hP

theorem coordinate_sub (u v wavelength phase : ℝ) :
    (u / wavelength + phase) - (v / wavelength + phase) = (u - v) / wavelength := by
  ring

/-- The inverse-wavelength envelope holds for every pair of scalar samples.
It does not assert that the actual pairwise color difference is monotone. -/
theorem norm_color_sub_le {F : Type*} [NormedAddCommGroup F]
    {P : ℝ → F} {L : ℝ≥0} (hP : LipschitzWith L P)
    (u v wavelength phase : ℝ) (hw : 0 < wavelength) :
    ‖P (u / wavelength + phase) - P (v / wavelength + phase)‖ ≤
      (L : ℝ) / wavelength * |u - v| := by
  have h := hP.dist_le_mul (u / wavelength + phase) (v / wavelength + phase)
  simp only [dist_eq_norm, Real.norm_eq_abs, coordinate_sub, abs_div, abs_of_pos hw] at h
  simpa only [div_eq_mul_inv, mul_comm, mul_left_comm, mul_assoc] using h

/-- The base palette approaches its phase color when the normalized scalar
field is small. Periodicity and differentiability are not needed for this bound. -/
theorem norm_color_sub_phase_le {F : Type*} [NormedAddCommGroup F]
    {P : ℝ → F} {L : ℝ≥0} (hP : LipschitzWith L P)
    (u wavelength phase : ℝ) (hw : 0 < wavelength) :
    ‖P (u / wavelength + phase) - P phase‖ ≤ (L : ℝ) / wavelength * |u| := by
  simpa only [zero_div, zero_add, sub_zero] using norm_color_sub_le hP u 0 wavelength phase hw

/-- A common scalar magnitude bound gives a common color envelope on an
arbitrary viewport or sample set. -/
theorem norm_color_sub_phase_le_of_bound {F : Type*} [NormedAddCommGroup F]
    {P : ℝ → F} {L : ℝ≥0} (hP : LipschitzWith L P)
    (u wavelength phase B : ℝ) (hw : 0 < wavelength) (hu : |u| ≤ B) :
    ‖P (u / wavelength + phase) - P phase‖ ≤ (L : ℝ) / wavelength * B := by
  exact (norm_color_sub_phase_le hP u wavelength phase hw).trans
    (mul_le_mul_of_nonneg_left hu (div_nonneg L.2 hw.le))

theorem norm_color_sub_sq_le {F : Type*} [NormedAddCommGroup F]
    {P : ℝ → F} {L : ℝ≥0} (hP : LipschitzWith L P)
    (u v wavelength phase : ℝ) (hw : 0 < wavelength) :
    ‖P (u / wavelength + phase) - P (v / wavelength + phase)‖ ^ 2 ≤
      ((L : ℝ) / wavelength) ^ 2 * (u - v) ^ 2 := by
  simpa only [mul_pow, sq_abs] using
    pow_le_pow_left₀ (norm_nonneg _) (norm_color_sub_le hP u v wavelength phase hw) 2

/-- Weighted squared color deviation about a chosen scalar anchor is controlled
by scalar dispersion. Weights may be arbitrary nonnegative screen weights;
normalization and a uniform escape-value distribution are not assumed. -/
theorem weighted_color_dispersion_le {ι F : Type*} [NormedAddCommGroup F]
    {P : ℝ → F} {L : ℝ≥0} (hP : LipschitzWith L P)
    (samples : Finset ι) (weight u : ι → ℝ)
    (hweight : ∀ i ∈ samples, 0 ≤ weight i)
    (anchor wavelength phase : ℝ) (hw : 0 < wavelength) :
    (∑ i ∈ samples, weight i *
      ‖P (u i / wavelength + phase) - P (anchor / wavelength + phase)‖ ^ 2) ≤
      ((L : ℝ) / wavelength) ^ 2 * (∑ i ∈ samples, weight i * (u i - anchor) ^ 2) := by
  simpa only [Finset.mul_sum, mul_assoc, mul_left_comm] using
    Finset.sum_le_sum (fun i hi => mul_le_mul_of_nonneg_left
      (norm_color_sub_sq_le hP (u i) anchor wavelength phase hw) (hweight i hi))

/-- At fixed phase a uniformly bounded scalar field converges uniformly to one
base-palette color as wavelength tends to infinity. This is color convergence,
not a conclusion about perceived alignment or the full shaded framebuffer. -/
theorem color_tendstoUniformly {X F : Type*} [NormedAddCommGroup F]
    {P : ℝ → F} {L : ℝ≥0} (hP : LipschitzWith L P)
    (u : X → ℝ) (phase B : ℝ) (hbound : ∀ x, |u x| ≤ B) :
    TendstoUniformly (fun wavelength x => P (u x / wavelength + phase))
      (fun _ => P phase) Filter.atTop := by
  apply Metric.tendstoUniformly_iff.2
  intro ε hε
  refine (Filter.eventually_gt_atTop (max 0 ((L : ℝ) * B / ε))).mono
    (fun wavelength hw x => ?_)
  have hwpos : 0 < wavelength := (le_max_left _ _).trans_lt hw
  rw [dist_comm, dist_eq_norm]
  refine (norm_color_sub_phase_le_of_bound hP (u x) wavelength phase B hwpos (hbound x)).trans_lt ?_
  rw [div_mul_eq_mul_div, div_lt_iff₀ hwpos]
  simpa only [mul_comm] using
    (div_lt_iff₀ hε).1 ((le_max_right 0 ((L : ℝ) * B / ε)).trans_lt hw)

/-- A lifted palette band pulls back to an explicitly shifted and stretched
scalar interval. This identifies its level sets without claiming anything
about their topology or their widths in screen coordinates. -/
theorem band_preimage_iff (u wavelength phase k a b : ℝ) (hw : 0 < wavelength) :
    (a ≤ u / wavelength + phase - k ∧ u / wavelength + phase - k < b) ↔
      (wavelength * (k + a - phase) ≤ u ∧ u < wavelength * (k + b - phase)) := by
  rw [mul_comm wavelength (k + a - phase), mul_comm wavelength (k + b - phase),
    ← le_div_iff₀ hw, ← div_lt_iff₀ hw]
  constructor <;> rintro ⟨hlo, hhi⟩ <;> constructor <;> linarith

end FractalSync.PaletteSpatial
