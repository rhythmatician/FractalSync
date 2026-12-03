import FractalSync.RecursiveAddressMetric
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Length barrier for the binary address metric

The address metric controls the actual derivative of `-log (1-r)` along a
radial/angular parameter path. The fundamental theorem of calculus then gives
an endpoint lower bound for its integrated speed. A bounded length budget
keeps the radius uniformly below one.

This concerns the derived address metric. It does not identify a renderer's
perceptual length, or assert smoothness of the polar metric at the origin.
-/

namespace FractalSync.RecursiveAddressMetric

open scoped Interval Topology
open MeasureTheory Filter

/-- The residual above the squared logarithmic radial speed is a sum of
nonnegative terms for `0 ≤ r < 1`. -/
theorem addressMetric_log_residual (r dr dtheta : ℝ) (hr0 : 0 ≤ r) (hr1 : r < 1) :
    addressMetric r dr dtheta - (dr / (1 - r)) ^ 2 =
      (((1 - r) ^ 2 + r ^ 2 * (1 + r) ^ 2) * dr ^ 2 +
        (1 + r ^ 2) * r ^ 2 * dtheta ^ 2) / (1 - r ^ 2) ^ 3 := by
  have hgap : 1 - r ≠ 0 := (sub_pos.mpr hr1).ne'
  have hden : 1 - r ^ 2 ≠ 0 := (sub_pos.mpr (pow_lt_one₀ hr0 hr1 (by decide : (2 : ℕ) ≠ 0))).ne'
  unfold addressMetric
  field_simp
  ring

/-- Squared logarithmic radial speed is bounded by the full address energy. -/
theorem logarithmic_radial_sq_le (r dr dtheta : ℝ) (hr0 : 0 ≤ r) (hr1 : r < 1) :
    (dr / (1 - r)) ^ 2 ≤ addressMetric r dr dtheta := by
  have hden : 0 < (1 - r ^ 2) ^ 3 :=
    pow_pos (sub_pos.mpr (pow_lt_one₀ hr0 hr1 (by decide : (2 : ℕ) ≠ 0))) 3
  have hres := addressMetric_log_residual r dr dtheta hr0 hr1
  apply sub_nonneg.mp
  rw [hres]
  positivity

/-- Every radial/angular velocity has nonnegative address energy in the disk. -/
theorem addressMetric_nonneg (r dr dtheta : ℝ) (hr0 : 0 ≤ r) (hr1 : r < 1) :
    0 ≤ addressMetric r dr dtheta :=
  (sq_nonneg (dr / (1 - r))).trans (logarithmic_radial_sq_le r dr dtheta hr0 hr1)

/-- The metric speed controls the absolute derivative of the logarithmic
radial barrier. -/
theorem logarithmic_radial_speed_le (r dr dtheta : ℝ) (hr0 : 0 ≤ r) (hr1 : r < 1) :
    |dr / (1 - r)| ≤ Real.sqrt (addressMetric r dr dtheta) := by
  apply (Real.le_sqrt (abs_nonneg _) (addressMetric_nonneg r dr dtheta hr0 hr1)).2
  simpa only [sq_abs] using logarithmic_radial_sq_le r dr dtheta hr0 hr1

/-- Actual chain rule for the radial barrier along a differentiable path. -/
theorem hasDerivAt_radialLog {r : ℝ → ℝ} {dr t : ℝ}
    (hr : HasDerivAt r dr t) (hbound : r t < 1) :
    HasDerivAt (fun s => -Real.log (1 - r s)) (dr / (1 - r t)) t := by
  have h := (((hasDerivAt_const t (1 : ℝ)).sub hr).log (sub_pos.mpr hbound).ne').neg
  simpa only [Pi.sub_apply, Pi.neg_apply, zero_sub, neg_div, neg_neg] using h

/-- Speed of a parameter path measured by the derived address metric. -/
noncomputable def addressSpeed (q dq : ℝ × ℝ) : ℝ :=
  Real.sqrt (addressMetric q.1 dq.1 dq.2)

/-- Length of a parameter path with its supplied actual velocity. -/
noncomputable def addressPathLength (q dq : ℝ → ℝ × ℝ) (a b : ℝ) : ℝ :=
  ∫ t in a..b, addressSpeed (q t) (dq t)

/-- Actual differentiable radial/angular paths obey a logarithmic endpoint
length bound. Integrability is explicit, so no regularity of a renderer is
silently assumed. -/
theorem addressPathLength_log_bound (q dq : ℝ → ℝ × ℝ) {a b : ℝ} (hab : a ≤ b)
    (hq : ∀ t ∈ Set.Icc a b, HasDerivAt q (dq t) t)
    (hbound : ∀ t ∈ Set.Icc a b, 0 ≤ (q t).1 ∧ (q t).1 < 1)
    (hint : IntervalIntegrable (fun t => (dq t).1 / (1 - (q t).1)) volume a b)
    (hspeed : IntervalIntegrable (fun t => addressSpeed (q t) (dq t)) volume a b) :
    |Real.log (1 - (q a).1) - Real.log (1 - (q b).1)| ≤
      addressPathLength q dq a b := by
  have hderiv : ∀ t ∈ Set.uIcc a b,
      HasDerivAt (fun s => -Real.log (1 - (q s).1))
        ((dq t).1 / (1 - (q t).1)) t := by
    intro t ht
    have ht' : t ∈ Set.Icc a b := by simpa only [Set.uIcc_of_le hab] using ht
    exact hasDerivAt_radialLog (hq t ht').fst (hbound t ht').2
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hint
  rw [neg_sub_neg] at hftc
  rw [← hftc]
  apply (intervalIntegral.abs_integral_le_integral_abs hab).trans
  apply intervalIntegral.integral_mono_on hab hint.abs hspeed
  intro t ht
  exact logarithmic_radial_speed_le _ _ _ (hbound t ht).1 (hbound t ht).2

/-- Equivalent ratio form of the endpoint length bound. -/
theorem addressPathLength_log_ratio_bound (q dq : ℝ → ℝ × ℝ) {a b : ℝ} (hab : a ≤ b)
    (hq : ∀ t ∈ Set.Icc a b, HasDerivAt q (dq t) t)
    (hbound : ∀ t ∈ Set.Icc a b, 0 ≤ (q t).1 ∧ (q t).1 < 1)
    (hint : IntervalIntegrable (fun t => (dq t).1 / (1 - (q t).1)) volume a b)
    (hspeed : IntervalIntegrable (fun t => addressSpeed (q t) (dq t)) volume a b) :
    |Real.log ((1 - (q a).1) / (1 - (q b).1))| ≤ addressPathLength q dq a b := by
  rw [Real.log_div (sub_pos.mpr (hbound a ⟨le_rfl, hab⟩).2).ne'
    (sub_pos.mpr (hbound b ⟨hab, le_rfl⟩).2).ne']
  exact addressPathLength_log_bound q dq hab hq hbound hint hspeed

/-- A finite logarithmic budget gives an explicit positive boundary gap. -/
theorem radial_gap_of_log_bound {ra rb L : ℝ} (ha : ra < 1) (hb : rb < 1)
    (hlog : |Real.log (1 - ra) - Real.log (1 - rb)| ≤ L) :
    (1 - ra) * Real.exp (-L) ≤ 1 - rb := by
  have hle : Real.log (1 - ra) - L ≤ Real.log (1 - rb) := by
    have h := (le_abs_self (Real.log (1 - ra) - Real.log (1 - rb))).trans hlog
    linarith
  have he := Real.exp_le_exp.mpr hle
  rw [Real.exp_sub, Real.exp_log (sub_pos.mpr ha), Real.exp_log (sub_pos.mpr hb)] at he
  simpa only [Real.exp_neg, div_eq_mul_inv] using he

/-- An actual path of address length at most `L` stays this far from the
unit-radius boundary at its endpoint. -/
theorem addressPathLength_gap (q dq : ℝ → ℝ × ℝ) {a b L : ℝ} (hab : a ≤ b)
    (hq : ∀ t ∈ Set.Icc a b, HasDerivAt q (dq t) t)
    (hbound : ∀ t ∈ Set.Icc a b, 0 ≤ (q t).1 ∧ (q t).1 < 1)
    (hint : IntervalIntegrable (fun t => (dq t).1 / (1 - (q t).1)) volume a b)
    (hspeed : IntervalIntegrable (fun t => addressSpeed (q t) (dq t)) volume a b)
    (hbudget : addressPathLength q dq a b ≤ L) :
    (1 - (q a).1) * Real.exp (-L) ≤ 1 - (q b).1 := by
  exact radial_gap_of_log_bound (hbound a ⟨le_rfl, hab⟩).2
    (hbound b ⟨hab, le_rfl⟩).2
    ((addressPathLength_log_bound q dq hab hq hbound hint hspeed).trans hbudget)

/-- If endpoints approach `r = 1` along an actual parameter path, its lengths
from a fixed interior starting point diverge. The endpoint times need not be
monotone and may approach a finite time. -/
theorem addressPathLength_tendsto_atTop (q dq : ℝ → ℝ × ℝ) (a : ℝ) (b : ℕ → ℝ)
    (hab : ∀ n, a ≤ b n)
    (hq : ∀ n, ∀ t ∈ Set.Icc a (b n), HasDerivAt q (dq t) t)
    (hbound : ∀ n, ∀ t ∈ Set.Icc a (b n), 0 ≤ (q t).1 ∧ (q t).1 < 1)
    (hint : ∀ n, IntervalIntegrable (fun t => (dq t).1 / (1 - (q t).1)) volume a (b n))
    (hspeed : ∀ n, IntervalIntegrable (fun t => addressSpeed (q t) (dq t)) volume a (b n))
    (hlimit : Tendsto (fun n => (q (b n)).1) atTop (𝓝 1)) :
    Tendsto (fun n => addressPathLength q dq a (b n)) atTop atTop := by
  have hgaplim : Tendsto (fun n => 1 - (q (b n)).1) atTop (𝓝 0) := by
    simpa only [sub_self] using
      (tendsto_const_nhds : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1)).sub hlimit
  apply tendsto_atTop.2
  intro L
  have hpositive : 0 < (1 - (q a).1) * Real.exp (-L) :=
    mul_pos (sub_pos.mpr (hbound 0 a ⟨le_rfl, hab 0⟩).2) (Real.exp_pos (-L))
  filter_upwards [hgaplim.eventually_lt_const hpositive] with n hn
  by_contra h
  exact (not_le_of_gt hn) (addressPathLength_gap q dq (hab n) (hq n) (hbound n)
    (hint n) (hspeed n) (le_of_lt (lt_of_not_ge h)))

end FractalSync.RecursiveAddressMetric
