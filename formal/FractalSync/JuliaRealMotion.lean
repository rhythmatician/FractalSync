import FractalSync.QuadraticJuliaInvariance
import FractalSync.JuliaCuspGeometry
import FractalSync.JuliaMorphologyTransport
import FractalSync.JuliaMorphologyMetric

/-!
# Exact real-arc Julia transport from bounded infinitesimal conjugacy

On `c = t - t²`, `0 ≤ t < 1/2`, the actual Julia set excludes the disk
of radius `1-t`. Forward invariance and the infinitesimal conjugacy equation
bound the supremum response by `1 / (1-2*t)`. This cancels the actual
parameter velocity `1-2*t`.

Existence, onto Julia-set transport, derivative identities, and absolute
continuity of the supplied motion remain explicit analytic hypotheses.
The endpoint displacement bound is a conclusion obtained by integration.
-/

namespace FractalSync.JuliaRealMotion

open Set MeasureTheory
open FractalSync.QuadraticJuliaSet FractalSync.JuliaCuspGeometry
open FractalSync.JuliaMorphology
open FractalSync.JuliaMorphologyMetric

/-- The actual Julia radial bound and forward invariance force the
supremum response of a bounded infinitesimal conjugacy below `1/(2*r-1)`.
The estimate follows from `2*r*M ≤ M+1`, rather than an assumed envelope. -/
theorem actual_julia_motionGain_le {r : ℝ} (hr : 1 / 2 < r) (hr1 : r ≤ 1)
    {V : ℂ → ℂ}
    (hbdd : BddAbove ((fun z => ‖V z‖) '' julia (realParameter r : ℂ)))
    (hrec : ∀ z ∈ julia (realParameter r : ℂ),
      V (z ^ 2 + (realParameter r : ℂ)) = 1 + 2 * z * V z) :
    motionGain (julia (realParameter r : ℂ)) V ≤ 1 / (2 * r - 1) := by
  let M := motionGain (julia (realParameter r : ℂ)) V
  have hpoint : ∀ z ∈ julia (realParameter r : ℂ), ‖V z‖ ≤ (M + 1) / (2 * r) := by
    intro z hz
    have hnext : ‖V (z ^ 2 + (realParameter r : ℂ))‖ ≤ M :=
      norm_le_motionGain hbdd (quadratic_mem_julia hz)
    have hidentity : V (z ^ 2 + (realParameter r : ℂ)) - 1 = 2 * z * V z := by
      rw [hrec z hz, add_sub_cancel_left]
    have hproduct : ‖2 * z * V z‖ ≤ M + 1 := by
      simpa only [hidentity, norm_one] using
        (norm_sub_le (V (z ^ 2 + (realParameter r : ℂ))) (1 : ℂ)).trans
          (add_le_add hnext (le_refl ‖(1 : ℂ)‖))
    norm_num [norm_mul] at hproduct
    apply (le_div_iff₀ (by linarith : 0 < 2 * r)).mpr
    nlinarith [radius_le_norm_of_mem_julia r (by linarith) hr1 hz, norm_nonneg (V z)]
  have hM : M ≤ (M + 1) / (2 * r) :=
    motionGain_le_of_point_bounds ⟨(r : ℂ), real_fixedPoint_mem_julia r hr.le hr1⟩ hpoint
  have hmul : M * (2 * r) ≤ M + 1 := (le_div_iff₀ (by linarith : 0 < 2 * r)).mp hM
  apply (le_div_iff₀ (by linarith : 0 < 2 * r - 1)).mpr
  change M * (2 * r - 1) ≤ 1
  nlinarith

/-- Every actual Julia point obeys the response bound derived from
boundedness and the infinitesimal dynamical recurrence. -/
theorem actual_julia_motion_norm_le {r : ℝ} (hr : 1 / 2 < r) (hr1 : r ≤ 1)
    {V : ℂ → ℂ}
    (hbdd : BddAbove ((fun z => ‖V z‖) '' julia (realParameter r : ℂ)))
    (hrec : ∀ z ∈ julia (realParameter r : ℂ),
      V (z ^ 2 + (realParameter r : ℂ)) = 1 + 2 * z * V z)
    {z : ℂ} (hz : z ∈ julia (realParameter r : ℂ)) :
    ‖V z‖ ≤ 1 / (2 * r - 1) := by
  exact (norm_le_motionGain hbdd hz).trans (actual_julia_motionGain_le hr hr1 hbdd hrec)

/-- The inverse response bound cancels the positive real-arc parameter velocity. -/
theorem real_arc_point_speed_le_one {t : ℝ} (ht : t < 1 / 2) {v : ℂ}
    (hv : ‖v‖ ≤ 1 / (1 - 2 * t)) :
    ‖v * ((1 - 2 * t : ℝ) : ℂ)‖ ≤ 1 := by
  have hpos : 0 < 1 - 2 * t := by linarith
  rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hpos]
  exact (le_div_iff₀ hpos).mp hv

/-- Absolute continuity turns the actual real-arc derivative estimate into
an endpoint bound; no endpoint displacement is a premise. -/
theorem real_arc_point_displacement_le {γ v : ℝ → ℂ} {a b : ℝ}
    (hab : a ≤ b) (hb : b < 1 / 2)
    (hAC : AbsolutelyContinuousOnInterval γ a b)
    (hγ : ∀ t ∈ Icc a b, HasDerivAt γ (v t * ((1 - 2 * t : ℝ) : ℂ)) t)
    (hv : ∀ t ∈ Icc a b, ‖v t‖ ≤ 1 / (1 - 2 * t)) :
    dist (γ a) (γ b) ≤ b - a := by
  have hspeed : ∀ᵐ t ∂volume.restrict (Icc a b), ‖deriv γ t‖ ≤ (1 : ℝ) := by
    filter_upwards [ae_restrict_mem measurableSet_Icc] with t ht
    rw [(hγ t ht).deriv]
    exact real_arc_point_speed_le_one (ht.2.trans_lt hb) (hv t ht)
  simpa only [intervalIntegral.integral_const, smul_eq_mul, mul_one] using
    ac_point_dist_le_integral hab hAC intervalIntegrable_const hspeed

/-- An actual response bound, derivative identity, and AC onto motion imply
the sharp Julia-set Hausdorff formula. The displacement upper bound is
derived here, and the lower bound comes from the actual Julia radial facts. -/
theorem real_julia_hausdorff_eq_of_response_bound {a b : ℝ}
    (ha : 0 ≤ a) (hab : a ≤ b) (hb : b < 1 / 2) {H V : ℝ → ℂ → ℂ}
    (hstart : ∀ z ∈ julia (realParameter a : ℂ), H a z = z)
    (himage : ∀ t ∈ Icc a b,
      H t '' julia (realParameter a : ℂ) = julia (realParameter t : ℂ))
    (hAC : ∀ z ∈ julia (realParameter a : ℂ),
      AbsolutelyContinuousOnInterval (fun t => H t z) a b)
    (hderiv : ∀ z ∈ julia (realParameter a : ℂ), ∀ t ∈ Icc a b,
      HasDerivAt (fun u => H u z) (V t (H t z) * ((1 - 2 * t : ℝ) : ℂ)) t)
    (hresponse : ∀ t ∈ Icc a b, ∀ z ∈ julia (realParameter t : ℂ),
      ‖V t z‖ ≤ 1 / (1 - 2 * t)) :
    Metric.hausdorffDist (julia (realParameter a : ℂ)) (julia (realParameter b : ℂ)) =
      b - a := by
  have hmove : ∀ z ∈ julia (realParameter a : ℂ), dist z (H b z) ≤ b - a := by
    intro z hz
    have hv : ∀ t ∈ Icc a b, ‖V t (H t z)‖ ≤ 1 / (1 - 2 * t) :=
      fun t ht => hresponse t ht (H t z)
        (himage t ht ▸ mem_image_of_mem (H t) hz)
    simpa only [hstart z hz] using
      real_arc_point_displacement_le hab hb (hAC z hz) (hderiv z hz) hv
  have hgap : (1 - a) - (1 - b) = b - a := by ring
  simpa only [realParameter_one_sub, hgap] using
    hausdorffDist_eq_radius_gap_of_motion (1 - a) (1 - b)
      (by linarith) (by linarith) (by linarith) (by linarith) (H b)
      (by simpa only [realParameter_one_sub] using himage b ⟨hab, le_rfl⟩)
      (by simpa only [realParameter_one_sub, hgap] using hmove)

/-- On the open real cusp arc, a supplied AC Julia motion whose actual
derivative is a bounded infinitesimal conjugacy has exact Hausdorff change
`b-a`. The point-response and endpoint bounds are both derived conclusions.
Existence of this motion, its onto property, and its derivative identity
remain explicit hypotheses; the parabolic endpoint is excluded. -/
theorem real_julia_hausdorff_eq_of_bounded_motion {a b : ℝ}
    (ha : 0 ≤ a) (hab : a ≤ b) (hb : b < 1 / 2) {H V : ℝ → ℂ → ℂ}
    (hstart : ∀ z ∈ julia (realParameter a : ℂ), H a z = z)
    (himage : ∀ t ∈ Icc a b,
      H t '' julia (realParameter a : ℂ) = julia (realParameter t : ℂ))
    (hAC : ∀ z ∈ julia (realParameter a : ℂ),
      AbsolutelyContinuousOnInterval (fun t => H t z) a b)
    (hderiv : ∀ z ∈ julia (realParameter a : ℂ), ∀ t ∈ Icc a b,
      HasDerivAt (fun u => H u z) (V t (H t z) * ((1 - 2 * t : ℝ) : ℂ)) t)
    (hbdd : ∀ t ∈ Icc a b,
      BddAbove ((fun z => ‖V t z‖) '' julia (realParameter t : ℂ)))
    (hrec : ∀ t ∈ Icc a b, ∀ z ∈ julia (realParameter t : ℂ),
      V t (z ^ 2 + (realParameter t : ℂ)) = 1 + 2 * z * V t z) :
    Metric.hausdorffDist (julia (realParameter a : ℂ)) (julia (realParameter b : ℂ)) =
      b - a := by
  apply real_julia_hausdorff_eq_of_response_bound ha hab hb hstart himage hAC hderiv
  intro t ht z hz
  have hden : 2 * (1 - t) - 1 = 1 - 2 * t := by ring
  simpa only [hden] using
    actual_julia_motion_norm_le (r := 1 - t) (V := V t)
      (by linarith [ht.2]) (by linarith [ht.1])
      (by simpa only [realParameter_one_sub] using hbdd t ht)
      (by simpa only [realParameter_one_sub] using hrec t ht)
      (by simpa only [realParameter_one_sub] using hz)

end FractalSync.JuliaRealMotion
