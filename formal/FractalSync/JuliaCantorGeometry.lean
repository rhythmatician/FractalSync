import FractalSync.JuliaCantorResponse
import FractalSync.JuliaCantorMorphology
import FractalSync.JuliaMorphologyTransport
import FractalSync.ScaleMetric
import Mathlib.Analysis.Complex.RealDeriv

/-!
# Dynamical ruler length controls actual Cantor Julia morphology

The constructed address motion is uniformly Lipschitz on the certified patch,
so its trajectories along any absolutely continuous parameter curve are also
absolutely continuous. The actual complex response and the a.e. parameter
derivative then bound whole-set transport by the varying dynamical ruler
length. No motion-existence or trajectory-regularity hypothesis is supplied.
-/

namespace FractalSync.JuliaCantorGeometry

open Set MeasureTheory
open FractalSync.QuadraticJuliaSet
open FractalSync.JuliaCantorRectangle
open FractalSync.JuliaCantorCoding
open FractalSync.JuliaCantorHolomorphic
open FractalSync.JuliaCantorResponse
open FractalSync.JuliaCantorMorphology
open FractalSync.JuliaMorphology

theorem addressPoint_path_absolutelyContinuous {γ : ℝ → ℂ} {a b : ℝ}
    (hγ : AbsolutelyContinuousOnInterval γ a b)
    (hpath : MapsTo γ (uIcc a b) parameterPatch) (ω : ℕ → Bool) :
    AbsolutelyContinuousOnInterval (fun t => addressPoint (γ t) ω) a b := by
  exact (addressPoint_lipschitzOn ω).comp_absolutelyContinuousOnInterval hpath hγ

theorem addressPoint_path_deriv_bound {γ : ℝ → ℂ} {a b : ℝ}
    (hγ : AbsolutelyContinuousOnInterval γ a b)
    (hpath : MapsTo γ (uIcc a b) parameterInterior) (ω : ℕ → Bool) :
    ∀ᵐ t ∂volume.restrict (Icc a b),
      ‖deriv (fun u => addressPoint (γ u) ω) t‖ ≤
        ‖deriv γ t‖ / radialRuler (γ t) := by
  filter_upwards [ae_restrict_of_ae hγ.ae_differentiableAt,
    ae_restrict_mem measurableSet_Icc] with t hdiff ht
  have hchain : HasDerivAt (fun u => addressPoint (γ u) ω)
      (response (γ t) ω * deriv γ t) t := by
    simpa [response] using
      (hasDerivAt_addressPoint (hpath (Icc_subset_uIcc ht)) ω).complexToReal_fderiv.comp_hasDerivAt t
        (hdiff (Icc_subset_uIcc ht)).hasDerivAt
  rw [hchain.deriv, norm_mul]
  simpa only [one_div, div_eq_mul_inv, one_mul, mul_comm] using
    mul_le_mul_of_nonneg_right
      (response_norm_le_radialRuler (hpath (Icc_subset_uIcc ht)) ω) (norm_nonneg (deriv γ t))

/-- The dynamical length density is integrable for every admissible AC path. -/
theorem radialLength_intervalIntegrable {γ : ℝ → ℂ} {a b : ℝ}
    (hγ : AbsolutelyContinuousOnInterval γ a b)
    (hpath : MapsTo γ (uIcc a b) parameterPatch) :
    IntervalIntegrable (fun t => ‖deriv γ t‖ / radialRuler (γ t)) volume a b := by
  have hρ : Continuous radialRuler :=
    (continuous_const.mul (Complex.continuous_re.sub continuous_const).sqrt).sub continuous_const
  have hi : ContinuousOn (fun t => (radialRuler (γ t))⁻¹) (uIcc a b) :=
    (hρ.comp_continuousOn hγ.continuousOn).inv₀
      (fun t ht => (radialRuler_pos (hpath ht)).ne')
  simpa only [div_eq_mul_inv] using
    hγ.intervalIntegrable_deriv_vector.norm.mul_continuousOn hi

/-- The actual whole Julia sets are controlled by the parameter path's
length in the conformal metric supplied by the dynamical response bound. -/
theorem hausdorffDist_le_radialLength {γ : ℝ → ℂ} {a b : ℝ} (hab : a ≤ b)
    (hγ : AbsolutelyContinuousOnInterval γ a b)
    (hpath : MapsTo γ (uIcc a b) parameterInterior) :
    Metric.hausdorffDist (julia (γ a)) (julia (γ b)) ≤
      ∫ t in a..b, ‖deriv γ t‖ / radialRuler (γ t) := by
  have h := ac_transport_hausdorffDist_le_integral
    (Set.univ_nonempty : (Set.univ : Set (ℕ → Bool)).Nonempty)
    (fun t ω => addressPoint (γ t) ω) hab
    (radialLength_intervalIntegrable hγ (fun t ht => parameterInterior_subset (hpath ht)))
    (fun ω _ => addressPoint_path_absolutelyContinuous hγ
      (fun t ht => parameterInterior_subset (hpath ht)) ω)
    (fun ω _ => addressPoint_path_deriv_bound hγ hpath ω)
  simpa only [Set.image_univ,
    range_addressPoint_julia (parameterInterior_subset (hpath left_mem_uIcc)),
    range_addressPoint_julia (parameterInterior_subset (hpath right_mem_uIcc))] using h

/-- The existing graph metric dominates the constructed dynamical ruler
length for any supplied graph direction field. -/
theorem hausdorffDist_le_graphLength {γ : ℝ → ℂ} {a b : ℝ} (hab : a ≤ b)
    (hγ : AbsolutelyContinuousOnInterval γ a b)
    (hpath : MapsTo γ (uIcc a b) parameterInterior) (alpha : ℝ) (u : ℝ → ℂ)
    (hL : IntervalIntegrable
      (fun t => Real.sqrt (ScaleMetric.metric (radialRuler (γ t)) alpha (u t)
        (deriv γ t) (deriv γ t))) volume a b) :
    Metric.hausdorffDist (julia (γ a)) (julia (γ b)) ≤
      ∫ t in a..b, Real.sqrt (ScaleMetric.metric (radialRuler (γ t)) alpha (u t)
        (deriv γ t) (deriv γ t)) := by
  apply (hausdorffDist_le_radialLength hab hγ hpath).trans
  refine intervalIntegral.integral_mono hab
    (radialLength_intervalIntegrable hγ (fun t ht => parameterInterior_subset (hpath ht)))
    hL (fun t => ?_)
  apply Real.le_sqrt_of_sq_le
  simpa only [div_pow] using ScaleMetric.metric_norm_lower
    (radialRuler (γ t)) alpha (u t) (deriv γ t)

end FractalSync.JuliaCantorGeometry
