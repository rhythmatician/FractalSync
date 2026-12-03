import FractalSync.JuliaMorphologyTransport
import FractalSync.JuliaMorphologyMetric
import Mathlib.Analysis.Complex.RealDeriv

/-!
# From complex point response to whole-set morphology and images

The complex chain rule identifies the actual time derivative of each
labelled trajectory. The supremum motion gain and a certified reciprocal
ruler then provide speed bounds that the AC transport theorem integrates.

Existence of the labelled motion, its complex derivatives, absolute
continuity along the parameter path, and integrability of the chosen
length density remain explicit analytic provider hypotheses. No actual
Julia-set family or escape-time renderer is introduced here.
-/

namespace FractalSync.JuliaMorphology

open Set MeasureTheory
open FractalSync.JuliaMorphologyMetric
open scoped NNReal

/-- Complex response times parameter velocity is the actual real-time
derivative of a labelled point moving along the parameter path. -/
theorem hasDerivAt_motion_along_path {H : ℂ → ℂ → ℂ} {c : ℝ → ℂ}
    {z w v : ℂ} {t : ℝ}
    (hH : HasDerivAt (fun a => H a z) w (c t)) (hc : HasDerivAt c v t) :
    HasDerivAt (fun s => H (c s) z) (w * v) t := by
  simpa using hH.complexToReal_fderiv.comp_hasDerivAt t hc

/-- A bound on complex response times parameter velocity is a bound on
the actual trajectory derivative, suitable for AC integration. -/
theorem motion_along_path_deriv_bound {S : Set ℂ} {H W : ℂ → ℂ → ℂ}
    {c d : ℝ → ℂ} {lo hi : ℝ} {speed : ℝ → ℝ}
    (hc : ∀ t ∈ Icc lo hi, HasDerivAt c (d t) t)
    (hH : ∀ t ∈ Icc lo hi, ∀ z ∈ S,
      HasDerivAt (fun a => H a z) (W (c t) z) (c t))
    (hresponse : ∀ t ∈ Icc lo hi, ∀ z ∈ S, ‖W (c t) z * d t‖ ≤ speed t) :
    ∀ z ∈ S, ∀ᵐ t ∂volume.restrict (Icc lo hi),
      ‖deriv (fun u => H (c u) z) t‖ ≤ speed t := by
  intro z hz
  filter_upwards [ae_restrict_mem measurableSet_Icc] with t ht
  rw [(hasDerivAt_motion_along_path (hH t ht z hz) (hc t ht)).deriv]
  exact hresponse t ht z hz

/-- Integrating the whole-label supremum gain along a differentiable parameter
path controls the Hausdorff change of the entire transported set. -/
theorem motion_transport_hausdorffDist_le_gainLength {S : Set ℂ} (hS : S.Nonempty)
    {H W : ℂ → ℂ → ℂ} {c d : ℝ → ℂ} {lo hi : ℝ} (hle : lo ≤ hi)
    (hc : ∀ t ∈ Icc lo hi, HasDerivAt c (d t) t)
    (hH : ∀ t ∈ Icc lo hi, ∀ z ∈ S,
      HasDerivAt (fun a => H a z) (W (c t) z) (c t))
    (hAC : ∀ z ∈ S, AbsolutelyContinuousOnInterval (fun t => H (c t) z) lo hi)
    (hbdd : ∀ t ∈ Icc lo hi, BddAbove ((fun z => ‖W (c t) z‖) '' S))
    (hL : IntervalIntegrable (fun t => motionGain S (W (c t)) * ‖d t‖) volume lo hi) :
    Metric.hausdorffDist (H (c lo) '' S) (H (c hi) '' S) ≤
      ∫ t in lo..hi, motionGain S (W (c t)) * ‖d t‖ := by
  exact ac_transport_hausdorffDist_le_integral hS (fun t => H (c t)) hle hL hAC
    (motion_along_path_deriv_bound hc hH
      (fun t ht z hz => point_speed_le_motionGain (hbdd t ht) hz (d t)))

/-- A positive response majorant gives a reciprocal ruler whose graph
length controls whole-set morphology. The vector field `u` is supplied;
the nonnegative rank-one term works for any such field. -/
theorem motion_transport_hausdorffDist_le_graphLength {S : Set ℂ} (hS : S.Nonempty)
    {H W : ℂ → ℂ → ℂ} {c d : ℝ → ℂ} {lo hi : ℝ} (hle : lo ≤ hi)
    (hc : ∀ t ∈ Icc lo hi, HasDerivAt c (d t) t)
    (hH : ∀ t ∈ Icc lo hi, ∀ z ∈ S,
      HasDerivAt (fun a => H a z) (W (c t) z) (c t))
    (hAC : ∀ z ∈ S, AbsolutelyContinuousOnInterval (fun t => H (c t) z) lo hi)
    {b : ℝ → ℝ} (hb : ∀ t ∈ Icc lo hi, 0 < b t)
    (hmajorant : ∀ t ∈ Icc lo hi, ∀ z ∈ S, ‖W (c t) z‖ ≤ b t)
    (alpha : ℝ) (u : ℝ → ℂ)
    (hL : IntervalIntegrable
      (fun t => Real.sqrt (ScaleMetric.metric (b t)⁻¹ alpha (u t) (d t) (d t)))
      volume lo hi) :
    Metric.hausdorffDist (H (c lo) '' S) (H (c hi) '' S) ≤
      ∫ t in lo..hi, Real.sqrt (ScaleMetric.metric (b t)⁻¹ alpha (u t) (d t) (d t)) := by
  exact ac_transport_hausdorffDist_le_integral hS (fun t => H (c t)) hle hL hAC
    (motion_along_path_deriv_bound hc hH
      (fun t ht z hz => response_le_graphSpeed (hb t ht) (hmajorant t ht z hz)
        alpha (u t) (d t)))

/-- The same certified graph length bounds the maximum output change on
any finite grid for the explicit Lipschitz distance-field renderer. -/
theorem motion_transport_distanceImage_grid_dist_le_graphLength
    {κ F : Type*} [Fintype κ] [PseudoMetricSpace F] (sample : κ → ℂ)
    {S : Set ℂ} (hS : S.Nonempty) {H W : ℂ → ℂ → ℂ} {c d : ℝ → ℂ}
    {lo hi : ℝ} (hle : lo ≤ hi)
    (hc : ∀ t ∈ Icc lo hi, HasDerivAt c (d t) t)
    (hH : ∀ t ∈ Icc lo hi, ∀ z ∈ S,
      HasDerivAt (fun a => H a z) (W (c t) z) (c t))
    (hAC : ∀ z ∈ S, AbsolutelyContinuousOnInterval (fun t => H (c t) z) lo hi)
    {b : ℝ → ℝ} (hb : ∀ t ∈ Icc lo hi, 0 < b t)
    (hmajorant : ∀ t ∈ Icc lo hi, ∀ z ∈ S, ‖W (c t) z‖ ≤ b t)
    (alpha : ℝ) (u : ℝ → ℂ)
    (hL : IntervalIntegrable
      (fun t => Real.sqrt (ScaleMetric.metric (b t)⁻¹ alpha (u t) (d t) (d t)))
      volume lo hi)
    {ψ : ℝ → F} {K : ℝ≥0} (hψ : LipschitzWith K ψ) {r : ℝ} (hr : 0 < r) :
    dist (fun i => distanceImage ψ r (H (c lo) '' S) (sample i))
      (fun i => distanceImage ψ r (H (c hi) '' S) (sample i)) ≤
        (K : ℝ) / r *
          ∫ t in lo..hi, Real.sqrt (ScaleMetric.metric (b t)⁻¹ alpha (u t) (d t) (d t)) := by
  exact ac_transport_distanceImage_grid_dist_le_integral sample hS
    (fun t => H (c t)) hle hL hAC
    (motion_along_path_deriv_bound hc hH
      (fun t ht z hz => response_le_graphSpeed (hb t ht) (hmajorant t ht z hz)
        alpha (u t) (d t))) hψ hr

end FractalSync.JuliaMorphology
