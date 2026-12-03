import FractalSync.Analysis.ACVectorFTC
import FractalSync.JuliaDistanceImage

/-!
# Whole-set transport from actual path derivatives

A labelled motion whose point trajectories are absolutely continuous and
have one integrable speed bound transports the entire labelled set by at
most the integral of that bound in Hausdorff distance. The conclusions also
control the explicit distance-field image from `JuliaDistanceImage`.

The motion, absolute continuity, and uniform almost-everywhere derivative
bound are analytic provider hypotheses. This module does not construct a
holomorphic motion or identify either endpoint set with a Julia set.
-/

namespace FractalSync.JuliaMorphology

open Set MeasureTheory
open scoped NNReal

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]

/-- The finite-dimensional AC fundamental theorem integrates a bound on
the actual derivative into an endpoint displacement bound. -/
theorem ac_point_dist_le_integral {γ : ℝ → E} {a b : ℝ} (hab : a ≤ b)
    (hγ : AbsolutelyContinuousOnInterval γ a b) {speed : ℝ → ℝ}
    (hspeed : IntervalIntegrable speed volume a b)
    (hderiv : ∀ᵐ t ∂volume.restrict (Icc a b), ‖deriv γ t‖ ≤ speed t) :
    dist (γ a) (γ b) ≤ ∫ t in a..b, speed t := by
  rw [dist_eq_norm', ← hγ.integral_deriv_eq_sub_vector]
  apply (intervalIntegral.norm_integral_le_integral_norm hab).trans
  exact intervalIntegral.integral_mono_ae_restrict hab
    hγ.intervalIntegrable_deriv_vector.norm hspeed hderiv

/-- Every label supplies a correspondence in both directions; the resulting
extended Hausdorff estimate is derived from the actual point derivatives. -/
theorem ac_transport_hausdorffEdist_le_integral {ι : Type*} (S : Set ι)
    (motion : ℝ → ι → E) {a b : ℝ} (hab : a ≤ b) {speed : ℝ → ℝ}
    (hspeed : IntervalIntegrable speed volume a b)
    (hAC : ∀ z ∈ S, AbsolutelyContinuousOnInterval (fun t => motion t z) a b)
    (hderiv : ∀ z ∈ S, ∀ᵐ t ∂volume.restrict (Icc a b),
      ‖deriv (fun u => motion u z) t‖ ≤ speed t) :
    EMetric.hausdorffEdist (motion a '' S) (motion b '' S) ≤
      ENNReal.ofReal (∫ t in a..b, speed t) := by
  have hpoint : ∀ z ∈ S, dist (motion a z) (motion b z) ≤ ∫ t in a..b, speed t :=
    fun z hz => ac_point_dist_le_integral hab (hAC z hz) hspeed (hderiv z hz)
  apply EMetric.hausdorffEdist_le_of_mem_edist
  · rintro x ⟨z, hz, rfl⟩
    refine ⟨motion b z, mem_image_of_mem (motion b) hz, ?_⟩
    simpa only [edist_dist] using ENNReal.ofReal_le_ofReal (hpoint z hz)
  · rintro x ⟨z, hz, rfl⟩
    refine ⟨motion a z, mem_image_of_mem (motion a) hz, ?_⟩
    simpa only [edist_dist, dist_comm] using ENNReal.ofReal_le_ofReal (hpoint z hz)

/-- Uniform integrable point speed also certifies that the Hausdorff
edistance is finite, without requiring bounded endpoint sets. -/
theorem ac_transport_hausdorffEdist_ne_top {ι : Type*} (S : Set ι)
    (motion : ℝ → ι → E) {a b : ℝ} (hab : a ≤ b) {speed : ℝ → ℝ}
    (hspeed : IntervalIntegrable speed volume a b)
    (hAC : ∀ z ∈ S, AbsolutelyContinuousOnInterval (fun t => motion t z) a b)
    (hderiv : ∀ z ∈ S, ∀ᵐ t ∂volume.restrict (Icc a b),
      ‖deriv (fun u => motion u z) t‖ ≤ speed t) :
    EMetric.hausdorffEdist (motion a '' S) (motion b '' S) ≠ ⊤ := by
  exact ne_top_of_le_ne_top ENNReal.ofReal_ne_top
    (ac_transport_hausdorffEdist_le_integral S motion hab hspeed hAC hderiv)

/-- For a nonempty labelled set, the real Hausdorff distance is bounded by
the integrated common derivative bound. -/
theorem ac_transport_hausdorffDist_le_integral {ι : Type*} {S : Set ι}
    (hS : S.Nonempty) (motion : ℝ → ι → E) {a b : ℝ} (hab : a ≤ b)
    {speed : ℝ → ℝ} (hspeed : IntervalIntegrable speed volume a b)
    (hAC : ∀ z ∈ S, AbsolutelyContinuousOnInterval (fun t => motion t z) a b)
    (hderiv : ∀ z ∈ S, ∀ᵐ t ∂volume.restrict (Icc a b),
      ‖deriv (fun u => motion u z) t‖ ≤ speed t) :
    Metric.hausdorffDist (motion a '' S) (motion b '' S) ≤ ∫ t in a..b, speed t := by
  obtain ⟨z, hz⟩ := hS
  exact ENNReal.toReal_le_of_le_ofReal
    (dist_nonneg.trans (ac_point_dist_le_integral hab (hAC z hz) hspeed (hderiv z hz)))
    (ac_transport_hausdorffEdist_le_integral S motion hab hspeed hAC hderiv)

/-- The derivative-derived whole-set estimate controls the distance field
uniformly over all observation points. -/
theorem ac_transport_infDist_dist_le_integral {ι : Type*} {S : Set ι}
    (hS : S.Nonempty) (motion : ℝ → ι → E) {a b : ℝ} (hab : a ≤ b)
    {speed : ℝ → ℝ} (hspeed : IntervalIntegrable speed volume a b)
    (hAC : ∀ z ∈ S, AbsolutelyContinuousOnInterval (fun t => motion t z) a b)
    (hderiv : ∀ z ∈ S, ∀ᵐ t ∂volume.restrict (Icc a b),
      ‖deriv (fun u => motion u z) t‖ ≤ speed t) (x : E) :
    dist (Metric.infDist x (motion a '' S)) (Metric.infDist x (motion b '' S)) ≤
      ∫ t in a..b, speed t := by
  exact (infDist_dist_le_hausdorffDist
    (ac_transport_hausdorffEdist_ne_top S motion hab hspeed hAC hderiv) x).trans
    (ac_transport_hausdorffDist_le_integral hS motion hab hspeed hAC hderiv)

/-- A common bound on actual trajectory derivatives gives the explicit
pixel change estimate `K / r` times its integral. -/
theorem ac_transport_distanceImage_dist_le_integral {ι F : Type*} [PseudoMetricSpace F]
    {S : Set ι} (hS : S.Nonempty) (motion : ℝ → ι → E) {a b : ℝ} (hab : a ≤ b)
    {speed : ℝ → ℝ} (hspeed : IntervalIntegrable speed volume a b)
    (hAC : ∀ z ∈ S, AbsolutelyContinuousOnInterval (fun t => motion t z) a b)
    (hderiv : ∀ z ∈ S, ∀ᵐ t ∂volume.restrict (Icc a b),
      ‖deriv (fun u => motion u z) t‖ ≤ speed t)
    {ψ : ℝ → F} {K : ℝ≥0} (hψ : LipschitzWith K ψ) {r : ℝ} (hr : 0 < r) (x : E) :
    dist (distanceImage ψ r (motion a '' S) x) (distanceImage ψ r (motion b '' S) x) ≤
      (K : ℝ) / r * ∫ t in a..b, speed t := by
  exact (distanceImage_dist_le_hausdorffDist
    (ac_transport_hausdorffEdist_ne_top S motion hab hspeed hAC hderiv) hψ hr x).trans
    (mul_le_mul_of_nonneg_left
      (ac_transport_hausdorffDist_le_integral hS motion hab hspeed hAC hderiv)
      (div_nonneg K.2 hr.le))

/-- Sampling the distance-field renderer on any finite grid preserves the
same derivative-derived bound in the maximum pixel-distance metric. -/
theorem ac_transport_distanceImage_grid_dist_le_integral {ι κ F : Type*}
    [Fintype κ] [PseudoMetricSpace F] (sample : κ → E) {S : Set ι} (hS : S.Nonempty)
    (motion : ℝ → ι → E) {a b : ℝ} (hab : a ≤ b)
    {speed : ℝ → ℝ} (hspeed : IntervalIntegrable speed volume a b)
    (hAC : ∀ z ∈ S, AbsolutelyContinuousOnInterval (fun t => motion t z) a b)
    (hderiv : ∀ z ∈ S, ∀ᵐ t ∂volume.restrict (Icc a b),
      ‖deriv (fun u => motion u z) t‖ ≤ speed t)
    {ψ : ℝ → F} {K : ℝ≥0} (hψ : LipschitzWith K ψ) {r : ℝ} (hr : 0 < r) :
    dist (fun i => distanceImage ψ r (motion a '' S) (sample i))
      (fun i => distanceImage ψ r (motion b '' S) (sample i)) ≤
        (K : ℝ) / r * ∫ t in a..b, speed t := by
  exact (distanceImage_grid_dist_le_hausdorffDist sample
    (ac_transport_hausdorffEdist_ne_top S motion hab hspeed hAC hderiv) hψ hr).trans
    (mul_le_mul_of_nonneg_left
      (ac_transport_hausdorffDist_le_integral hS motion hab hspeed hAC hderiv)
      (div_nonneg K.2 hr.le))

end FractalSync.JuliaMorphology
