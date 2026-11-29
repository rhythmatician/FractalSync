import FractalSync.RecursiveVisibility

/-!
# Certified reuse of a moving view-plane test

Issue #283. A conservative culling decision can be reused while a bound on
geometry/camera motion, rotation of the view plane, and plane-offset motion
fits inside its old margin. Centers below are camera-relative coordinates.
The radius bounds the entire subtree throughout the certified interval.
-/

namespace FractalSync.RecursiveVisibility

open Set Metric
open scoped NNReal

variable {World Plane : Type*} [NormedAddCommGroup World] [NormedSpace ℝ World]

/-- A time-varying plane stays separating over a certified time neighborhood.
`V` bounds camera-relative center motion, `W` bounds plane-normal motion in
operator norm, and `U` bounds its threshold motion. `R` bounds the sampled
center, so camera rotation has the necessary distance-dependent charge. -/
theorem temporal_plane_separation
    (center : ℝ → World) (plane : ℝ → World →L[ℝ] ℝ) (threshold : ℝ → ℝ)
    (V W U : ℝ≥0) (hc : LipschitzWith V center)
    (hp : LipschitzWith W plane) (hb : LipschitzWith U threshold)
    (sample t radius timeRadius K R : ℝ) (hr : 0 ≤ radius)
    (hnear : dist t sample ≤ timeRadius) (hK : ‖plane t‖ ≤ K)
    (hR : ‖center sample‖ ≤ R)
    (hmargin : plane sample (center sample) + K * radius +
      (K * V + W * R + U) * timeRadius < threshold sample) :
    plane t (center t) + ‖plane t‖ * radius < threshold t := by
  have htime : 0 ≤ timeRadius := dist_nonneg.trans hnear
  have hrot : ‖plane t - plane sample‖ ≤ (W : ℝ) * timeRadius :=
    hp.dist_le_mul_of_le hnear
  have hmove : ‖plane t‖ * dist (center t) (center sample) ≤
      K * ((V : ℝ) * timeRadius) :=
    mul_le_mul hK (hc.dist_le_mul_of_le hnear) dist_nonneg ((norm_nonneg _).trans hK)
  have hrotate : ‖plane t - plane sample‖ * ‖center sample‖ ≤
      ((W : ℝ) * timeRadius) * R :=
    mul_le_mul hrot hR (norm_nonneg _) (mul_nonneg W.2 htime)
  have hthreshold : |threshold t - threshold sample| ≤ (U : ℝ) * timeRadius :=
    hb.dist_le_mul_of_le hnear
  nlinarith [(abs_le.mp ((linear_apply_perturbation (plane t) (plane sample)
    (center t) (center sample)).trans (add_le_add hmove hrotate))).2,
    (abs_le.mp hthreshold).1, mul_le_mul_of_nonneg_right hK hr]

/-- Full camera-relative culling with separate world-center and camera speed
budgets. One sampled separating plane excludes the entire current subtree ball
from the current view; changing orientation and offsets are both charged. -/
theorem temporal_viewVolume_exclusion
    (center camera : ℝ → World) (planes : ℝ → Plane → World →L[ℝ] ℝ)
    (threshold : ℝ → Plane → ℝ) (j : Plane) (Vc Vq W U : ℝ≥0)
    (hc : LipschitzWith Vc center) (hq : LipschitzWith Vq camera)
    (hp : LipschitzWith W (fun t => planes t j))
    (hb : LipschitzWith U (fun t => threshold t j))
    (sample t radius timeRadius K R : ℝ) (hr : 0 ≤ radius)
    (hnear : dist t sample ≤ timeRadius) (hK : ‖planes t j‖ ≤ K)
    (hR : ‖center sample - camera sample‖ ≤ R)
    (hmargin : planes sample j (center sample - camera sample) + K * radius +
      (K * ((Vc : ℝ) + Vq) + W * R + U) * timeRadius < threshold sample j) :
    ∀ x ∈ closedBall (center t) radius,
      x - camera t ∉ viewVolume (planes t) (threshold t) := by
  have hsep := temporal_plane_separation (fun t => center t - camera t)
    (fun t => planes t j) (fun t => threshold t j) (Vc + Vq) W U
    (hc.sub hq) hp hb sample t radius timeRadius K R hr hnear hK hR hmargin
  exact fun x hx => Set.disjoint_left.mp
    (closedBall_disjoint_viewVolume (planes t) (threshold t)
      (center t - camera t) radius j hsep)
    (by simpa only [mem_closedBall, dist_sub_right] using hx)

/-- The reusable culling certificate covers the closure of every finite
recursive primitive, using only generator-level enclosure premises at the
queried time. Infinite address limits in that closure are covered as well. -/
theorem temporal_recursive_viewVolume_exclusion {I : Type*}
    (T : I → World → World) (gain : I → ℝ≥0) (seed : Set World)
    (center camera : ℝ → World) (planes : ℝ → Plane → World →L[ℝ] ℝ)
    (threshold : ℝ → Plane → ℝ) (j : Plane) (Vc Vq W U : ℝ≥0)
    (hc : LipschitzWith Vc center) (hq : LipschitzWith Vq camera)
    (hp : LipschitzWith W (fun t => planes t j))
    (hb : LipschitzWith U (fun t => threshold t j))
    (sample t radius timeRadius K R : ℝ) (hr : 0 ≤ radius)
    (hnear : dist t sample ≤ timeRadius) (hK : ‖planes t j‖ ≤ K)
    (hR : ‖center sample - camera sample‖ ≤ R)
    (hseed : seed ⊆ closedBall (center t) radius)
    (hT : ∀ i, LipschitzWith (gain i) (T i))
    (hbudget : ∀ i, (gain i : ℝ) * radius + dist (T i (center t)) (center t) ≤ radius)
    (hmargin : planes sample j (center sample - camera sample) + K * radius +
      (K * ((Vc : ℝ) + Vq) + W * R + U) * timeRadius < threshold sample j) :
    ∀ x ∈ closure (⋃ word : List I,
      (fun x => word.foldr (fun i y => T i y) x) '' seed),
      x - camera t ∉ viewVolume (planes t) (threshold t) := by
  exact fun x hx => temporal_viewVolume_exclusion center camera planes threshold j
    Vc Vq W U hc hq hp hb sample t radius timeRadius K R hr hnear hK hR hmargin
    x (FractalSync.RecursiveArchitecture.recursive_closure_enclosure T gain
      (center t) radius seed hseed hT hbudget hx)

end FractalSync.RecursiveVisibility
