import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.MeanValue

/-! The observable rate along an intrinsic route composed with a traversal clock.
The caller supplies a metric-orthonormal frame at each route point and a unit
coordinate tangent. No assumption on the global chart norm is needed. -/

namespace FractalSync.JuliaRouteRates

open Set

variable {T E F : Type*}
  [NormedAddCommGroup T] [NormedSpace ℝ T]
  [NormedAddCommGroup E] [NormedSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- Clock speed multiplies the observable derivative along the route tangent. -/
theorem observable_rate {route : ℝ → E} {clock : ℝ → ℝ} {observe : E → F}
    {dObserve : E →L[ℝ] F} {t speed : ℝ} {tangent : E}
    (hRoute : HasDerivAt route tangent (clock t))
    (hClock : HasDerivAt clock speed t)
    (hObserve : HasFDerivAt observe dObserve (route (clock t))) :
    HasDerivAt (fun time => observe (route (clock time))) (speed • dObserve tangent) t :=
  (hObserve.comp_hasDerivAt (clock t) hRoute).scomp t hClock

/-- A unit tangent in an orthonormal frame gives a directional sensitivity
bounded by the operator norm of the observable derivative composed with the frame. -/
theorem intrinsic_rate_bound (dObserve : E →L[ℝ] F) (frame : T →L[ℝ] E)
    (unitTangent : T) (hUnit : ‖unitTangent‖ = 1) (speed : ℝ) :
    ‖speed • dObserve (frame unitTangent)‖ ≤ |speed| * ‖dObserve.comp frame‖ := by
  rw [norm_smul, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left
    (by simpa [hUnit] using (dObserve.comp frame).le_opNorm unitTangent) (abs_nonneg speed)

/-- A uniform composed sensitivity and clock-speed bound control finite
observable change, provided the route and observable derivatives exist
throughout the traversed interval. -/
theorem finite_observable_change {route : ℝ → E} {clock : ℝ → ℝ} {observe : E → F}
    (frame : ℝ → T →L[ℝ] E) (unitTangent : ℝ → T)
    (dObserve : ℝ → E →L[ℝ] F) (speed : ℝ → ℝ) {a b maxSpeed maxSensitivity : ℝ}
    (hab : a ≤ b) (hMaxSpeed : 0 ≤ maxSpeed)
    (hRoute : ∀ t ∈ Icc a b, HasDerivAt route (frame t (unitTangent t)) (clock t))
    (hClock : ∀ t ∈ Icc a b, HasDerivAt clock (speed t) t)
    (hObserve : ∀ t ∈ Icc a b, HasFDerivAt observe (dObserve t) (route (clock t)))
    (hUnit : ∀ t ∈ Ico a b, ‖unitTangent t‖ = 1)
    (hSpeed : ∀ t ∈ Ico a b, |speed t| ≤ maxSpeed)
    (hSensitivity : ∀ t ∈ Ico a b, ‖(dObserve t).comp (frame t)‖ ≤ maxSensitivity) :
    ‖observe (route (clock b)) - observe (route (clock a))‖ ≤
      (maxSpeed * maxSensitivity) * (b - a) := by
  refine norm_image_sub_le_of_norm_deriv_le_segment'
    (f := fun t => observe (route (clock t)))
    (f' := fun t => speed t • dObserve t (frame t (unitTangent t))) ?_ ?_ b ⟨hab, le_rfl⟩
  · exact fun t ht ↦
      (observable_rate (hRoute t ht) (hClock t ht) (hObserve t ht)).hasDerivWithinAt
  · exact fun t ht ↦
      (intrinsic_rate_bound (dObserve t) (frame t) (unitTangent t) (hUnit t ht) (speed t)).trans
        (mul_le_mul (hSpeed t ht) (hSensitivity t ht) (norm_nonneg _) hMaxSpeed)

end FractalSync.JuliaRouteRates
