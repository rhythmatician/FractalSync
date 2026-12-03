import Mathlib.Analysis.Calculus.FDeriv.Mul

namespace FractalSync.JuliaEffectPersistence

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Covector drift acts on the current heading, while heading drift acts through
the reference covector. Both headings and covectors must be given in a common frame. -/
theorem effect_drift (L₀ L : E →L[ℝ] ℝ) (v₀ v : E) :
    |L v - L₀ v₀| ≤ ‖L - L₀‖ * ‖v‖ + ‖L₀‖ * ‖v - v₀‖ := by
  have h : L v - L₀ v₀ = (L - L₀) v + L₀ (v - v₀) := by
    simp only [ContinuousLinearMap.sub_apply, map_sub]
    ring
  rw [h, ← Real.norm_eq_abs]
  exact (norm_add_le _ _).trans
    (add_le_add ((L - L₀).le_opNorm v) (L₀.le_opNorm (v - v₀)))

/-- A measured bound on covector drift and a bound on heading error give a
uniform rate error when the current speed is capped. -/
theorem effect_drift_of_bounds {L₀ L : E →L[ℝ] ℝ} {v₀ v : E} {δ η S : ℝ}
    (hδ : ‖L - L₀‖ ≤ δ) (hη : ‖v - v₀‖ ≤ η) (hS : ‖v‖ ≤ S) :
    |L v - L₀ v₀| ≤ δ * S + ‖L₀‖ * η :=
  (effect_drift L₀ L v₀ v).trans
    (add_le_add (mul_le_mul hδ hS (norm_nonneg _) ((norm_nonneg _).trans hδ))
      (mul_le_mul_of_nonneg_left hη (norm_nonneg _)))

/-- The heading isolates the intended effect at the anchor. The resulting
leakage ceiling and signed intended-response floor apply pointwise wherever
the same drift, heading error, and speed bounds hold. -/
theorem isolated_heading_of_bounds {suppressed₀ suppressed intended₀ intended : E →L[ℝ] ℝ}
    {v₀ v : E} {δsuppressed δintended η S : ℝ}
    (hiso : suppressed₀ v₀ = 0)
    (hsuppressed : ‖suppressed - suppressed₀‖ ≤ δsuppressed)
    (hintended : ‖intended - intended₀‖ ≤ δintended)
    (hη : ‖v - v₀‖ ≤ η) (hS : ‖v‖ ≤ S) :
    |suppressed v| ≤ δsuppressed * S + ‖suppressed₀‖ * η ∧
      intended₀ v₀ - (δintended * S + ‖intended₀‖ * η) ≤ intended v := by
  constructor
  · simpa only [hiso, sub_zero] using effect_drift_of_bounds hsuppressed hη hS
  · have h := (abs_le.mp (effect_drift_of_bounds hintended hη hS)).1
    linarith

end FractalSync.JuliaEffectPersistence
