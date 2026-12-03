import FractalSync.RecursiveClearance
import Mathlib.Analysis.Normed.Module.Basic

/-!
# Constructive opening of a recursive subtree

Exploratory results for issue #283. A rigid translation opens a certified
subtree ball without changing its internal morphology. The minimum shift is
optimal for this enclosing-ball certificate, not necessarily for the actual
geometry. The smooth extension is developed in `SmoothClearanceOpening`.
-/

namespace FractalSync.RecursiveArchitecture

open Set Metric
open scoped NNReal

/-- The smallest nonnegative radial translation that reaches `target`. -/
noncomputable def openingShift (target distance : ℝ) : ℝ :=
  max 0 (target - distance)

variable {E I : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Translate a whole subtree along its radial axis. Every point in its old
enclosure obtains the required camera clearance, with no shape distortion. -/
theorem rigid_opening_clearance (q x u : E) (d r R margin : ℝ)
    (hd : 0 ≤ d) (hu : ‖u‖ = 1) (hx : dist x (q + d • u) ≤ r) :
    R + margin ≤ dist (x + openingShift (r + R + margin) d • u) q := by
  have hs : 0 ≤ openingShift (r + R + margin) d := le_max_left _ _
  refine enclosed_point_clearance
    (q + d • u + openingShift (r + R + margin) d • u) _ q r R margin ?_ ?_
  case refine_2 =>
    rw [add_assoc q, ← add_smul, dist_eq_norm, add_sub_cancel_left,
      norm_smul, Real.norm_eq_abs, abs_of_nonneg (add_nonneg hd hs), hu, mul_one]
    linarith [show r + R + margin - d ≤ openingShift (r + R + margin) d
      from le_max_right _ _]
  case refine_1 => simpa only [dist_add_right] using hx

/-- The displacement of the rigid opening is exactly its scalar shift. -/
theorem openingShift_displacement (u : E) (target d : ℝ) (hu : ‖u‖ = 1) :
    ‖openingShift target d • u‖ = openingShift target d := by
  simp only [norm_smul, Real.norm_eq_abs, abs_of_nonneg (show 0 ≤ openingShift target d
    from le_max_left _ _), hu, mul_one]

/-- Exact feasibility with a translation budget. This exposes when the
opening contract requires fallback instead of silently clipping the shift. -/
theorem openingShift_budget_iff (target d budget : ℝ) (hb : 0 ≤ budget) :
    openingShift target d ≤ budget ↔ target ≤ d + budget := by
  simp only [openingShift, max_le_iff, hb, true_and, sub_le_iff_le_add']

/-- Any translation that moves the ball center outside the required radius
has at least the shift used above. This optimality is for the conservative
ball-separation certificate; it makes no claim about unoccupied parts of it. -/
theorem openingShift_minimal (q u w : E) (target d : ℝ)
    (hd : 0 ≤ d) (hu : ‖u‖ = 1) (hclear : target ≤ dist (q + d • u + w) q) :
    openingShift target d ≤ ‖w‖ := by
  apply (openingShift_budget_iff target d ‖w‖ (norm_nonneg w)).mpr
  have hnorm : dist (q + d • u + w) q ≤ d + ‖w‖ := by
    simpa only [dist_eq_norm, add_assoc q, add_sub_cancel_left, norm_smul,
      Real.norm_eq_abs, abs_of_nonneg hd, hu, mul_one] using norm_add_le (d • u) w
  exact hclear.trans hnorm

/-- Rewrite a recursive generator in translated coordinates. -/
def translationConjugate (w : E) (T : E → E) (x : E) : E := T (x - w) + w

omit [NormedSpace ℝ E] in
/-- A rigid subtree translation preserves every Lipschitz/contraction gain. -/
theorem translationConjugate_lipschitz (w : E) (T : E → E) (s : ℝ≥0)
    (hT : LipschitzWith s T) : LipschitzWith s (translationConjugate w T) := by
  refine LipschitzWith.of_dist_le_mul fun x y => ?_
  simpa only [translationConjugate, dist_add_right, dist_sub_right] using
    hT.dist_le_mul (x - w) (y - w)

omit [NormedSpace ℝ E] in
/-- Updating all local generators by conjugation moves every recursive word
by the same translation. Recursive depth introduces no extra distortion. -/
theorem foldr_translationConjugate (w : E) (T : I → E → E)
    (word : List I) (x : E) :
    word.foldr (fun i y => translationConjugate w (T i) y) (x + w) =
      word.foldr (fun i y => T i y) x + w := by
  induction word with
  | nil => rfl
  | cons i word ih =>
    simp only [List.foldr_cons, ih]
    simp only [translationConjugate, add_sub_cancel_right]

omit [NormedSpace ℝ E] in
/-- Distances between any two descendants are unchanged, including words of
different depths. This is exact shape preservation, not a distortion estimate. -/
theorem recursive_translation_preserves_dist (w : E) (T : I → E → E)
    (word₁ word₂ : List I) (x y : E) :
    dist (word₁.foldr (fun i z => translationConjugate w (T i) z) (x + w))
      (word₂.foldr (fun i z => translationConjugate w (T i) z) (y + w)) =
    dist (word₁.foldr (fun i z => T i z) x) (word₂.foldr (fun i z => T i z) y) := by
  simp only [foldr_translationConjugate, dist_add_right]

end FractalSync.RecursiveArchitecture
