import Mathlib.LinearAlgebra.Determinant
import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.CrossProduct
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination

/-!
# The odd-dimensional obstruction to a single tangent-space quarter-turn

Issue #283 proposes preserving a two-dimensional morphology map while flying in
three dimensions. A real linear map whose square is minus the identity cannot
exist on an odd-dimensional space. This obstructs carrying the existing surface
quarter-turn to the *entire* three-dimensional tangent space. It does not forbid
phase in a chosen plane, a frame-dependent heading angle, or musical phase.
-/

namespace FractalSync.RecursiveFlightGesture

open scoped Matrix

/-- No odd-dimensional real vector space has a linear complex structure. -/
theorem no_odd_quarterTurn {V : Type*} [AddCommGroup V] [Module ℝ V]
    [FiniteDimensional ℝ V] (hodd : Odd (Module.finrank ℝ V))
    (J : V →ₗ[ℝ] V) : J.comp J ≠ -LinearMap.id := by
  intro h
  have hdet := congrArg (fun T : V →ₗ[ℝ] V => LinearMap.det T) h
  simp only [LinearMap.det_comp, ← neg_one_smul ℝ (LinearMap.id : V →ₗ[ℝ] V),
    LinearMap.det_smul, LinearMap.det_id, mul_one, hodd.neg_one_pow] at hdet
  nlinarith [sq_nonneg (LinearMap.det J)]

/-- In particular, a linear quarter-turn cannot square to minus identity on
all three coordinate directions at once. -/
theorem no_three_dimensional_quarterTurn (J : (Fin 3 → ℝ) →ₗ[ℝ] (Fin 3 → ℝ)) :
    J.comp J ≠ -LinearMap.id := by
  apply no_odd_quarterTurn
  norm_num [Module.finrank_pi, Nat.odd_iff]

/-- Cross with a selected heading. Its kernel includes that heading, so it is
not a quarter-turn on the full three-dimensional tangent space. -/
noncomputable def headingQuarterTurn (n : Fin 3 → ℝ) :
    (Fin 3 → ℝ) →ₗ[ℝ] (Fin 3 → ℝ) := crossProduct n

/-- A unit heading does determine a valid square-minus-identity operation on
its perpendicular plane. -/
theorem headingQuarterTurn_square (n v : Fin 3 → ℝ)
    (hn : n ⬝ᵥ n = 1) (hv : n ⬝ᵥ v = 0) :
    headingQuarterTurn n (headingQuarterTurn n v) = -v := by
  simp only [headingQuarterTurn, cross_cross_eq_smul_sub_smul', hv, hn,
    zero_smul, one_smul, zero_sub]

/-- Crossing with a heading preserves the perpendicular-plane constraint. -/
theorem headingQuarterTurn_perpendicular (n v : Fin 3 → ℝ) :
    n ⬝ᵥ headingQuarterTurn n v = 0 := by
  exact dot_self_cross n v

/-- The axial direction is annihilated, displaying the missing third direction
in the selected-plane construction. -/
theorem headingQuarterTurn_axis (n : Fin 3 → ℝ) : headingQuarterTurn n n = 0 := by
  exact cross_self n

/-- On the selected perpendicular plane, the cross-product quarter-turn
preserves Euclidean squared length. -/
theorem headingQuarterTurn_length (n v : Fin 3 → ℝ)
    (hn : n ⬝ᵥ n = 1) (hv : n ⬝ᵥ v = 0) :
    headingQuarterTurn n v ⬝ᵥ headingQuarterTurn n v = v ⬝ᵥ v := by
  simp only [headingQuarterTurn, cross_dot_cross, hn, hv, one_mul, zero_mul, sub_zero]

/-- The actual linear subspace perpendicular to the chosen heading. -/
noncomputable def headingPlane (n : Fin 3 → ℝ) : Submodule ℝ (Fin 3 → ℝ) :=
  LinearMap.ker (dotProductBilin ℝ ℝ n)

/-- The cross-product map restricted to its invariant perpendicular plane. -/
noncomputable def planeQuarterTurn (n : Fin 3 → ℝ) :
    headingPlane n →ₗ[ℝ] headingPlane n :=
  (headingQuarterTurn n).restrict (fun v _ => headingQuarterTurn_perpendicular n v)

/-- The bundled plane endomorphism has exactly the same square as the existing
surface quarter-turn, after a unit heading has been selected. -/
theorem planeQuarterTurn_square (n : Fin 3 → ℝ) (hn : n ⬝ᵥ n = 1) :
    (planeQuarterTurn n).comp (planeQuarterTurn n) = -LinearMap.id := by
  exact LinearMap.ext fun v => Subtype.ext (headingQuarterTurn_square n v hn v.property)

/-- A unit heading selects an actual two-dimensional plane. -/
theorem headingPlane_finrank (n : Fin 3 → ℝ) (hn : n ⬝ᵥ n = 1) :
    Module.finrank ℝ (headingPlane n) = 2 := by
  have hsurj : Function.Surjective (dotProductBilin ℝ ℝ n) := by
    intro a
    exact ⟨a • n, by simp [dotProductBilin, hn]⟩
  have hrank := (dotProductBilin ℝ ℝ n).finrank_range_add_finrank_ker
  have hrange : LinearMap.range (dotProductBilin ℝ ℝ n) = (⊤ : Submodule ℝ ℝ) :=
    LinearMap.range_eq_top.mpr hsurj
  rw [hrange] at hrank
  simp only [finrank_top, Module.finrank_self, Module.finrank_pi, Fintype.card_fin] at hrank
  change 1 + Module.finrank ℝ (headingPlane n) = 3 at hrank
  omega

/-- Rodrigues rotation in circle coordinates `a = cos theta`, `b = sin theta`.
The axial correction is needed for arbitrary three-dimensional velocities. -/
noncomputable def axisRotation (n : Fin 3 → ℝ) (a b : ℝ) :
    (Fin 3 → ℝ) →ₗ[ℝ] (Fin 3 → ℝ) :=
  a • LinearMap.id + b • headingQuarterTurn n +
    (1 - a) • (dotProductBilin ℝ ℝ n).smulRight n

/-- Rotation about the selected heading preserves the axial velocity component. -/
theorem axisRotation_axial_component (n v : Fin 3 → ℝ) (a b : ℝ)
    (hn : n ⬝ᵥ n = 1) : n ⬝ᵥ axisRotation n a b v = n ⬝ᵥ v := by
  simp only [axisRotation, LinearMap.add_apply, LinearMap.smul_apply,
    LinearMap.id_apply, LinearMap.smulRight_apply, dotProductBilin_apply_apply,
    dotProduct_add, dotProduct_smul, headingQuarterTurn, dot_self_cross, hn,
    smul_eq_mul]
  ring

/-- Circle-valued Rodrigues controls preserve the full three-dimensional
Euclidean squared speed, including its axial component. -/
theorem axisRotation_preserves_squared_speed (n v : Fin 3 → ℝ) (a b : ℝ)
    (hn : n ⬝ᵥ n = 1) (hab : a ^ 2 + b ^ 2 = 1) :
    axisRotation n a b v ⬝ᵥ axisRotation n a b v = v ⬝ᵥ v := by
  simp only [axisRotation, LinearMap.add_apply, LinearMap.smul_apply,
    LinearMap.id_apply, LinearMap.smulRight_apply, dotProductBilin_apply_apply,
    dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct,
    headingQuarterTurn, cross_dot_cross, dot_self_cross, dot_cross_self,
    dotProduct_comm (n ⨯₃ v) n, dotProduct_comm (n ⨯₃ v) v,
    dotProduct_comm v n, hn, smul_eq_mul]
  linear_combination (v ⬝ᵥ v - (n ⬝ᵥ v) ^ 2) * hab

end FractalSync.RecursiveFlightGesture
