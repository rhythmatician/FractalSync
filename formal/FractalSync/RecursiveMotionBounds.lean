import FractalSync.GestureExecution
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# Actual finite-recursion motion jets and uniform depth bounds

Each affine generator has actual first and second time derivatives.
Composing such generators transports a seed's certified position, velocity,
and acceleration. Uniform contractivity bounds the resulting motion at every
finite recursion depth. No derivative of an infinite-address limit is claimed.
-/

namespace FractalSync.RecursiveArchitecture

/-- A curve together with its actual first two time derivatives. -/
structure MotionCurve (E : Type*) [NormedAddCommGroup E] [NormedSpace ℝ E] where
  position : ℝ → E
  velocity : ℝ → E
  acceleration : ℝ → E
  hasVelocity : ∀ t, HasDerivAt position (velocity t) t
  hasAcceleration : ∀ t, HasDerivAt velocity (acceleration t) t

variable {E I : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Transport a certified motion curve through a changing affine map.
The cross term appears twice in acceleration, from the two product rules. -/
noncomputable def affineMotionCurve (A : MotionCurve (E →L[ℝ] E))
    (b x : MotionCurve E) : MotionCurve E where
  position t := A.position t (x.position t) + b.position t
  velocity t := A.velocity t (x.position t) + A.position t (x.velocity t) + b.velocity t
  acceleration t := A.acceleration t (x.position t) + A.velocity t (x.velocity t) +
    (A.velocity t (x.velocity t) + A.position t (x.acceleration t)) + b.acceleration t
  hasVelocity t := ((A.hasVelocity t).clm_apply (x.hasVelocity t)).add (b.hasVelocity t)
  hasAcceleration t := by
    exact (((A.hasAcceleration t).clm_apply (x.hasVelocity t)).add
      ((A.hasVelocity t).clm_apply (x.hasAcceleration t))).add (b.hasAcceleration t)

/-- The genuine product-rule acceleration has two mixed derivative terms. -/
theorem affineMotionCurve_acceleration_bound (A : MotionCurve (E →L[ℝ] E))
    (b x : MotionCurve E) (t s L M F R V C : ℝ)
    (hA : ‖A.position t‖ ≤ s) (hA' : ‖A.velocity t‖ ≤ L)
    (hA'' : ‖A.acceleration t‖ ≤ M) (hb'' : ‖b.acceleration t‖ ≤ F)
    (hx : ‖x.position t‖ ≤ R) (hx' : ‖x.velocity t‖ ≤ V)
    (hx'' : ‖x.acceleration t‖ ≤ C) :
    ‖(affineMotionCurve A b x).acceleration t‖ ≤ M * R + 2 * L * V + s * C + F := by
  have hsecond : ‖A.acceleration t (x.position t)‖ ≤ M * R :=
    ((A.acceleration t).le_opNorm (x.position t)).trans
      (mul_le_mul hA'' hx (norm_nonneg _) ((norm_nonneg _).trans hA''))
  have hmixed : ‖A.velocity t (x.velocity t)‖ ≤ L * V :=
    ((A.velocity t).le_opNorm (x.velocity t)).trans
      (mul_le_mul hA' hx' (norm_nonneg _) ((norm_nonneg _).trans hA'))
  have hlinear : ‖A.position t (x.acceleration t)‖ ≤ s * C :=
    ((A.position t).le_opNorm (x.acceleration t)).trans
      (mul_le_mul hA hx'' (norm_nonneg _) ((norm_nonneg _).trans hA))
  change ‖A.acceleration t (x.position t) + A.velocity t (x.velocity t) +
    (A.velocity t (x.velocity t) + A.position t (x.acceleration t)) + b.acceleration t‖ ≤ _
  linarith [norm_add_le
      (A.acceleration t (x.position t) + A.velocity t (x.velocity t) +
        (A.velocity t (x.velocity t) + A.position t (x.acceleration t))) (b.acceleration t),
    norm_add_le (A.acceleration t (x.position t) + A.velocity t (x.velocity t))
      (A.velocity t (x.velocity t) + A.position t (x.acceleration t)),
    norm_add_le (A.acceleration t (x.position t)) (A.velocity t (x.velocity t)),
    norm_add_le (A.velocity t (x.velocity t)) (A.position t (x.acceleration t))]

theorem affineMotionCurve_position_bound (A : MotionCurve (E →L[ℝ] E))
    (b x : MotionCurve E) (t s B R : ℝ)
    (hA : ‖A.position t‖ ≤ s) (hb : ‖b.position t‖ ≤ B)
    (hx : ‖x.position t‖ ≤ R) :
    ‖(affineMotionCurve A b x).position t‖ ≤ s * R + B := by
  exact (norm_add_le _ _).trans (add_le_add
    (((A.position t).le_opNorm (x.position t)).trans
      (mul_le_mul hA hx (norm_nonneg _) ((norm_nonneg _).trans hA))) hb)

theorem affineMotionCurve_velocity_bound (A : MotionCurve (E →L[ℝ] E))
    (b x : MotionCurve E) (t s L D R V : ℝ)
    (hA : ‖A.position t‖ ≤ s) (hA' : ‖A.velocity t‖ ≤ L)
    (hb' : ‖b.velocity t‖ ≤ D) (hx : ‖x.position t‖ ≤ R)
    (hx' : ‖x.velocity t‖ ≤ V) :
    ‖(affineMotionCurve A b x).velocity t‖ ≤ L * R + s * V + D := by
  have hfirst : ‖A.velocity t (x.position t)‖ ≤ L * R :=
    ((A.velocity t).le_opNorm (x.position t)).trans
      (mul_le_mul hA' hx (norm_nonneg _) ((norm_nonneg _).trans hA'))
  have hlinear : ‖A.position t (x.velocity t)‖ ≤ s * V :=
    ((A.position t).le_opNorm (x.velocity t)).trans
      (mul_le_mul hA hx' (norm_nonneg _) ((norm_nonneg _).trans hA))
  exact (norm_add_le _ _).trans (add_le_add
    ((norm_add_le _ _).trans (add_le_add hfirst hlinear)) hb')

/-- A static seed with its two zero derivatives. -/
noncomputable def constantMotion (x : E) : MotionCurve E where
  position _ := x
  velocity _ := 0
  acceleration _ := 0
  hasVelocity t := hasDerivAt_const t x
  hasAcceleration t := hasDerivAt_const t 0

/-- A finite affine address, carrying its actual derivatives at every time. -/
noncomputable def recursiveMotion (A : I → MotionCurve (E →L[ℝ] E))
    (b : I → MotionCurve E) (word : List I) (seed : MotionCurve E) : MotionCurve E :=
  word.foldr (fun i x => affineMotionCurve (A i) (b i) x) seed

/-- The carried position is exactly the ordinary affine word evaluation. -/
theorem recursiveMotion_position (A : I → MotionCurve (E →L[ℝ] E))
    (b : I → MotionCurve E) (word : List I) (seed : MotionCurve E) (t : ℝ) :
    (recursiveMotion A b word seed).position t =
      word.foldr (fun i x => (A i).position t x + (b i).position t) (seed.position t) := by
  induction word with
  | nil => rfl
  | cons i word ih =>
    exact congrArg (fun x => (A i).position t x + (b i).position t) ih

/-- Actual derivative of the literal affine recursion, not a supplied
velocity recurrence disconnected from geometry. -/
theorem hasDerivAt_recursiveMotion (A : I → MotionCurve (E →L[ℝ] E))
    (b : I → MotionCurve E) (word : List I) (seed : MotionCurve E) (t : ℝ) :
    HasDerivAt (fun s => word.foldr
      (fun i x => (A i).position s x + (b i).position s) (seed.position s))
      ((recursiveMotion A b word seed).velocity t) t := by
  exact (funext (recursiveMotion_position A b word seed)) ▸
    (recursiveMotion A b word seed).hasVelocity t

/-- Actual second derivative of the literal finite recursive geometry. -/
theorem hasDerivAt_deriv_recursiveMotion (A : I → MotionCurve (E →L[ℝ] E))
    (b : I → MotionCurve E) (word : List I) (seed : MotionCurve E) (t : ℝ) :
    HasDerivAt (deriv (fun s => word.foldr
      (fun i x => (A i).position s x + (b i).position s) (seed.position s)))
      ((recursiveMotion A b word seed).acceleration t) t := by
  exact (funext (fun s => (hasDerivAt_recursiveMotion A b word seed s).deriv)).symm ▸
    (recursiveMotion A b word seed).hasAcceleration t

/-- A closed position/velocity/acceleration budget is inherited by every
finite word, without a depth-dependent constant. The inequalities are checked
on the generators, while the conclusion concerns their actual composition. -/
theorem recursiveMotion_preserves_bounds (A : I → MotionCurve (E →L[ℝ] E))
    (b : I → MotionCurve E) (seed : MotionCurve E) (t s L M B D F R V C : ℝ)
    (hA : ∀ i, ‖(A i).position t‖ ≤ s ∧ ‖(A i).velocity t‖ ≤ L ∧
      ‖(A i).acceleration t‖ ≤ M)
    (hb : ∀ i, ‖(b i).position t‖ ≤ B ∧ ‖(b i).velocity t‖ ≤ D ∧
      ‖(b i).acceleration t‖ ≤ F)
    (hR : s * R + B ≤ R) (hV : L * R + s * V + D ≤ V)
    (hC : M * R + 2 * L * V + s * C + F ≤ C)
    (hseed : ‖seed.position t‖ ≤ R ∧ ‖seed.velocity t‖ ≤ V ∧
      ‖seed.acceleration t‖ ≤ C) (word : List I) :
    ‖(recursiveMotion A b word seed).position t‖ ≤ R ∧
      ‖(recursiveMotion A b word seed).velocity t‖ ≤ V ∧
      ‖(recursiveMotion A b word seed).acceleration t‖ ≤ C := by
  induction word with
  | nil => exact hseed
  | cons i word ih =>
    exact ⟨(affineMotionCurve_position_bound (A i) (b i) (recursiveMotion A b word seed)
        t s B R (hA i).1 (hb i).1 ih.1).trans hR,
      (affineMotionCurve_velocity_bound (A i) (b i) (recursiveMotion A b word seed)
        t s L D R V (hA i).1 (hA i).2.1 (hb i).2.1 ih.1 ih.2.1).trans hV,
      (affineMotionCurve_acceleration_bound (A i) (b i) (recursiveMotion A b word seed)
        t s L M F R V C (hA i).1 (hA i).2.1 (hA i).2.2 (hb i).2.2
        ih.1 ih.2.1 ih.2.2).trans hC⟩

/-- Uniform velocity budget for affine recursion with contraction gain `s`. -/
noncomputable def recursiveVelocityBudget (s L R D : ℝ) : ℝ :=
  (L * R + D) / (1 - s)

/-- Uniform acceleration budget, including both mixed derivative terms. -/
noncomputable def recursiveAccelerationBudget (s L M R D F : ℝ) : ℝ :=
  (M * R + 2 * L * recursiveVelocityBudget s L R D + F) / (1 - s)

/-- Scalar fixed-point identity used to close each depth-independent budget. -/
theorem motionBudget_balance (s load : ℝ) (hs : s < 1) :
    s * (load / (1 - s)) + load = load / (1 - s) := by
  field_simp [(sub_pos.mpr hs).ne']
  ring

/-- Explicit contractivity-derived bounds for every finite depth and every
address. Actual generator derivatives and seed jets are the premises; no
position, velocity, or acceleration bound of the composed tree is assumed. -/
theorem recursiveMotion_uniform_bounds (A : I → MotionCurve (E →L[ℝ] E))
    (b : I → MotionCurve E) (seed : MotionCurve E) (t s L M B D F R : ℝ)
    (hs : s < 1)
    (hA : ∀ i, ‖(A i).position t‖ ≤ s ∧ ‖(A i).velocity t‖ ≤ L ∧
      ‖(A i).acceleration t‖ ≤ M)
    (hb : ∀ i, ‖(b i).position t‖ ≤ B ∧ ‖(b i).velocity t‖ ≤ D ∧
      ‖(b i).acceleration t‖ ≤ F)
    (hR : s * R + B ≤ R)
    (hseed : ‖seed.position t‖ ≤ R ∧
      ‖seed.velocity t‖ ≤ recursiveVelocityBudget s L R D ∧
      ‖seed.acceleration t‖ ≤ recursiveAccelerationBudget s L M R D F)
    (word : List I) :
    ‖(recursiveMotion A b word seed).position t‖ ≤ R ∧
      ‖(recursiveMotion A b word seed).velocity t‖ ≤ recursiveVelocityBudget s L R D ∧
      ‖(recursiveMotion A b word seed).acceleration t‖ ≤
        recursiveAccelerationBudget s L M R D F := by
  refine recursiveMotion_preserves_bounds A b seed t s L M B D F R
    (recursiveVelocityBudget s L R D) (recursiveAccelerationBudget s L M R D F)
    hA hb hR ?_ ?_ hseed word
  case refine_2 =>
    linarith [show s * recursiveAccelerationBudget s L M R D F +
        (M * R + 2 * L * recursiveVelocityBudget s L R D + F) =
        recursiveAccelerationBudget s L M R D F from
      motionBudget_balance s (M * R + 2 * L * recursiveVelocityBudget s L R D + F) hs]
  case refine_1 =>
    linarith [show s * recursiveVelocityBudget s L R D + (L * R + D) =
        recursiveVelocityBudget s L R D from motionBudget_balance s (L * R + D) hs]

/-- A static primitive seed discharges both derivative premises. All motion
comes from the changing affine generators, and remains bounded at every depth. -/
theorem recursiveMotion_static_seed_bounds (A : I → MotionCurve (E →L[ℝ] E))
    (b : I → MotionCurve E) (x : E) (t s L M B D F R : ℝ)
    (hs : s < 1) (hL : 0 ≤ L) (hM : 0 ≤ M) (hD : 0 ≤ D) (hF : 0 ≤ F)
    (hA : ∀ i, ‖(A i).position t‖ ≤ s ∧ ‖(A i).velocity t‖ ≤ L ∧
      ‖(A i).acceleration t‖ ≤ M)
    (hb : ∀ i, ‖(b i).position t‖ ≤ B ∧ ‖(b i).velocity t‖ ≤ D ∧
      ‖(b i).acceleration t‖ ≤ F)
    (hR : s * R + B ≤ R) (hx : ‖x‖ ≤ R) (word : List I) :
    ‖(recursiveMotion A b word (constantMotion x)).position t‖ ≤ R ∧
      ‖(recursiveMotion A b word (constantMotion x)).velocity t‖ ≤
        recursiveVelocityBudget s L R D ∧
      ‖(recursiveMotion A b word (constantMotion x)).acceleration t‖ ≤
        recursiveAccelerationBudget s L M R D F := by
  have hV : 0 ≤ recursiveVelocityBudget s L R D :=
    div_nonneg (add_nonneg (mul_nonneg hL ((norm_nonneg x).trans hx)) hD) (sub_pos.mpr hs).le
  have hC : 0 ≤ recursiveAccelerationBudget s L M R D F :=
    div_nonneg (add_nonneg
      (add_nonneg (mul_nonneg hM ((norm_nonneg x).trans hx))
        (mul_nonneg (mul_nonneg zero_le_two hL) hV)) hF) (sub_pos.mpr hs).le
  refine recursiveMotion_uniform_bounds A b (constantMotion x) t s L M B D F R
    hs hA hb hR ?_ word
  simpa only [constantMotion, norm_zero] using And.intro hx (And.intro hV hC)

end FractalSync.RecursiveArchitecture
