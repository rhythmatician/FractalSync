import FractalSync.JuliaEyeDynamics
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FunProp

/-!
# Conditioning and global identity of quadratic fixed points

The statements concern exact algebraic fixed points and exact real/complex
arithmetic. They do not identify a rendered aperture centroid with a fixed point,
nor do they certify floating-point evaluation. Repelling multiplier bounds are
proved explicitly; Julia-set membership is not formalized in this module.
-/

namespace FractalSync.JuliaTrackingObstructions

open Filter Topology
open FractalSync.PeriodTwoAttachment (quadratic)

/-- A differentiable fixed-point path obeys this exact velocity relation. -/
theorem fixedPoint_path_velocity {p c : ℝ → ℂ} {t : ℝ} {u v : ℂ}
    (hp : HasDerivAt p u t) (hc : HasDerivAt c v t)
    (hfixed : (fun s => quadratic (c s) (p s)) =ᶠ[𝓝 t] p) :
    (1 - 2 * p t) * u = v := by
  have hpoly : HasDerivAt (fun s => quadratic (c s) (p s)) (2 * p t * u + v) t :=
    by simpa [quadratic] using (hp.pow 2).add hc
  have hlinear := (hpoly.congr_of_eventuallyEq hfixed.symm).unique hp
  linear_combination -hlinear

/-- Passing the collision with a differentiable tracked point forces zero
parameter velocity. This is a local obstruction, not an assertion that every
path through the collision is untrackable. -/
theorem parabolic_path_parameter_velocity_zero {p c : ℝ → ℂ} {t : ℝ} {u v : ℂ}
    (hp : HasDerivAt p u t) (hc : HasDerivAt c v t)
    (hfixed : (fun s => quadratic (c s) (p s)) =ᶠ[𝓝 t] p)
    (hcenter : p t = 1 / 2) : v = 0 := by
  simpa [hcenter] using (fixedPoint_path_velocity hp hc hfixed).symm

/-- No holomorphic fixed-point branch passes through the simple parabolic
collision. The failure is differentiability with respect to `c`. -/
theorem not_differentiableAt_parabolic_branch {p : ℂ → ℂ}
    (hfixed : (fun c => quadratic c (p c)) =ᶠ[𝓝 (1 / 4)] p)
    (hcenter : p (1 / 4) = 1 / 2) : ¬DifferentiableAt ℂ p (1 / 4) := by
  intro hp
  have hpoly : HasDerivAt (fun c => quadratic c (p c))
      (2 * p (1 / 4) * deriv p (1 / 4) + 1) (1 / 4) :=
    by simpa [quadratic] using (hp.hasDerivAt.pow 2).add (hasDerivAt_id (1 / 4))
  have hlinear := (hpoly.congr_of_eventuallyEq hfixed.symm).unique hp.hasDerivAt
  rw [hcenter] at hlinear
  norm_num at hlinear

/-- Unit multiplier modulus alone does not make a fixed-point branch singular:
the denominator is `1 - λ`, not `1 - ‖λ‖`. -/
theorem unit_multiplier_can_be_simple :
    quadratic (-(3 / 4)) (-(1 / 2)) = -(1 / 2) ∧
      ‖2 * (-(1 / 2) : ℂ)‖ = 1 ∧ 1 - 2 * (-(1 / 2) : ℂ) = 2 := by
  norm_num [quadratic]

/-- Completing the square identifies the collision exactly. -/
theorem fixedPoint_shifted_square {c p : ℂ} (hp : quadratic c p = p) :
    (p - 1 / 2) ^ 2 = 1 / 4 - c := by
  change p ^ 2 + c = p at hp
  linear_combination hp

/-- Every fixed point, whichever root is marked, obeys the exact squared
distance law at the collision. -/
theorem fixedPoint_collision_distance_sq {c p : ℂ} (hp : quadratic c p = p) :
    ‖p - 1 / 2‖ ^ 2 = ‖c - 1 / 4‖ := by
  simpa [norm_pow, norm_sub_rev] using congrArg norm (fixedPoint_shifted_square hp)

/-- A square-root rather than Lipschitz displacement law holds at the collision. -/
theorem fixedPoint_collision_distance {c p : ℂ} (hp : quadratic c p = p) :
    ‖p - 1 / 2‖ = Real.sqrt ‖c - 1 / 4‖ := by
  rw [← fixedPoint_collision_distance_sq hp, Real.sqrt_sq_eq_abs,
    abs_of_nonneg (norm_nonneg _)]

/-- A real approach to the fixed-point collision at `c = 1/4`. -/
noncomputable def parabolicParameter (t : ℝ) : ℂ := 1 / 4 - (t : ℂ) ^ 2

/-- The positive root on this approach is repelling for positive `t`. -/
noncomputable def parabolicPoint (t : ℝ) : ℂ := 1 / 2 + (t : ℂ)

theorem parabolic_fixedPoint (t : ℝ) :
    quadratic (parabolicParameter t) (parabolicPoint t) = parabolicPoint t := by
  dsimp only [quadratic, parabolicParameter, parabolicPoint]
  ring

theorem parabolic_point_distance (t : ℝ) : ‖parabolicPoint t - 1 / 2‖ = |t| := by
  simp [parabolicPoint, add_sub_cancel_left]

theorem parabolic_parameter_distance (t : ℝ) :
    ‖parabolicParameter t - 1 / 4‖ = t ^ 2 := by
  rw [← fixedPoint_collision_distance_sq (parabolic_fixedPoint t),
    parabolic_point_distance, sq_abs]

theorem parabolic_multiplier_norm (t : ℝ) : ‖2 * parabolicPoint t‖ = |1 + 2 * t| := by
  norm_num [parabolicPoint, mul_add]
  norm_cast

theorem parabolicPoint_repelling {t : ℝ} (ht : 0 < t) : 1 < ‖2 * parabolicPoint t‖ := by
  rw [parabolic_multiplier_norm, abs_of_pos (by linarith : 0 < 1 + 2 * t)]
  linarith

/-- Every proposed Lipschitz gain fails arbitrarily near the collision, even
on the explicit repelling fixed-point branch. Both the point and parameter
can be kept inside any specified positive neighborhood. -/
theorem arbitrarily_bad_fixedPoint_conditioning (K r : ℝ) (hK : 0 ≤ K) (hr : 0 < r) :
    ∃ c p : ℂ, quadratic c p = p ∧ 1 < ‖2 * p‖ ∧
      0 < ‖c - 1 / 4‖ ∧ ‖c - 1 / 4‖ < r ∧ ‖p - 1 / 2‖ < r ∧
      K * ‖c - 1 / 4‖ < ‖p - 1 / 2‖ := by
  obtain ⟨t, ht, hb⟩ := exists_between
    (lt_min (lt_min hr zero_lt_one) (one_div_pos.mpr (by linarith : 0 < K + 1)))
  obtain ⟨⟨htr, ht1⟩, htK⟩ := (lt_min_iff.mp hb).imp_left lt_min_iff.mp
  have hprod : t * (K + 1) < 1 :=
    (lt_div_iff₀ (by linarith : 0 < K + 1)).mp htK
  refine ⟨parabolicParameter t, parabolicPoint t, parabolic_fixedPoint t,
    parabolicPoint_repelling ht, ?_⟩
  rw [parabolic_parameter_distance, parabolic_point_distance, abs_of_pos ht]
  refine ⟨by positivity, ?_, htr, ?_⟩
  all_goals nlinarith [mul_lt_mul_of_pos_left ht1 ht,
    mul_lt_mul_of_pos_right hprod ht]

/-- A half-turn in point space that induces a full turn in parameter space. -/
noncomputable def loopOffset (t : ℝ) : ℂ :=
  2 * Complex.exp (((Real.pi * t : ℝ) : ℂ) * Complex.I)

/-- A continuous marked fixed point along the closed parameter loop. -/
noncomputable def loopPoint (t : ℝ) : ℂ := 1 / 2 + loopOffset t

/-- The loop stays at distance four from the parabolic parameter. -/
noncomputable def loopParameter (t : ℝ) : ℂ := 1 / 4 - loopOffset t ^ 2

theorem loop_fixedPoint (t : ℝ) :
    quadratic (loopParameter t) (loopPoint t) = loopPoint t := by
  dsimp only [quadratic, loopParameter, loopPoint]
  ring

theorem continuous_loopPoint : Continuous loopPoint := by
  unfold loopPoint loopOffset
  fun_prop

theorem continuous_loopParameter : Continuous loopParameter := by
  unfold loopParameter loopOffset
  fun_prop

theorem loop_endpoints :
    loopParameter 0 = -(15 / 4) ∧ loopParameter 1 = -(15 / 4) ∧
      loopPoint 0 = 5 / 2 ∧ loopPoint 1 = -(3 / 2) := by
  norm_num [loopParameter, loopPoint, loopOffset]

theorem loopOffset_norm (t : ℝ) : ‖loopOffset t‖ = 2 := by
  simp [loopOffset, Complex.norm_exp]

/-- The entire closed loop is beyond the radius-two parameter escape bound. -/
theorem loopParameter_norm_lower (t : ℝ) : (15 / 4 : ℝ) ≤ ‖loopParameter t‖ := by
  have h := norm_sub_norm_le (loopOffset t ^ 2) (1 / 4 : ℂ)
  norm_num [norm_pow, loopOffset_norm, norm_sub_rev] at h
  exact h

/-- The marked root stays uniformly repelling throughout the loop. -/
theorem loopPoint_multiplier_norm_lower (t : ℝ) : (3 : ℝ) ≤ ‖2 * loopPoint t‖ := by
  have h := norm_sub_norm_le (2 * loopOffset t) (-1 : ℂ)
  norm_num [loopPoint, mul_add, norm_mul, loopOffset_norm, add_comm] at h ⊢
  exact h

theorem loopParameter_closed : loopParameter 1 = loopParameter 0 :=
  loop_endpoints.2.1.trans loop_endpoints.1.symm

theorem loopPoint_endpoint_swap : loopPoint 1 = 1 - loopPoint 0 := by
  rw [loop_endpoints.2.2.1, loop_endpoints.2.2.2]
  norm_num

theorem loopPoint_not_closed : loopPoint 1 ≠ loopPoint 0 := by
  rw [loop_endpoints.2.2.1, loop_endpoints.2.2.2]
  norm_num

/-- A position-only lookup cannot represent this continuous marked-point
trajectory: the continuation needs branch/path state. -/
theorem loopPoint_not_parameter_function :
    ¬∃ P : ℂ → ℂ, ∀ t : ℝ, P (loopParameter t) = loopPoint t := by
  rintro ⟨P, hP⟩
  apply loopPoint_not_closed
  rw [← hP 1, ← hP 0, loopParameter_closed]

end FractalSync.JuliaTrackingObstructions
