import FractalSync.RecursiveMotionLimit
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic.NormNum

/-!
# A moving, strictly contractive infinite-address fixture

The one-generator family `T_t(x) = x/2 + sin(t)` has actual infinite position
`2 sin(t)`, velocity `2 cos(t)`, and acceleration `-2 sin(t)`. The hypotheses
of the infinite-motion theorems are discharged explicitly. This scalar fixture
checks nonvacuity and quantitative tails; it is not a rich 3D generator.
-/

namespace FractalSync.RecursiveMotionLimit

open Filter FractalSync.RecursiveArchitecture
open scoped Topology NNReal

variable {E I : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The constructed infinite affine address satisfies the literal first-step
equation. This follows from convergence and continuity of its fixed linear map. -/
theorem affineLimit_unfold [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b : I → ℝ → E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1) (a : ℕ → I) (t B : ℝ)
    (hB : ∀ i, ‖b i t‖ ≤ B) :
    affineLimit A b a t = A (a 0) (affineLimit A b (fun k => a (k + 1)) t) + b (a 0) t := by
  have hshift := tendsto_affinePrefix A b s hA hs (fun k => a (k + 1)) t B hB
  have htail : Tendsto (fun n => affinePrefix A b (n + 1) a t) atTop
      (𝓝 (A (a 0) (affineLimit A b (fun k => a (k + 1)) t) + b (a 0) t)) :=
    (((A (a 0)).continuous.tendsto _).comp hshift).add_const (b (a 0) t)
  exact tendsto_nhds_unique (tendsto_affinePrefix A b s hA hs a t B hB)
    ((tendsto_add_atTop_iff_nat 1).mp htail)

/-- A concrete nonzero contraction used by the fixture. -/
noncomputable def halfLinear : ℝ →L[ℝ] ℝ :=
  (1 / 2 : ℝ) • ContinuousLinearMap.id ℝ ℝ

@[simp] theorem halfLinear_apply (x : ℝ) : halfLinear x = x / 2 := by
  simp [halfLinear, div_eq_mul_inv, mul_comm]

/-- The fixture's actual operator norm is exactly one half. -/
theorem halfLinear_norm : ‖halfLinear‖ = (1 / 2 : ℝ) := by
  norm_num [halfLinear, norm_smul]

/-- For any scalar translation, the actual infinite affine recursion with
one half contraction sums to twice that translation. -/
theorem halfAffineLimit_eq (b : ℝ → ℝ) (t : ℝ) :
    affineLimit (fun _ : Unit => halfLinear) (fun _ => b) (fun _ => ()) t = 2 * b t := by
  have h := affineLimit_unfold (fun _ : Unit => halfLinear) (fun _ => b)
    (1 / 2) (fun _ => by norm_num [halfLinear_norm]) (by norm_num)
    (fun _ => ()) t ‖b t‖ (fun _ => le_rfl)
  simp only [halfLinear_apply] at h
  linarith

/-- A concrete nonconstant translation with its actual first two derivatives. -/
noncomputable def sinusoidalTranslation : MotionCurve ℝ where
  position := Real.sin
  velocity := Real.cos
  acceleration t := -Real.sin t
  hasVelocity := Real.hasDerivAt_sin
  hasAcceleration := Real.hasDerivAt_cos

/-- All position, speed and acceleration premises are discharged uniformly. -/
theorem sinusoidalTranslation_bounds (t : ℝ) :
    ‖sinusoidalTranslation.position t‖ ≤ 1 ∧
      ‖sinusoidalTranslation.velocity t‖ ≤ 1 ∧
      ‖sinusoidalTranslation.acceleration t‖ ≤ 1 := by
  simpa only [sinusoidalTranslation, norm_neg, Real.norm_eq_abs] using
    And.intro (Real.abs_sin_le_one t)
      (And.intro (Real.abs_cos_le_one t) (Real.abs_sin_le_one t))

/-- The generic infinite-motion constructor instantiated with actual numerical
contraction and nonconstant trigonometric translation; no premises remain open. -/
noncomputable def sinusoidalInfiniteMotion : MotionCurve ℝ :=
  infiniteAffineMotion (fun _ : Unit => halfLinear) (fun _ => sinusoidalTranslation)
    (1 / 2) (fun _ => by norm_num [halfLinear_norm]) (by norm_num) (fun _ => 1) 1 1
    (fun t _ => (sinusoidalTranslation_bounds t).1)
    (fun t _ => (sinusoidalTranslation_bounds t).2.1)
    (fun t _ => (sinusoidalTranslation_bounds t).2.2) (fun _ => ())

/-- Closed forms of the actual infinite position, velocity and acceleration. -/
theorem sinusoidalInfiniteMotion_jets (t : ℝ) :
    sinusoidalInfiniteMotion.position t = 2 * Real.sin t ∧
      sinusoidalInfiniteMotion.velocity t = 2 * Real.cos t ∧
      sinusoidalInfiniteMotion.acceleration t = -2 * Real.sin t := by
  simpa only [sinusoidalInfiniteMotion, infiniteAffineMotion, sinusoidalTranslation,
    mul_neg, neg_mul] using
    And.intro (halfAffineLimit_eq Real.sin t)
      (And.intro (halfAffineLimit_eq Real.cos t) (halfAffineLimit_eq (fun u => -Real.sin u) t))

/-- Every half-contractive scalar prefix with translation magnitude at most
one is within `2 * (1/2)^n` of its actual infinite limit. -/
theorem halfAffinePrefix_error (b : ℝ → ℝ) (t : ℝ) (hb : ‖b t‖ ≤ 1) (n : ℕ) :
    dist (affinePrefix (fun _ : Unit => halfLinear) (fun _ => b) n (fun _ => ()) t)
      (2 * b t) ≤ 2 * (1 / 2 : ℝ) ^ n := by
  have h := affinePrefix_error (fun _ : Unit => halfLinear) (fun _ => b)
    (1 / 2) (fun _ => by norm_num [halfLinear_norm]) (by norm_num)
    (fun _ => ()) t 1 (fun _ => hb) n
  norm_num [halfAffineLimit_eq, div_eq_mul_inv] at h
  simpa only [mul_comm] using h

/-- Position, actual velocity and actual acceleration errors all decay
geometrically in the concrete nonconstant fixture. -/
theorem sinusoidal_prefix_jets_tail (t : ℝ) (n : ℕ) :
    let position := affinePrefix (fun _ : Unit => halfLinear) (fun _ => Real.sin) n (fun _ => ())
    dist (position t) (2 * Real.sin t) ≤ 2 * (1 / 2 : ℝ) ^ n ∧
      dist (deriv position t) (2 * Real.cos t) ≤ 2 * (1 / 2 : ℝ) ^ n ∧
      dist (deriv (deriv position) t) (-2 * Real.sin t) ≤ 2 * (1 / 2 : ℝ) ^ n := by
  simpa only [deriv_affinePrefix (fun _ : Unit => halfLinear) (fun _ => Real.sin)
      (fun _ => Real.cos) (fun _ u => Real.hasDerivAt_sin u),
    deriv_affinePrefix (fun _ : Unit => halfLinear) (fun _ => Real.cos)
      (fun _ u => -Real.sin u) (fun _ u => Real.hasDerivAt_cos u), mul_neg, neg_mul] using
    And.intro (halfAffinePrefix_error Real.sin t (sinusoidalTranslation_bounds t).1 n)
      (And.intro (halfAffinePrefix_error Real.cos t (sinusoidalTranslation_bounds t).2.1 n)
        (halfAffinePrefix_error (fun u => -Real.sin u) t (sinusoidalTranslation_bounds t).2.2 n))

/-- Nonzero actual velocity is certified, so the fixture is not static. -/
theorem sinusoidalInfiniteMotion_moves :
    HasDerivAt sinusoidalInfiniteMotion.position 2 0 := by
  simpa only [(sinusoidalInfiniteMotion_jets 0).2.1, Real.cos_zero, mul_one] using
    sinusoidalInfiniteMotion.hasVelocity 0

end FractalSync.RecursiveMotionLimit
