import FractalSync.JuliaEffectSpectrum
import Mathlib.Topology.Algebra.Field
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# Branch exchange around the quadratic discriminant (#271)

An explicit parameter loop around `c = 1/4` carries either fixed-point
multiplier to the other. Connectedness then rules out a continuous global
choice of fixed-point multiplier on the punctured parameter plane.
-/

namespace FractalSync.JuliaBranchMonodromy

open FractalSync.JuliaEffectSpectrum (parameterFromMultiplier)
open FractalSync.PeriodTwoAttachment (quadratic)

noncomputable section

/-- A closed parameter circle around `1/4` when `s ≠ 0`. -/
def parameterLoop (s : ℂ) (t : ℝ) : ℂ :=
  (1 - s ^ 2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * t)) / 4

/-- The continuous square root along the lifted loop. -/
def halfDiscriminant (s : ℂ) (t : ℝ) : ℂ :=
  s * Complex.exp ((Real.pi : ℂ) * Complex.I * t)

/-- Continuous multiplier continuation along the loop, without a global branch cut. -/
def continuedMultiplier (s : ℂ) (t : ℝ) : ℂ := 1 - halfDiscriminant s t

theorem continuous_parameterLoop (s : ℂ) : Continuous (parameterLoop s) := by
  exact (continuous_const.sub
    (continuous_const.mul (continuous_const.mul Complex.continuous_ofReal).cexp)).div_const 4

theorem continuous_halfDiscriminant (s : ℂ) : Continuous (halfDiscriminant s) := by
  exact continuous_const.mul (continuous_const.mul Complex.continuous_ofReal).cexp

theorem halfDiscriminant_ne_zero {s : ℂ} (hs : s ≠ 0) (t : ℝ) :
    halfDiscriminant s t ≠ 0 := by
  exact mul_ne_zero hs (Complex.exp_ne_zero _)

theorem halfDiscriminant_sq (s : ℂ) (t : ℝ) :
    halfDiscriminant s t ^ 2 =
      s ^ 2 * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * t) := by
  simp only [halfDiscriminant, mul_pow, ← Complex.exp_nat_mul, Nat.cast_ofNat, mul_assoc]

theorem parameterLoop_ne_branchPoint {s : ℂ} (hs : s ≠ 0) (t : ℝ) :
    parameterLoop s t ≠ (1 / 4 : ℂ) := by
  intro h
  simp only [parameterLoop, div_left_inj' (by norm_num : (4 : ℂ) ≠ 0), sub_eq_self] at h
  exact mul_ne_zero (pow_ne_zero 2 hs) (Complex.exp_ne_zero _) h

theorem parameterLoop_endpoints (s : ℂ) : parameterLoop s 1 = parameterLoop s 0 := by
  simp [parameterLoop]

theorem continuous_continuedMultiplier (s : ℂ) : Continuous (continuedMultiplier s) := by
  exact continuous_const.sub (continuous_halfDiscriminant s)

/-- The continued multiplier belongs to the same parameter at every time. -/
theorem continuedMultiplier_parameter (s : ℂ) (t : ℝ) :
    parameterFromMultiplier (continuedMultiplier s t) = parameterLoop s t := by
  simp only [continuedMultiplier, parameterFromMultiplier, FractalSync.MainCardioidRuler.parameter,
    parameterLoop, ← halfDiscriminant_sq]
  ring

theorem continuedMultiplier_fixedPoint (s : ℂ) (t : ℝ) :
    quadratic (parameterLoop s t) (continuedMultiplier s t / 2) =
      continuedMultiplier s t / 2 := by
  simpa only [continuedMultiplier_parameter] using
    JuliaEffectSpectrum.parameterFromMultiplier_fixed (continuedMultiplier s t)

/-- One circuit exchanges the two multipliers `1-s` and `1+s`. -/
theorem continuedMultiplier_endpoints (s : ℂ) :
    continuedMultiplier s 0 = 1 - s ∧ continuedMultiplier s 1 = 1 + s := by
  simp [continuedMultiplier, halfDiscriminant]

theorem continuedMultiplier_endpoints_ne {s : ℂ} (hs : s ≠ 0) :
    continuedMultiplier s 1 ≠ continuedMultiplier s 0 := by
  rw [(continuedMultiplier_endpoints s).1, (continuedMultiplier_endpoints s).2]
  intro h
  apply hs
  linear_combination (1 / 2 : ℂ) * h

/-- No continuous single-valued multiplier branch exists on the entire
punctured parameter plane. This statement includes both competing branches. -/
theorem no_continuous_global_multiplier :
    ¬ ∃ m : ℂ → ℂ, ContinuousOn m {c | c ≠ (1 / 4 : ℂ)} ∧
      ∀ c, c ≠ (1 / 4 : ℂ) → parameterFromMultiplier (m c) = c := by
  rintro ⟨m, hm, hroot⟩
  have hcomp : Continuous (fun t : ℝ => m (parameterLoop 1 t)) :=
    continuousOn_univ.mp
      (hm.comp (continuous_parameterLoop 1).continuousOn
        (fun t _ => parameterLoop_ne_branchPoint (by norm_num) t))
  have hsq : Set.EqOn ((fun t : ℝ => 1 - m (parameterLoop 1 t)) ^ 2)
      ((halfDiscriminant 1) ^ 2) Set.univ := by
    intro t _
    have hc := hroot (parameterLoop 1 t) (parameterLoop_ne_branchPoint (by norm_num) t)
    simp only [Pi.pow_apply, halfDiscriminant_sq]
    simp only [parameterFromMultiplier, FractalSync.MainCardioidRuler.parameter,
      parameterLoop] at hc ⊢
    linear_combination -4 * hc
  rcases isPreconnected_univ.eq_or_eq_neg_of_sq_eq
    (continuous_const.sub hcomp).continuousOn (continuous_halfDiscriminant 1).continuousOn
    hsq (fun {_} _ => halfDiscriminant_ne_zero (by norm_num) _) with h | h
  all_goals have h0 := h (Set.mem_univ (0 : ℝ))
  all_goals have h1 := h (Set.mem_univ (1 : ℝ))
  all_goals norm_num [parameterLoop, halfDiscriminant] at h0 h1
  · norm_num [h0] at h1
  · norm_num [h1] at h0

/-- Equivalently, even continuous selection of a fixed point fails globally
on the plane with the discriminant point removed. -/
theorem no_continuous_global_fixedPoint :
    ¬ ∃ p : ℂ → ℂ, ContinuousOn p {c | c ≠ (1 / 4 : ℂ)} ∧
      ∀ c, c ≠ (1 / 4 : ℂ) → quadratic c (p c) = p c := by
  rintro ⟨p, hp, hfixed⟩
  apply no_continuous_global_multiplier
  refine ⟨fun c => 2 * p c, continuousOn_const.mul hp, ?_⟩
  intro c hc
  change 2 * p c * (2 - 2 * p c) / 4 = c
  have h : p c ^ 2 + c = p c := hfixed c hc
  linear_combination -h

end

end FractalSync.JuliaBranchMonodromy
