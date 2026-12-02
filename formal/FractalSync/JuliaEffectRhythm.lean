import FractalSync.JuliaEffectContours
import Mathlib.RingTheory.RootsOfUnity.Complex
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! # Effect coordinates and rational resonances (#264, #279)

The boundary here is the existing unit-multiplier image, not an asserted
classification of all hyperbolic components. Identification of primitive
fixed-point resonances with primary satellite attachments is a classical
complex-dynamics result; the coordinate and primitive-order identities
below do not prove the satellite bifurcation theorem.
-/

namespace FractalSync.JuliaEffectRhythm

open FractalSync.JuliaEffectSpectrum
open FractalSync.JuliaMarkedBranch

noncomputable section

/-- Absolute effect coordinates with angle taken modulo a full turn. -/
def effectMultiplier (S T : ℝ) : ℂ :=
  Complex.exp (-(S : ℂ) - (T : ℂ) * Complex.I)

def effectParameter (S T : ℝ) : ℂ :=
  parameterFromMultiplier (effectMultiplier S T)

def admissible (S T : ℝ) : Prop := Real.cos T < Real.exp S

theorem effectMultiplier_ne_zero (S T : ℝ) : effectMultiplier S T ≠ 0 :=
  Complex.exp_ne_zero _

theorem effectMultiplier_norm (S T : ℝ) : ‖effectMultiplier S T‖ = Real.exp (-S) := by
  rw [effectMultiplier, Complex.norm_exp]
  simp

theorem effectMultiplier_re (S T : ℝ) :
    (effectMultiplier S T).re = Real.exp (-S) * Real.cos T := by
  rw [effectMultiplier, Complex.exp_re]
  simp [Complex.mul_re, Complex.mul_im]

theorem admissible_iff (S T : ℝ) :
    admissible S T ↔ (effectMultiplier S T).re < 1 := by
  rw [admissible, effectMultiplier_re, Real.exp_neg, inv_mul_eq_div,
    div_lt_iff₀ (Real.exp_pos S), one_mul]

theorem marked_effectParameter {S T : ℝ} (h : admissible S T) :
    markedMultiplier (effectParameter S T) = effectMultiplier S T :=
  markedMultiplier_parameter ((admissible_iff S T).mp h)

theorem branch_effectParameter {S T : ℝ} (h : admissible S T) :
    branchDomain (effectParameter S T) :=
  branchDomain_parameter ((admissible_iff S T).mp h)

theorem scale_effectParameter {S T : ℝ} (h : admissible S T) :
    inverseScale (effectParameter S T) = S := by
  rw [inverseScale, marked_effectParameter h, effectMultiplier_norm, Real.log_exp, neg_neg]

theorem turn_effectParameter {S T : ℝ} (h : admissible S T) :
    inverseTurn (effectParameter S T) = Complex.exp ((T : ℂ) * Complex.I) := by
  rw [inverseTurn, marked_effectParameter h, effectMultiplier, normalized_conj_exp]
  simp [Complex.mul_im]

theorem repelling_effectParameter_iff {S T : ℝ} (h : admissible S T) :
    repellingDomain (effectParameter S T) ↔ S < 0 := by
  rw [repellingDomain_parameter ((admissible_iff S T).mp h), effectMultiplier_norm]
  rw [← Real.exp_zero, Real.exp_lt_exp]
  linarith

/-- Every positive scale is admissible for every angle. -/
theorem admissible_of_scale_pos {S : ℝ} (hS : 0 < S) (T : ℝ) : admissible S T := by
  have h := Real.exp_lt_exp.mpr hS
  rw [Real.exp_zero] at h
  exact (Real.cos_le_one T).trans_lt h

/-- The positive real multiplier ray is not in the repelling marked chart. -/
theorem not_admissible_zero_turn {S : ℝ} (hS : S ≤ 0) : ¬ admissible S 0 := by
  have h := Real.exp_le_exp.mpr hS
  rw [Real.exp_zero] at h
  simpa [admissible] using not_lt_of_ge h

/-- The exact polynomial is injective when one multiplier is strictly on
the marked sheet and the other belongs to its closed half-plane. -/
theorem parameter_injective_halfPlane {m n : ℂ} (hm : m.re < 1) (hn : n.re ≤ 1)
    (h : parameterFromMultiplier m = parameterFromMultiplier n) : m = n := by
  have he : (m - n) * (2 - m - n) = 0 := by
    change MainCardioidRuler.parameter m = MainCardioidRuler.parameter n at h
    have hd := MainCardioidRuler.parameter_difference m n
    rw [h, sub_self] at hd
    linear_combination -4 * hd
  rcases mul_eq_zero.mp he with he | he
  · exact sub_eq_zero.mp he
  · have hr := congrArg Complex.re he
    simp at hr
    linarith

/-- The open multiplier disk parametrizes the attracting fixed-point component. -/
def cardioidInterior : Set ℂ :=
  parameterFromMultiplier '' {m : ℂ | ‖m‖ < 1}

theorem cardioidInterior_effectParameter_iff {S T : ℝ} (h : admissible S T) :
    effectParameter S T ∈ cardioidInterior ↔ 0 < S := by
  constructor
  · rintro ⟨m, hm, he⟩
    have heq := parameter_injective_halfPlane ((admissible_iff S T).mp h)
      ((Complex.re_le_norm m).trans (le_of_lt hm)) he.symm
    rw [← heq, effectMultiplier_norm, ← Real.exp_zero, Real.exp_lt_exp] at hm
    linarith
  · intro hs
    refine ⟨effectMultiplier S T, ?_, rfl⟩
    change ‖effectMultiplier S T‖ < 1
    rw [effectMultiplier_norm, ← Real.exp_zero, Real.exp_lt_exp]
    linarith

/-- The existing unit-circle cardioid boundary is exactly the zero-scale
line on the admissible chart. The missing cusp is deliberately excluded. -/
theorem cardioidBoundary_effectParameter_iff {S T : ℝ} (h : admissible S T) :
    effectParameter S T ∈ MainCardioidRuler.boundary ↔ S = 0 := by
  constructor
  · rintro ⟨m, hm, he⟩
    have heq := parameter_injective_halfPlane ((admissible_iff S T).mp h)
      ((Complex.re_le_norm m).trans (le_of_eq hm)) he.symm
    rw [← heq, effectMultiplier_norm, Real.exp_eq_one_iff] at hm
    exact neg_eq_zero.mp hm
  · intro hs
    refine ⟨effectMultiplier S T, ?_, rfl⟩
    change ‖effectMultiplier S T‖ = 1
    simp [effectMultiplier_norm, hs]

/-- Positive internal rotation p/q corresponds to negative inverse turn. -/
def resonanceAngle (p q : ℕ) : ℝ := 2 * Real.pi * (p : ℝ) / (q : ℝ)

def resonanceMultiplier (p q : ℕ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I * ((p : ℂ) / (q : ℂ)))

def resonanceParameter (p q : ℕ) : ℂ :=
  parameterFromMultiplier (resonanceMultiplier p q)

theorem resonance_primitive (p q : ℕ) (hq : q ≠ 0) (hpq : p.Coprime q) :
    IsPrimitiveRoot (resonanceMultiplier p q) q :=
  Complex.isPrimitiveRoot_exp_of_coprime p q hq hpq

theorem resonance_norm (p q : ℕ) : ‖resonanceMultiplier p q‖ = 1 := by
  rw [resonanceMultiplier, Complex.norm_exp]
  simp [Complex.mul_re, Complex.mul_im, Complex.div_re, Complex.div_im]

theorem resonance_effectMultiplier (p q : ℕ) :
    effectMultiplier 0 (-resonanceAngle p q) = resonanceMultiplier p q := by
  unfold effectMultiplier resonanceAngle resonanceMultiplier
  push_cast
  congr 1
  ring

theorem resonance_boundary (p q : ℕ) :
    resonanceParameter p q ∈ MainCardioidRuler.boundary :=
  ⟨resonanceMultiplier p q, resonance_norm p q, rfl⟩

theorem resonance_coordinates (p q : ℕ) (h : admissible 0 (-resonanceAngle p q)) :
    inverseScale (resonanceParameter p q) = 0 ∧
      inverseTurn (resonanceParameter p q) =
        Complex.exp ((-(resonanceAngle p q) : ℝ) * Complex.I) := by
  have he : effectParameter 0 (-resonanceAngle p q) = resonanceParameter p q := by
    rw [effectParameter, resonance_effectMultiplier, resonanceParameter]
  rw [← he]
  exact ⟨scale_effectParameter h, turn_effectParameter h⟩

/-- Consecutive equal-angle grid crossings have equal elapsed times.
The actual route must remain chart-valid over the times used. -/
theorem grid_time_spacing (T0 phase ω : ℝ) (q k : ℕ) (hω : ω ≠ 0) :
    ((phase + 2 * Real.pi * ((k + 1 : ℕ) : ℝ) / q - T0) / ω) -
      ((phase + 2 * Real.pi * (k : ℝ) / q - T0) / ω) =
      2 * Real.pi / ((q : ℝ) * ω) := by
  push_cast
  by_cases hq : (q : ℝ) = 0
  · simp [hq]
  · field_simp [hq, hω]
    <;> ring

end
end FractalSync.JuliaEffectRhythm
