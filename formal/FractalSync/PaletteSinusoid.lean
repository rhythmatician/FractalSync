import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# The shader's ideal sine RGB base palette

The offsets are `0`, `0.15 = 3/20`, and `0.25 = 1/4`, with amplitude and
baseline `1/2`. The first and third channels are in quadrature. Consequently
the Euclidean squared RGB derivative has a positive phase-independent lower
bound as well as an upper bound. Tripling wavelength therefore contracts
local squared color speed to at most `2/9` of its previous value.

`energy` is explicitly the sum of squared channel derivatives; it is not the
default maximum norm on a product. These results are about the ideal real
base palette, not the shader's accents, lighting, clamping, or float arithmetic.
-/

namespace FractalSync.PaletteSinusoid

noncomputable def channel (offset q : ℝ) : ℝ :=
  1 / 2 + 1 / 2 * Real.sin (2 * Real.pi * (q + offset))

noncomputable def channelSlope (offset q : ℝ) : ℝ :=
  Real.pi * Real.cos (2 * Real.pi * (q + offset))

/-- Squared Euclidean RGB speed for a coordinate derivative `d`. -/
noncomputable def energy (q d : ℝ) : ℝ :=
  (channelSlope 0 q * d) ^ 2 + (channelSlope (3 / 20) q * d) ^ 2 +
    (channelSlope (1 / 4) q * d) ^ 2

/-- `channelSlope` is the actual derivative of a palette channel. -/
theorem hasDerivAt_channel (offset q : ℝ) :
    HasDerivAt (channel offset) (channelSlope offset q) q := by
  convert (((((hasDerivAt_id q).add_const offset).const_mul
    (2 * Real.pi)).sin).const_mul (1 / 2)).const_add (1 / 2) using 1
  dsimp [channelSlope]
  ring

theorem hasDerivAt_channel_comp {u : ℝ → ℝ} {d x : ℝ}
    (hu : HasDerivAt u d x) (offset : ℝ) :
    HasDerivAt (fun y => channel offset (u y)) (channelSlope offset (u x) * d) x := by
  exact (hasDerivAt_channel offset (u x)).comp x hu

/-- The energy expression is the sum of the squared actual channel derivatives
along any differentiable coordinate curve. -/
theorem actual_derivative_energy {u : ℝ → ℝ} {d x : ℝ} (hu : HasDerivAt u d x) :
    (deriv (fun y => channel 0 (u y)) x) ^ 2 +
      (deriv (fun y => channel (3 / 20) (u y)) x) ^ 2 +
      (deriv (fun y => channel (1 / 4) (u y)) x) ^ 2 = energy (u x) d := by
  simp only [(hasDerivAt_channel_comp hu 0).deriv, (hasDerivAt_channel_comp hu (3 / 20)).deriv,
    (hasDerivAt_channel_comp hu (1 / 4)).deriv, energy]

theorem energy_formula (q d : ℝ) :
    energy q d = Real.pi ^ 2 * d ^ 2 *
      (1 + Real.cos (2 * Real.pi * (q + 3 / 20)) ^ 2) := by
  simp only [energy, channelSlope, add_zero]
  have hquarter : 2 * Real.pi * (q + 1 / 4) = 2 * Real.pi * q + Real.pi / 2 := by ring
  rw [hquarter, Real.cos_add_pi_div_two]
  nlinarith [congrArg (fun t : ℝ => Real.pi ^ 2 * d ^ 2 * t)
    (Real.sin_sq_add_cos_sq (2 * Real.pi * q))]

theorem energy_lower (q d : ℝ) : Real.pi ^ 2 * d ^ 2 ≤ energy q d := by
  nlinarith [energy_formula q d,
    sq_nonneg (Real.pi * d * Real.cos (2 * Real.pi * (q + 3 / 20)))]

theorem energy_upper (q d : ℝ) : energy q d ≤ 2 * Real.pi ^ 2 * d ^ 2 := by
  nlinarith [energy_formula q d,
    congrArg (fun t : ℝ => Real.pi ^ 2 * d ^ 2 * t)
      (Real.sin_sq_add_cos_sq (2 * Real.pi * (q + 3 / 20))),
    sq_nonneg (Real.pi * d * Real.sin (2 * Real.pi * (q + 3 / 20)))]

/-- A factor-three wavelength change divides the coordinate derivative by
three. Even though the sampled phase changes arbitrarily, squared RGB speed
is at most `2/9` of its previous value for this particular base palette. -/
theorem triple_wavelength_energy_le (oldPhase newPhase d : ℝ) :
    energy newPhase (d / 3) ≤ (2 / 9) * energy oldPhase d := by
  nlinarith [energy_lower oldPhase d, energy_upper newPhase (d / 3)]

theorem channel_periodic (offset : ℝ) : Function.Periodic (channel offset) 1 := by
  intro q
  dsimp [channel]
  rw [show 2 * Real.pi * (q + 1 + offset) = 2 * Real.pi * (q + offset) + 2 * Real.pi by ring,
    Real.sin_add_two_pi]

theorem channel_quarter (q : ℝ) :
    channel (1 / 4) q = 1 / 2 + 1 / 2 * Real.cos (2 * Real.pi * q) := by
  dsimp [channel]
  rw [show 2 * Real.pi * (q + 1 / 4) = 2 * Real.pi * q + Real.pi / 2 by ring,
    Real.sin_add_pi_div_two]

theorem channel_quarter_one_third : channel (1 / 4) (1 / 3) = 1 / 4 := by
  rw [channel_quarter, show 2 * Real.pi * (1 / 3) = Real.pi - Real.pi / 3 by ring,
    Real.cos_pi_sub, Real.cos_pi_div_three]
  norm_num

/-- A pairwise counterexample using the actual ideal base palette. Scalar
samples `0` and `1` have identical colors at wavelength `1`. At wavelength `3`
their third-channel difference is `3/4`. Local derivative contraction therefore
does not imply monotone pairwise color differences or sampled color variance. -/
theorem triple_wavelength_pairwise_counterexample :
    (∀ offset : ℝ, channel offset 0 = channel offset 1) ∧
      |channel (1 / 4) 0 - channel (1 / 4) (1 / 3)| = 3 / 4 := by
  refine ⟨fun offset => (channel_periodic offset).eq.symm, ?_⟩
  norm_num [channel_quarter_one_third, channel_quarter 0]

end FractalSync.PaletteSinusoid
