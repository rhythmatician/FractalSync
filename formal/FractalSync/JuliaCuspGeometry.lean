import FractalSync.QuadraticJuliaSet
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# Exact coordinate geometry on the real quadratic cusp arc

The coordinate `s(c) = (1 - sqrt(1 - 4c))/2` has length density
`1 / sqrt(1 - 4c)` below the cusp. The actual integral and parameterized
speeds are checked here. Julia-set Hausdorff equality still requires an
onto motion satisfying the explicit displacement bound.
-/

namespace FractalSync.JuliaCuspGeometry

open Set Filter
open scoped Topology
open QuadraticJuliaSet

noncomputable def coordinate (c : ℝ) : ℝ := (1 - Real.sqrt (1 - 4 * c)) / 2

noncomputable def speedDensity (c : ℝ) : ℝ := 1 / Real.sqrt (1 - 4 * c)

noncomputable def metricCoefficient (c : ℝ) : ℝ := 1 / (1 - 4 * c)

theorem discriminant_parameter (s : ℝ) :
    1 - 4 * realParameter s = (1 - 2 * s) ^ 2 := by
  unfold realParameter
  ring

theorem coordinate_parameter (s : ℝ) (hs : s ≤ 1 / 2) :
    coordinate (realParameter s) = s := by
  rw [coordinate, discriminant_parameter, Real.sqrt_sq (by linarith)]
  ring

theorem parameter_coordinate (c : ℝ) (hc : c ≤ 1 / 4) :
    realParameter (coordinate c) = c := by
  have hs := Real.sq_sqrt (show 0 ≤ 1 - 4 * c by linarith)
  dsimp [realParameter, coordinate]
  nlinarith

theorem coordinate_mem (c : ℝ) (hc : c ∈ Icc (0 : ℝ) (1 / 4)) :
    coordinate c ∈ Icc (0 : ℝ) (1 / 2) := by
  have hs : Real.sqrt (1 - 4 * c) ≤ 1 :=
    Real.sqrt_le_one.mpr (by linarith [hc.1])
  exact ⟨by dsimp [coordinate]; linarith,
    by dsimp [coordinate]; linarith [Real.sqrt_nonneg (1 - 4 * c)]⟩

theorem hasDerivAt_coordinate (c : ℝ) (hc : c < 1 / 4) :
    HasDerivAt coordinate (speedDensity c) c := by
  have hlin : HasDerivAt (fun x : ℝ => 1 - 4 * x) (-4) c := by
    simpa using ((hasDerivAt_id c).const_mul 4).const_sub 1
  convert ((hlin.sqrt (by linarith)).const_sub 1).div_const 2 using 1
  simp [speedDensity, div_eq_mul_inv]
  ring

theorem hasDerivAt_realParameter (s : ℝ) :
    HasDerivAt realParameter (1 - 2 * s) s := by
  convert (hasDerivAt_id s).sub ((hasDerivAt_id s).pow 2) using 1
  norm_num

theorem speedDensity_parameter (s : ℝ) (hs : s ≤ 1 / 2) :
    speedDensity (realParameter s) = 1 / (1 - 2 * s) := by
  rw [speedDensity, discriminant_parameter, Real.sqrt_sq (by linarith)]

theorem speedDensity_sq (c : ℝ) (hc : c < 1 / 4) :
    speedDensity c ^ 2 = metricCoefficient c := by
  rw [speedDensity, div_pow, Real.sq_sqrt (by linarith), metricCoefficient, one_pow]

theorem speedDensity_pos (c : ℝ) (hc : c < 1 / 4) : 0 < speedDensity c := by
  exact one_div_pos.mpr (Real.sqrt_pos.mpr (by linarith))

theorem continuousAt_speedDensity (c : ℝ) (hc : c < 1 / 4) :
    ContinuousAt speedDensity c := by
  exact continuousAt_const.div (by fun_prop)
    (ne_of_gt (Real.sqrt_pos.mpr (by linarith)))

/-- The singular density has the stated actual integral on every closed subarc
strictly below the cusp. -/
theorem integral_speedDensity (a b : ℝ) (hab : a ≤ b) (hb : b < 1 / 4) :
    ∫ c in a..b, speedDensity c = coordinate b - coordinate a := by
  have hlt : ∀ c ∈ uIcc a b, c < 1 / 4 := by
    simpa only [uIcc_of_le hab] using
      (fun c (hc : c ∈ Icc a b) => hc.2.trans_lt hb)
  exact intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun c hc => hasDerivAt_coordinate c (hlt c hc))
    (ContinuousOn.intervalIntegrable
      (fun c hc => (continuousAt_speedDensity c (hlt c hc)).continuousWithinAt))

theorem parameter_speed (s v : ℝ) (hs : s < 1 / 2) :
    speedDensity (realParameter s) * |(1 - 2 * s) * v| = |v| := by
  rw [speedDensity_parameter s hs.le, abs_mul, abs_of_pos (show 0 < 1 - 2 * s by linarith)]
  field_simp [show 1 - 2 * s ≠ 0 by linarith]

theorem continuous_coordinate : Continuous coordinate := by
  exact (continuous_const.sub
    (Real.continuous_sqrt.comp (continuous_const.sub (continuous_const.mul continuous_id)))).div_const 2

theorem coordinate_cusp : coordinate (1 / 4) = 1 / 2 := by
  norm_num [coordinate]

/-- The actual integrated density has a finite limit at the cusp, although
the density itself is unbounded. -/
theorem tendsto_integral_speedDensity_cusp (a : ℝ) (ha : a < 1 / 4) :
    Tendsto (fun b : ℝ => ∫ c in a..b, speedDensity c) (𝓝[<] (1 / 4))
      (𝓝 (1 / 2 - coordinate a)) := by
  have hlim : Tendsto (fun b : ℝ => coordinate b - coordinate a) (𝓝[<] (1 / 4))
      (𝓝 (1 / 2 - coordinate a)) := by
    simpa only [coordinate_cusp] using
      ((continuous_coordinate.tendsto (1 / 4)).mono_left nhdsWithin_le_nhds).sub_const (coordinate a)
  apply hlim.congr'
  filter_upwards [(eventually_gt_nhds ha).filter_mono nhdsWithin_le_nhds,
    self_mem_nhdsWithin] with b hab hb
  exact (integral_speedDensity a b hab.le hb).symm

theorem realParameter_one_sub (s : ℝ) : realParameter (1 - s) = realParameter s := by
  unfold realParameter
  ring

/-- The singularity in the length density is real, despite finite total
length to the endpoint. -/
theorem tendsto_speedDensity_cusp :
    Tendsto speedDensity (𝓝[<] (1 / 4)) atTop := by
  have hroot : Tendsto (fun c : ℝ => Real.sqrt (1 - 4 * c))
      (𝓝[<] (1 / 4)) (𝓝[>] (0 : ℝ)) := by
    apply tendsto_nhdsWithin_iff.mpr
    constructor
    · have hc : Continuous (fun c : ℝ => Real.sqrt (1 - 4 * c)) := by fun_prop
      simpa using (hc.tendsto (1 / 4)).mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with c hc
      exact Real.sqrt_pos.mpr (by linarith [show c < 1 / 4 from hc])
  change Tendsto (fun c : ℝ => 1 / Real.sqrt (1 - 4 * c)) (𝓝[<] (1 / 4)) atTop
  simpa only [one_div, Function.comp_def] using tendsto_inv_nhdsGT_zero.comp hroot

/-- Parameter motion obtained by advancing the regular cusp coordinate linearly. -/
def parameterPath (s₀ v t : ℝ) : ℝ := realParameter (s₀ + v * t)

theorem hasDerivAt_parameterPath (s₀ v t : ℝ) :
    HasDerivAt (parameterPath s₀ v) ((1 - 2 * (s₀ + v * t)) * v) t := by
  convert (hasDerivAt_realParameter (s₀ + v * t)).comp t
    (((hasDerivAt_id t).const_mul v).const_add s₀) using 1
  simp

end FractalSync.JuliaCuspGeometry
