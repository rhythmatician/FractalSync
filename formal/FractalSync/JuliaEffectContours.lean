import FractalSync.JuliaMarkedBranch
import Mathlib.Analysis.Complex.RealDeriv

/-!
# Finite Julia inverse-return contours

Constant signed log-scale and turn rates give an exponential path in multiplier
coordinates and a polynomial path in parameter coordinates. Statements about
the marked repelling branch require the indicated domain restrictions at every
time where they are used.
-/

namespace FractalSync.JuliaEffectContours

open Filter Topology
open FractalSync.JuliaEffectSpectrum
open FractalSync.JuliaMarkedBranch
open scoped ComplexConjugate

noncomputable section

/-- Multiplier path for the prescribed signed rate `r.re + i * r.im`. -/
def multiplierPath (m r : ℂ) (τ : ℝ) : ℂ := m * Complex.exp (-r * (τ : ℂ))

/-- Exact parameter path obtained from the fixed-point multiplier polynomial. -/
def parameterPath (m r : ℂ) (τ : ℝ) : ℂ :=
  parameterFromMultiplier (multiplierPath m r τ)

theorem hasDerivAt_multiplierPath (m r : ℂ) (τ : ℝ) :
    HasDerivAt (multiplierPath m r) (-r * multiplierPath m r τ) τ := by
  convert (((Complex.hasDerivAt_exp (-r * (τ : ℂ))).comp (τ : ℂ)
    ((hasDerivAt_id (τ : ℂ)).const_mul (-r))).comp_ofReal).const_mul m using 1
  simp [multiplierPath, mul_comm, mul_left_comm]

theorem multiplierPath_zero (m r : ℂ) : multiplierPath m r 0 = m := by
  simp [multiplierPath]

theorem multiplierPath_ne_zero {m : ℂ} (hm : m ≠ 0) (r : ℂ) (τ : ℝ) :
    multiplierPath m r τ ≠ 0 := by
  exact mul_ne_zero hm (Complex.exp_ne_zero _)

theorem norm_multiplierPath (m r : ℂ) (τ : ℝ) :
    ‖multiplierPath m r τ‖ = ‖m‖ * Real.exp (-r.re * τ) := by
  simp [multiplierPath, Complex.norm_exp]

theorem hasDerivAt_parameterPath (m r : ℂ) (τ : ℝ) :
    HasDerivAt (parameterPath m r)
      (((1 - multiplierPath m r τ) / 2) * (-r * multiplierPath m r τ)) τ := by
  simpa [parameterPath, parameterFromMultiplier] using
    (MainCardioidRuler.hasDerivAt_parameter (multiplierPath m r τ)).complexToReal_fderiv
      |>.comp_hasDerivAt τ (hasDerivAt_multiplierPath m r τ)

/-- Algebraic derivative formula. Its inverse-controller interpretation requires
the nonzero and simple-multiplier hypotheses in `response_parameterPath`. -/
theorem hasDerivAt_parameterPath_inverse (m r : ℂ) (τ : ℝ) :
    HasDerivAt (parameterPath m r)
      (r / inverseLogResponse (multiplierPath m r τ)) τ := by
  convert hasDerivAt_parameterPath m r τ using 1
  unfold inverseLogResponse
  field_simp

theorem response_parameterPath {m : ℂ} (hm : m ≠ 0) (r : ℂ) (τ : ℝ)
    (hs : 1 - multiplierPath m r τ ≠ 0) :
    inverseLogResponse (multiplierPath m r τ) * deriv (parameterPath m r) τ = r := by
  rw [(hasDerivAt_parameterPath_inverse m r τ).deriv]
  exact mul_div_cancel₀ r (inverseLogResponse_ne_zero (multiplierPath_ne_zero hm r τ) hs)

theorem logScale_multiplierPath {m : ℂ} (hm : m ≠ 0) (r : ℂ) (τ : ℝ) :
    -Real.log ‖multiplierPath m r τ‖ = -Real.log ‖m‖ + r.re * τ := by
  rw [norm_multiplierPath, Real.log_mul (norm_ne_zero_iff.mpr hm) (Real.exp_ne_zero _),
    Real.log_exp]
  ring

theorem inverseTurn_multiplierPath (m r : ℂ) (τ : ℝ) :
    conj (multiplierPath m r τ) / (‖multiplierPath m r τ‖ : ℂ) =
      (conj m / (‖m‖ : ℂ)) * Complex.exp ((r.im * τ : ℝ) * Complex.I) := by
  simp only [multiplierPath, map_mul, norm_mul, Complex.ofReal_mul, mul_div_mul_comm,
    normalized_conj_exp]
  simp

theorem markedMultiplier_parameterPath {m r : ℂ} {τ : ℝ}
    (hbranch : (multiplierPath m r τ).re < 1) :
    markedMultiplier (parameterPath m r τ) = multiplierPath m r τ :=
  markedMultiplier_parameter hbranch

theorem repelling_parameterPath_iff {m r : ℂ} {τ : ℝ}
    (hbranch : (multiplierPath m r τ).re < 1) :
    repellingDomain (parameterPath m r τ) ↔ 1 < ‖multiplierPath m r τ‖ :=
  repellingDomain_parameter hbranch

theorem inverseScale_parameterPath {m r : ℂ} {τ : ℝ} (hm : m ≠ 0)
    (hbranch : (multiplierPath m r τ).re < 1) :
    inverseScale (parameterPath m r τ) = -Real.log ‖m‖ + r.re * τ := by
  rw [inverseScale, markedMultiplier_parameterPath hbranch, logScale_multiplierPath hm]

theorem inverseTurn_parameterPath {m r : ℂ} {τ : ℝ}
    (hbranch : (multiplierPath m r τ).re < 1) :
    inverseTurn (parameterPath m r τ) =
      (conj m / (‖m‖ : ℂ)) * Complex.exp ((r.im * τ : ℝ) * Complex.I) := by
  rw [inverseTurn, markedMultiplier_parameterPath hbranch, inverseTurn_multiplierPath]

theorem hasDerivAt_centeredLog_parameterPath {m : ℂ} (hm : m ≠ 0) (r : ℂ) (τ : ℝ)
    (hbranch : (multiplierPath m r τ).re < 1) :
    HasDerivAt (fun t : ℝ =>
      -Complex.log ((markedMultiplier (parameterPath m r τ))⁻¹ *
        markedMultiplier (parameterPath m r t))) r τ := by
  have hn : markedMultiplier (parameterPath m r τ) ≠ 0 := by
    simpa only [markedMultiplier_parameterPath hbranch] using multiplierPath_ne_zero hm r τ
  have hd := (hasDerivAt_centeredInverseLog (branchDomain_parameter hbranch) hn).complexToReal_fderiv
    |>.comp_hasDerivAt τ (hasDerivAt_parameterPath_inverse m r τ)
  have hs : 1 - multiplierPath m r τ ≠ 0 := by
    simpa only [markedMultiplier_parameter hbranch] using
      branchDomain_simple (branchDomain_parameter hbranch)
  simpa [Function.comp_def, parameterPath, markedMultiplier_parameter hbranch,
    mul_div_cancel₀ r (inverseLogResponse_ne_zero (multiplierPath_ne_zero hm r τ) hs)] using hd

/-- Every point of a branch-valid pure-turn path stays in the same scale level set. -/
theorem constantScale_path {m r : ℂ} {I : Set ℝ} (hm : m ≠ 0) (hr : r.re = 0)
    (hbranch : ∀ τ ∈ I, (multiplierPath m r τ).re < 1) :
    ∀ τ ∈ I, inverseScale (parameterPath m r τ) = -Real.log ‖m‖ := by
  intro τ hτ
  simpa [hr] using inverseScale_parameterPath hm (hbranch τ hτ)

/-- Every point of a branch-valid pure-scale path stays in the same circle-valued turn level set. -/
theorem constantTurn_path {m r : ℂ} {I : Set ℝ} (hr : r.im = 0)
    (hbranch : ∀ τ ∈ I, (multiplierPath m r τ).re < 1) :
    ∀ τ ∈ I, inverseTurn (parameterPath m r τ) = conj m / (‖m‖ : ℂ) := by
  intro τ hτ
  simpa [hr] using inverseTurn_parameterPath (hbranch τ hτ)

theorem parameterPath_zero (m r : ℂ) : parameterPath m r 0 = parameterFromMultiplier m := by
  rw [parameterPath, multiplierPath_zero]

/-- Every prescribed rate has a local path within the marked repelling domain. -/
theorem eventually_repelling_parameterPath {c : ℂ} (hc : repellingDomain c) (r : ℂ) :
    ∀ᶠ τ in 𝓝 (0 : ℝ), (multiplierPath (markedMultiplier c) r τ).re < 1 ∧
      repellingDomain (parameterPath (markedMultiplier c) r τ) := by
  have hc0 : repellingDomain (parameterPath (markedMultiplier c) r 0) := by
    simpa only [parameterPath_zero, parameter_markedMultiplier] using hc
  have hp := (hasDerivAt_parameterPath (markedMultiplier c) r 0).continuousAt.eventually
    (isOpen_repellingDomain.mem_nhds hc0)
  have hbr : ∀ᶠ τ in 𝓝 (0 : ℝ), (multiplierPath (markedMultiplier c) r τ).re < 1 :=
    (Complex.continuous_re.continuousAt.comp
      (hasDerivAt_multiplierPath (markedMultiplier c) r 0).continuousAt).eventually_lt
      continuousAt_const (by
        simpa only [Function.comp_apply, multiplierPath_zero] using markedMultiplier_re_lt_one hc.1)
  exact hbr.and hp

/-- The scale levels are exactly circles in the nonzero multiplier coordinate. -/
theorem scale_level_iff_norm {c d : ℂ}
    (hc : markedMultiplier c ≠ 0) (hd : markedMultiplier d ≠ 0) :
    inverseScale c = inverseScale d ↔ ‖markedMultiplier c‖ = ‖markedMultiplier d‖ := by
  simp only [inverseScale, neg_inj]
  exact Real.log_injOn_pos.eq_iff (norm_pos_iff.mpr hc) (norm_pos_iff.mpr hd)

/-- A turn level is exactly a positive radial line in multiplier coordinates. -/
theorem turn_level_iff_radial {c d : ℂ}
    (hc : markedMultiplier c ≠ 0) (hd : markedMultiplier d ≠ 0) :
    inverseTurn c = inverseTurn d ↔ markedMultiplier d =
      ((‖markedMultiplier d‖ / ‖markedMultiplier c‖ : ℝ) : ℂ) * markedMultiplier c := by
  have hcn : (‖markedMultiplier c‖ : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (norm_ne_zero_iff.mpr hc)
  have hdn : (‖markedMultiplier d‖ : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (norm_ne_zero_iff.mpr hd)
  rw [← (starRingEnd ℂ).injective.eq_iff]
  simp [inverseTurn, Complex.ofReal_div, div_eq_div_iff hcn hdn]
  rw [div_mul_eq_mul_div, eq_div_iff hcn, mul_comm (‖markedMultiplier d‖ : ℂ), eq_comm]

end

end FractalSync.JuliaEffectContours
