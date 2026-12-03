import FractalSync.JuliaEffectSpectrum
import FractalSync.ApparentScaling
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.Complex.RealDeriv

/-!
# The marked Julia fixed-point branch

The principal square root is expressed as `z ^ (1 / 2 : ℂ)`, as in
`OrbitTrapContours`. The branch cut, the neutral boundary and the vanishing
multiplier are separate conditions. All statements concern exact complex
arithmetic and the selected fixed point, not rendered image landmarks.
-/

namespace FractalSync.JuliaMarkedBranch

open Filter Topology
open FractalSync.JuliaEffectSpectrum (parameterFromMultiplier inverseLogResponse)
open FractalSync.PeriodTwoAttachment (quadratic)
open scoped ComplexConjugate

noncomputable section

/-- The principal-square-root choice used by the marked Julia inverse return. -/
def markedMultiplier (c : ℂ) : ℂ := 1 - (1 - 4 * c) ^ (1 / 2 : ℂ)

/-- The multiplier of the other quadratic fixed point. -/
def competingMultiplier (c : ℂ) : ℂ := 2 - markedMultiplier c

/-- Parameters off the closed real discriminant cut `[1/4, ∞)`. -/
def branchDomain (c : ℂ) : Prop := 1 - 4 * c ∈ Complex.slitPlane

/-- The marked branch with a repelling fixed point. -/
def repellingDomain (c : ℂ) : Prop := branchDomain c ∧ 1 < ‖markedMultiplier c‖

/-- Inverse-return log scale in natural-log units. -/
def inverseScale (c : ℂ) : ℝ := -Real.log ‖markedMultiplier c‖

/-- Circle-valued inverse-return turn; its unit-norm theorem requires a nonzero multiplier. -/
def inverseTurn (c : ℂ) : ℂ := conj (markedMultiplier c) / (‖markedMultiplier c‖ : ℂ)

/-- A local signed turn increment centered at the base multiplier. -/
def localTurn (base c : ℂ) : ℝ :=
  (-Complex.log ((markedMultiplier base)⁻¹ * markedMultiplier c)).im

private theorem principalRoot_re_pos {z : ℂ} (hz : z ∈ Complex.slitPlane) :
    0 < (z ^ (1 / 2 : ℂ)).re := by
  rw [Complex.cpow_def_of_ne_zero (Complex.slitPlane_ne_zero hz), Complex.exp_re]
  apply mul_pos (Real.exp_pos _)
  norm_num [Complex.mul_im, Complex.div_im]
  apply Real.cos_pos_of_mem_Ioo
  have hlt := lt_of_le_of_ne (Complex.arg_le_pi z) (Complex.slitPlane_arg_ne_pi hz)
  constructor <;> simp only [Complex.log_im] <;> linarith [Complex.neg_pi_lt_arg z]

/-- The removed set is the real ray beginning at the fixed-point collision. -/
theorem branchDomain_iff (c : ℂ) :
    branchDomain c ↔ c.re < 1 / 4 ∨ c.im ≠ 0 := by
  simp [branchDomain, Complex.mem_slitPlane_iff]
  exact or_congr (by norm_num; constructor <;> intro h <;> linarith) Iff.rfl

theorem not_branchDomain_iff (c : ℂ) :
    ¬branchDomain c ↔ c.im = 0 ∧ 1 / 4 ≤ c.re := by
  simp only [branchDomain_iff, not_or, not_lt, not_not, and_comm]

theorem markedMultiplier_re_lt_one {c : ℂ} (hc : branchDomain c) :
    (markedMultiplier c).re < 1 := by
  simpa [markedMultiplier] using principalRoot_re_pos hc

theorem discriminant_parameter (m : ℂ) :
    1 - 4 * parameterFromMultiplier m = (1 - m) ^ 2 := by
  change 1 - 4 * (m * (2 - m) / 4) = (1 - m) ^ 2
  ring

/-- The inverse polynomial chooses the original multiplier in the open left half-plane. -/
theorem markedMultiplier_parameter {m : ℂ} (hm : m.re < 1) :
    markedMultiplier (parameterFromMultiplier m) = m := by
  rw [markedMultiplier, discriminant_parameter, one_div,
    Complex.sq_cpow_two_inv (by simpa using hm), sub_sub_cancel]

theorem parameter_markedMultiplier (c : ℂ) :
    parameterFromMultiplier (markedMultiplier c) = c := by
  have hs : ((1 - 4 * c) ^ (1 / 2 : ℂ)) ^ (2 : ℕ) = 1 - 4 * c := by
    simpa only [one_div] using Complex.cpow_ofNat_inv_pow (1 - 4 * c) 2
  change (1 - (1 - 4 * c) ^ (1 / 2 : ℂ)) *
    (2 - (1 - (1 - 4 * c) ^ (1 / 2 : ℂ))) / 4 = c
  linear_combination -hs / 4

private theorem square_mem_slitPlane {z : ℂ} (hz : 0 < z.re) :
    z ^ (2 : ℕ) ∈ Complex.slitPlane := by
  rw [Complex.mem_slitPlane_iff]
  by_cases hi : z.im = 0
  · exact Or.inl (by simpa [pow_two, Complex.mul_re, hi] using mul_pos hz hz)
  · exact Or.inr (by
      simpa only [pow_two, Complex.mul_im, mul_comm z.im z.re, ← two_mul] using
        mul_ne_zero (by norm_num : (2 : ℝ) ≠ 0) (mul_ne_zero hz.ne' hi))

theorem branchDomain_parameter {m : ℂ} (hm : m.re < 1) :
    branchDomain (parameterFromMultiplier m) := by
  simpa only [branchDomain, discriminant_parameter] using
    square_mem_slitPlane (z := 1 - m) (by simpa using hm)

/-- Exact correspondence between the selected branch and the multiplier half-plane. -/
theorem branch_correspondence (c m : ℂ) :
    parameterFromMultiplier m = c ∧ m.re < 1 ↔
      branchDomain c ∧ markedMultiplier c = m := by
  constructor
  · rintro ⟨rfl, hm⟩
    exact ⟨branchDomain_parameter hm, markedMultiplier_parameter hm⟩
  · rintro ⟨hc, rfl⟩
    exact ⟨parameter_markedMultiplier c, markedMultiplier_re_lt_one hc⟩

theorem isOpen_branchDomain : IsOpen {c : ℂ | branchDomain c} :=
  Complex.isOpen_slitPlane.preimage (continuous_const.sub (continuous_const.mul continuous_id))

theorem markedMultiplier_zero_iff (c : ℂ) : markedMultiplier c = 0 ↔ c = 0 := by
  constructor
  · intro h
    simpa [h, parameterFromMultiplier, MainCardioidRuler.parameter] using
      (parameter_markedMultiplier c).symm
  · rintro rfl
    simp [markedMultiplier]

theorem markedMultiplier_one_iff (c : ℂ) : markedMultiplier c = 1 ↔ c = 1 / 4 := by
  constructor
  · intro h
    convert (parameter_markedMultiplier c).symm using 1
    norm_num [h, parameterFromMultiplier, MainCardioidRuler.parameter]
  · rintro rfl
    norm_num [markedMultiplier]

theorem branchDomain_simple {c : ℂ} (hc : branchDomain c) :
    1 - markedMultiplier c ≠ 0 := by
  have hm : markedMultiplier c ≠ 1 := fun h => by
    simpa [h] using markedMultiplier_re_lt_one hc
  exact sub_ne_zero.mpr hm.symm

theorem repellingDomain_ne_zero {c : ℂ} (hc : repellingDomain c) :
    markedMultiplier c ≠ 0 := norm_pos_iff.mp (lt_trans zero_lt_one hc.2)

theorem repellingDomain_not_neutral {c : ℂ} (hc : repellingDomain c) :
    ‖markedMultiplier c‖ ≠ 1 := ne_of_gt hc.2

theorem repellingDomain_parameter {m : ℂ} (hm : m.re < 1) :
    repellingDomain (parameterFromMultiplier m) ↔ 1 < ‖m‖ := by
  simp [repellingDomain, branchDomain_parameter hm, markedMultiplier_parameter hm]

/-- This is an actual fixed point of the selected quadratic map. -/
theorem marked_fixed (c : ℂ) :
    quadratic c (markedMultiplier c / 2) = markedMultiplier c / 2 := by
  simpa only [parameter_markedMultiplier] using
    JuliaEffectSpectrum.parameterFromMultiplier_fixed (markedMultiplier c)

theorem differentiableAt_markedMultiplier {c : ℂ} (hc : branchDomain c) :
    DifferentiableAt ℂ markedMultiplier c := by
  exact (((((hasDerivAt_id c).const_mul (4 : ℂ)).const_sub 1).cpow_const hc).const_sub
    1).differentiableAt

/-- The selected branch has the fixed-point derivative throughout its open domain. -/
theorem hasDerivAt_markedMultiplier {c : ℂ} (hc : branchDomain c) :
    HasDerivAt markedMultiplier (2 / (1 - markedMultiplier c)) c := by
  have h := (differentiableAt_markedMultiplier hc).hasDerivAt
  have htwo : 2 * (markedMultiplier c / 2) = markedMultiplier c := by ring
  have hd := JuliaEyeDynamics.fixedPoint_branch_derivative (h.div_const 2)
    (Filter.Eventually.of_forall marked_fixed)
    (by simpa only [htwo] using branchDomain_simple hc)
  convert h using 1
  rw [htwo] at hd
  linear_combination -2 * hd

/-- A centered logarithm is regular even when the multiplier lies on the negative real axis. -/
theorem hasDerivAt_centeredInverseLog {c : ℂ} (hc : branchDomain c)
    (hn : markedMultiplier c ≠ 0) :
    HasDerivAt (fun a => -Complex.log ((markedMultiplier c)⁻¹ * markedMultiplier a))
      (inverseLogResponse (markedMultiplier c)) c := by
  have htwo (z : ℂ) : 2 * (z / 2) = z := by ring
  simpa only [htwo] using JuliaEffectSpectrum.centered_inverseLog_derivative
    ((hasDerivAt_markedMultiplier hc).div_const 2)
    (Filter.Eventually.of_forall marked_fixed)
    (by simpa only [htwo] using branchDomain_simple hc)
    (by simpa only [htwo] using hn)

/-- The actual real scale differential is the real row of complex multiplication by `g`. -/
theorem hasFDerivAt_inverseScale {c : ℂ} (hc : branchDomain c)
    (hn : markedMultiplier c ≠ 0) :
    HasFDerivAt inverseScale
      (Complex.reCLM.comp (inverseLogResponse (markedMultiplier c) • (1 : ℂ →L[ℝ] ℂ))) c := by
  have h := (ApparentScaling.hasFDerivAt_log_norm
    (hasDerivAt_markedMultiplier hc).complexToReal_fderiv hn).neg
  convert h using 1
  ext v
  simp [ApparentScaling.radialRate_apply]
  change (inverseLogResponse (markedMultiplier c) * v).re =
    (-(2 / (1 - markedMultiplier c) * v / markedMultiplier c)).re
  congr 1
  simp only [inverseLogResponse, div_eq_mul_inv, mul_inv_rev]
  ring

theorem hasFDerivAt_localTurn {c : ℂ} (hc : branchDomain c)
    (hn : markedMultiplier c ≠ 0) :
    HasFDerivAt (localTurn c)
      (Complex.imCLM.comp (inverseLogResponse (markedMultiplier c) • (1 : ℂ →L[ℝ] ℂ))) c := by
  exact Complex.imCLM.hasFDerivAt.comp c (hasDerivAt_centeredInverseLog hc hn).complexToReal_fderiv

/-- Signed scale and local turn are the two components of one conformal differential. -/
theorem response_differentials {c : ℂ} (hc : branchDomain c)
    (hn : markedMultiplier c ≠ 0) (v : ℂ) :
    (fderiv ℝ inverseScale c v : ℂ) + Complex.I * (fderiv ℝ (localTurn c) c v : ℂ) =
      inverseLogResponse (markedMultiplier c) * v := by
  rw [(hasFDerivAt_inverseScale hc hn).fderiv, (hasFDerivAt_localTurn hc hn).fderiv]
  simpa [mul_comm] using Complex.re_add_im (inverseLogResponse (markedMultiplier c) * v)

theorem repelling_response_ne_zero {c : ℂ} (hc : repellingDomain c) :
    inverseLogResponse (markedMultiplier c) ≠ 0 :=
  JuliaEffectSpectrum.inverseLogResponse_ne_zero (repellingDomain_ne_zero hc)
    (branchDomain_simple hc.1)

theorem inverseTurn_norm {c : ℂ} (hn : markedMultiplier c ≠ 0) : ‖inverseTurn c‖ = 1 := by
  simp [inverseTurn, norm_ne_zero_iff.mpr hn]

/-- Normalized conjugation keeps only the signed turn of a complex exponential. -/
theorem normalized_conj_exp (z : ℂ) :
    conj (Complex.exp z) / (‖Complex.exp z‖ : ℂ) =
      Complex.exp (-(z.im : ℂ) * Complex.I) := by
  rw [← Complex.exp_conj, Complex.norm_exp, Complex.ofReal_exp, ← Complex.exp_sub]
  congr 1
  apply Complex.ext <;> simp

private theorem exp_neg_log_im {z : ℂ} (hz : z ≠ 0) :
    Complex.exp (-((Complex.log z).im : ℂ) * Complex.I) = conj z / (‖z‖ : ℂ) := by
  simpa only [Complex.exp_log hz] using (normalized_conj_exp (Complex.log z)).symm

/-- The centered real angle lifts the ratio of the circle-valued turns. -/
theorem localTurn_exp {base c : ℂ} (hb : markedMultiplier base ≠ 0)
    (hc : markedMultiplier c ≠ 0) :
    Complex.exp ((localTurn base c : ℂ) * Complex.I) = inverseTurn c / inverseTurn base := by
  rw [localTurn, Complex.neg_im, Complex.ofReal_neg,
    exp_neg_log_im (mul_ne_zero (inv_ne_zero hb) hc)]
  simp only [inverseTurn, map_mul, map_inv₀, norm_mul, norm_inv,
    Complex.ofReal_mul, Complex.ofReal_inv, div_eq_mul_inv, mul_inv_rev, inv_inv]
  ring

theorem localTurn_self {c : ℂ} (hc : markedMultiplier c ≠ 0) : localTurn c c = 0 := by
  simp [localTurn, inv_mul_cancel₀ hc]

/-- The unit-circle observable is continuous across the principal-angle seam. -/
theorem continuousAt_inverseTurn {c : ℂ} (hc : branchDomain c)
    (hn : markedMultiplier c ≠ 0) : ContinuousAt inverseTurn c := by
  have h := (hasDerivAt_markedMultiplier hc).continuousAt
  exact (Complex.continuous_conj.continuousAt.comp h).div
    (Complex.continuous_ofReal.continuousAt.comp h.norm)
    (Complex.ofReal_ne_zero.mpr (norm_ne_zero_iff.mpr hn))

theorem parameter_reflection (m : ℂ) :
    parameterFromMultiplier (2 - m) = parameterFromMultiplier m := by
  change (2 - m) * (2 - (2 - m)) / 4 = m * (2 - m) / 4
  ring

theorem parameter_competingMultiplier (c : ℂ) :
    parameterFromMultiplier (competingMultiplier c) = c := by
  rw [competingMultiplier, parameter_reflection, parameter_markedMultiplier]

theorem competing_fixed (c : ℂ) :
    quadratic c (competingMultiplier c / 2) = competingMultiplier c / 2 := by
  simpa only [parameter_competingMultiplier] using
    JuliaEffectSpectrum.parameterFromMultiplier_fixed (competingMultiplier c)

theorem competingMultiplier_re_gt_one {c : ℂ} (hc : branchDomain c) :
    1 < (competingMultiplier c).re := by
  change 1 < 2 - (markedMultiplier c).re
  linarith [markedMultiplier_re_lt_one hc]

theorem branches_distinct {c : ℂ} (hc : branchDomain c) :
    competingMultiplier c ≠ markedMultiplier c := by
  intro h
  exact (not_lt_of_ge (markedMultiplier_re_lt_one hc).le)
    (h ▸ competingMultiplier_re_gt_one hc)

/-- Every repelling parameter has a neighborhood on which both validity conditions persist. -/
theorem isOpen_repellingDomain : IsOpen {c : ℂ | repellingDomain c} := by
  apply isOpen_iff_mem_nhds.mpr
  intro c hc
  have hn := (hasDerivAt_markedMultiplier hc.1).continuousAt.norm.eventually
    (eventually_gt_nhds hc.2)
  exact Filter.inter_mem (isOpen_branchDomain.mem_nhds hc.1) hn

end

end FractalSync.JuliaMarkedBranch
