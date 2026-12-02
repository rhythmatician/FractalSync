import FractalSync.JuliaCantorCoding
import Mathlib.Analysis.Complex.LocallyUniformLimit
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import FractalSync.JuliaMotionDifferential

/-!
# Holomorphic parameter dependence of the constructed Cantor coding

On the open interior of the certified parameter rectangle, the literal finite
inverse-branch compositions are holomorphic. Their uniform geometric limit
therefore supplies actual complex derivatives for the constructed Julia motion.
-/

namespace FractalSync.JuliaCantorHolomorphic

open Set Filter Topology
open FractalSync.JuliaCantorRectangle
open FractalSync.JuliaCantorCoding

def parameterInterior : Set ℂ :=
  {c | 3 / 2 < c.re ∧ c.re < 13 / 8 ∧ |c.im| < 1 / 8}

theorem parameterInterior_subset : parameterInterior ⊆ parameterPatch :=
  fun _ h => ⟨h.1.le, h.2.1.le, h.2.2.le⟩

theorem isOpen_parameterInterior : IsOpen parameterInterior := by
  exact (isOpen_lt continuous_const Complex.continuous_re).inter
    ((isOpen_lt Complex.continuous_re continuous_const).inter
      (isOpen_lt Complex.continuous_im.abs continuous_const))

theorem sub_mem_slitPlane {c z : ℂ} (hc : c ∈ parameterPatch)
    (hz : z ∈ inverseDomain) : c - z ∈ Complex.slitPlane := by
  apply Complex.mem_slitPlane_iff.mpr
  left
  linarith [hc.1, (abs_le.mp hz.1).2, Complex.sub_re c z]

theorem inverseBranch_differentiableAt {f : ℂ → ℂ} {c : ℂ}
    (hc : c ∈ parameterPatch) (hz : f c ∈ inverseDomain)
    (hf : DifferentiableAt ℂ f c) (b : Bool) :
    DifferentiableAt ℂ (fun a => inverseBranch a b (f a)) c := by
  have h : DifferentiableAt ℂ (fun a => upperBranch a (f a)) c :=
    (differentiableAt_const Complex.I).mul
      ((differentiableAt_id.sub hf).cpow_const (sub_mem_slitPlane hc hz))
  cases b with
  | false => simpa only [inverseBranch, Bool.false_eq_true, if_false] using h
  | true =>
    simpa only [inverseBranch, Bool.true_eq, if_true] using h.neg

theorem addressPrefix_differentiableAt {c : ℂ} (hc : c ∈ parameterPatch)
    (ω : ℕ → Bool) (N : ℕ) :
    DifferentiableAt ℂ (fun a => addressPrefix a ω N) c := by
  induction N generalizing ω with
  | zero => exact differentiableAt_const 0
  | succ N ih =>
    exact inverseBranch_differentiableAt hc
      (addressPrefix_mem_inverseDomain hc (fun n => ω (n + 1)) N)
      (ih (fun n => ω (n + 1))) (ω 0)

theorem addressPrefix_tendstoUniformlyOn (ω : ℕ → Bool) :
    TendstoUniformlyOn (fun N c => addressPrefix c ω N) (fun c => addressPoint c ω)
      atTop parameterPatch := by
  have hlim : Tendsto (fun N : ℕ => 6 * (3 / 4 : ℝ) ^ N) atTop (𝓝 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one
      (by norm_num : (0 : ℝ) ≤ 3 / 4) (by norm_num : (3 / 4 : ℝ) < 1)).const_mul 6
  apply Metric.tendstoUniformlyOn_iff.mpr
  intro ε hε
  filter_upwards [hlim.eventually (gt_mem_nhds hε)] with N hN
  exact fun c hc => (dist_comm _ _).trans_lt ((addressPrefix_error hc ω N).trans_lt hN)

/-- The constructed coding is holomorphic in the parameter on the open patch. -/
theorem differentiableOn_addressPoint (ω : ℕ → Bool) :
    DifferentiableOn ℂ (fun c => addressPoint c ω) parameterInterior := by
  exact ((addressPrefix_tendstoUniformlyOn ω).mono parameterInterior_subset).tendstoLocallyUniformlyOn.differentiableOn
    (Filter.Eventually.of_forall (fun N c hc =>
      (addressPrefix_differentiableAt (parameterInterior_subset hc) ω N).differentiableWithinAt))
    isOpen_parameterInterior

theorem hasDerivAt_addressPoint {c : ℂ} (hc : c ∈ parameterInterior)
    (ω : ℕ → Bool) :
    HasDerivAt (fun a => addressPoint a ω) (deriv (fun a => addressPoint a ω) c) c := by
  exact ((differentiableOn_addressPoint ω).differentiableAt
    (isOpen_parameterInterior.mem_nhds hc)).hasDerivAt

theorem addressPoint_lipschitzOn (ω : ℕ → Bool) :
    LipschitzOnWith 3 (fun c => addressPoint c ω) parameterPatch := by
  exact LipschitzOnWith.of_dist_le_mul fun _ hc _ hd => addressPoint_dist_le hc hd ω

theorem norm_deriv_addressPoint_le {c : ℂ} (hc : c ∈ parameterInterior)
    (ω : ℕ → Bool) : ‖deriv (fun a => addressPoint a ω) c‖ ≤ 3 := by
  exact norm_deriv_le_of_lipschitzOn
    (Filter.mem_of_superset (isOpen_parameterInterior.mem_nhds hc) parameterInterior_subset)
    (addressPoint_lipschitzOn ω)

/-- The actual parameter response of an infinitely coded point. -/
noncomputable def response (c : ℂ) (ω : ℕ → Bool) : ℂ :=
  deriv (fun a => addressPoint a ω) c

theorem response_recurrence {c : ℂ} (hc : c ∈ parameterInterior)
    (ω : ℕ → Bool) :
    response c (fun n => ω (n + 1)) = 1 + 2 * addressPoint c ω * response c ω := by
  have hrel : (fun a => addressPoint a (fun n => ω (n + 1))) =ᶠ[𝓝 c]
      fun a => (addressPoint a ω) ^ 2 + a :=
    Filter.mem_of_superset (isOpen_parameterInterior.mem_nhds hc)
      (fun a ha => (addressPoint_shift (parameterInterior_subset ha) ω).symm)
  simpa only [response, add_comm] using
    FractalSync.JuliaMotionDifferential.quadratic_parameter_response
      (hasDerivAt_addressPoint hc ω)
      (hasDerivAt_addressPoint hc (fun n => ω (n + 1))) hrel

end FractalSync.JuliaCantorHolomorphic
