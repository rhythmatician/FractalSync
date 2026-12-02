import FractalSync.JuliaCantorMotion
import FractalSync.JuliaCantorHolomorphic
import Mathlib.Topology.Homeomorph.Lemmas
import Mathlib.Topology.UniformSpace.UniformApproximation

/-!
# Cantor coding and actual Julia homeomorphisms

Finite inverse compositions depend on finitely many discrete address symbols.
Their uniform convergence makes the complete coding continuous. Compactness of
binary address space upgrades its proved bijection to a homeomorphism, and
address-preserving parameter transport is therefore a genuine topological
conjugacy of the actual Julia sets.
-/

namespace FractalSync.JuliaCantorTopology

open Set Filter Topology
open FractalSync.QuadraticJuliaSet
open FractalSync.JuliaCantorRectangle
open FractalSync.JuliaCantorCoding
open FractalSync.JuliaCantorFrontier
open FractalSync.JuliaCantorMotion
open FractalSync.JuliaCantorHolomorphic

noncomputable section

theorem continuous_addressPrefix (c : ℂ) (N : ℕ) :
    Continuous (fun ω : ℕ → Bool => addressPrefix c ω N) := by
  let extend (v : Fin N → Bool) (n : ℕ) : Bool :=
    if h : n < N then v ⟨n, h⟩ else false
  have hcont : Continuous (fun ω : ℕ → Bool =>
      addressPrefix c (extend (fun i : Fin N => ω i)) N) :=
    (continuous_of_discreteTopology : Continuous
      (fun v : Fin N → Bool => addressPrefix c (extend v) N)).comp
      (show Continuous (fun ω : ℕ → Bool => fun i : Fin N => ω i) from
        continuous_pi (fun i : Fin N => continuous_apply (i : ℕ)))
  exact hcont.congr (fun ω => addressPrefix_congr c N (fun n hn => by simp [extend, hn]))

theorem prefix_tendstoUniformly_in_address {c : ℂ} (hc : c ∈ parameterPatch) :
    TendstoUniformly (fun N ω => addressPrefix c ω N) (addressPoint c) atTop := by
  have hlim : Tendsto (fun N : ℕ => 6 * (3 / 4 : ℝ) ^ N) atTop (𝓝 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one
      (by norm_num : (0 : ℝ) ≤ 3 / 4) (by norm_num : (3 / 4 : ℝ) < 1)).const_mul 6
  exact Metric.tendstoUniformly_iff.mpr (fun ε hε =>
    (hlim.eventually (gt_mem_nhds hε)).mono (fun N hN ω =>
      (dist_comm _ _).trans_lt ((addressPrefix_error hc ω N).trans_lt hN)))

theorem continuous_addressPoint {c : ℂ} (hc : c ∈ parameterPatch) :
    Continuous (addressPoint c) := by
  exact (prefix_tendstoUniformly_in_address hc).continuous
    (Filter.Eventually.of_forall (continuous_addressPrefix c))

/-- The constructed coding and the actual forward-orbit label extraction are inverse. -/
def codingEquiv {c : ℂ} (hc : c ∈ parameterPatch) : (ℕ → Bool) ≃ filledJulia c where
  toFun ω := ⟨addressPoint c ω, addressPoint_mem_filledJulia hc ω⟩
  invFun z := addressOf c z
  left_inv := addressOf_addressPoint hc
  right_inv z := Subtype.ext (addressPoint_addressOf hc z.property)

/-- The full bounded-orbit set is homeomorphic to binary Cantor address space. -/
def codingHomeomorph {c : ℂ} (hc : c ∈ parameterPatch) : (ℕ → Bool) ≃ₜ filledJulia c :=
  Continuous.homeoOfEquivCompactToT2 (f := codingEquiv hc)
    ((continuous_addressPoint hc).subtype_mk (addressPoint_mem_filledJulia hc))

/-- The same homeomorphism targets the actual Julia frontier. -/
def juliaCodingHomeomorph {c : ℂ} (hc : c ∈ parameterPatch) : (ℕ → Bool) ≃ₜ julia c :=
  (codingHomeomorph hc).trans (Homeomorph.setCongr (julia_eq_filledJulia hc).symm)

/-- Actual parameter transport as a homeomorphism between Julia sets. -/
def motionHomeomorph {c d : ℂ} (hc : c ∈ parameterPatch) (hd : d ∈ parameterPatch) :
    julia c ≃ₜ julia d :=
  (juliaCodingHomeomorph hc).symm.trans (juliaCodingHomeomorph hd)

theorem motionHomeomorph_apply {c d : ℂ} (hc : c ∈ parameterPatch)
    (hd : d ∈ parameterPatch) (z : julia c) :
    (motionHomeomorph hc hd z : ℂ) = motion c d z := by
  rfl

theorem continuousOn_motion {c d : ℂ} (hc : c ∈ parameterPatch)
    (hd : d ∈ parameterPatch) : ContinuousOn (motion c d) (julia c) := by
  exact continuousOn_iff_continuous_restrict.mpr
    (continuous_subtype_val.comp (motionHomeomorph hc hd).continuous)

/-- The normalized transport is holomorphic in its target parameter. -/
theorem differentiableOn_motion (c z : ℂ) :
    DifferentiableOn ℂ (fun d => motion c d z) parameterInterior :=
  differentiableOn_addressPoint (addressOf c z)

end
end FractalSync.JuliaCantorTopology
