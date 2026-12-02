import FractalSync.ContractingAddress
import FractalSync.JuliaCantorRectangle
import FractalSync.JuliaCantorEnclosure

/-!
# Constructed symbolic coding of actual quadratic bounded orbits

The certified square-root branches define a contracting system on a common
complete rectangle. Its infinite address orbits have bounded actual quadratic
forward orbits, and every bounded quadratic orbit is recovered from its branch
labels. Uniform parameter and finite-depth error bounds follow from the same
construction.
-/

namespace FractalSync.JuliaCantorCoding

open Set Filter
open scoped NNReal Topology BoundedContinuousFunction
open FractalSync.QuadraticJuliaSet
open FractalSync.JuliaCantorRectangle

noncomputable section

instance : CompleteSpace inverseDomain := isClosed_inverseDomain.isComplete.completeSpace_coe

def branchSystem (c : ℂ) (hc : c ∈ parameterPatch) :
    ContractingAddress.System Bool inverseDomain where
  branch b z := ⟨inverseBranch c b z, inverseBranch_mem_inverseDomain hc b z.property⟩
  q := 3 / 4
  q_lt_one := by norm_num
  lipschitz := fun b => LipschitzWith.of_dist_le_mul fun z w => by
    simpa only [Subtype.dist_eq, NNReal.coe_div, NNReal.coe_ofNat, dist_self, add_zero]
      using inverseBranch_joint_bound hc hc b z.property w.property
  diameter := 6
  diameter_bound := fun z w => by
    have h := norm_sub_le (z : ℂ) (w : ℂ)
    change ‖(z : ℂ) - (w : ℂ)‖ ≤ 6
    linarith [norm_le_three_of_mem_inverseDomain z.property,
      norm_le_three_of_mem_inverseDomain w.property]
  seed := ⟨0, zero_mem_inverseDomain⟩

/-- A total parameter function; the constructed coding is used on the
certified patch and zero is assigned outside it. -/
def addressPoint (c : ℂ) (ω : ℕ → Bool) : ℂ := by
  classical
  exact if hc : c ∈ parameterPatch then
    ((branchSystem c hc).orbit ω 0 : ℂ) else 0

theorem addressPoint_eq {c : ℂ} (hc : c ∈ parameterPatch) (ω : ℕ → Bool) :
    addressPoint c ω = ((branchSystem c hc).orbit ω 0 : ℂ) := by
  simp only [addressPoint, dif_pos hc]

/-- Literal finite inverse-branch compositions with terminal point zero. -/
def addressPrefix (c : ℂ) : (ℕ → Bool) → ℕ → ℂ
  | _, 0 => 0
  | ω, N + 1 => inverseBranch c (ω 0) (addressPrefix c (fun n => ω (n + 1)) N)

/-- A depth-`N` composition depends only on its first `N` binary symbols. -/
theorem addressPrefix_congr (c : ℂ) (N : ℕ) {ω ν : ℕ → Bool}
    (h : ∀ n < N, ω n = ν n) : addressPrefix c ω N = addressPrefix c ν N := by
  induction N generalizing ω ν with
  | zero => rfl
  | succ N ih =>
    exact congrArg₂ (inverseBranch c) (h 0 (Nat.zero_lt_succ N))
      (ih (fun n hn => h (n + 1) (Nat.succ_lt_succ hn)))

theorem addressPrefix_mem_inverseDomain {c : ℂ} (hc : c ∈ parameterPatch)
    (ω : ℕ → Bool) (N : ℕ) : addressPrefix c ω N ∈ inverseDomain := by
  exact Nat.rec (motive := fun N => ∀ ω, addressPrefix c ω N ∈ inverseDomain)
    (fun _ => zero_mem_inverseDomain)
    (fun _ ih ω => inverseBranch_mem_inverseDomain hc (ω 0) (ih _)) N ω

theorem coe_finitePullback {c : ℂ} (hc : c ∈ parameterPatch)
    (ω : ℕ → Bool) (N n : ℕ) :
    ((branchSystem c hc).finitePullback ω ⟨0, zero_mem_inverseDomain⟩ N n : ℂ) =
      addressPrefix c (fun j => ω (n + j)) N := by
  induction N generalizing n with
  | zero => rfl
  | succ N ih =>
    rw [ContractingAddress.System.finitePullback_succ]
    change inverseBranch c (ω n)
      ((branchSystem c hc).finitePullback ω ⟨0, zero_mem_inverseDomain⟩ N (n + 1) : ℂ) = _
    simp only [ih, addressPrefix, Nat.add_zero, Nat.add_assoc, Nat.add_comm 1]

theorem addressPrefix_error {c : ℂ} (hc : c ∈ parameterPatch)
    (ω : ℕ → Bool) (N : ℕ) :
    dist (addressPrefix c ω N) (addressPoint c ω) ≤ 6 * (3 / 4 : ℝ) ^ N := by
  have h := (branchSystem c hc).finitePullback_error ω ⟨0, zero_mem_inverseDomain⟩ N 0
  change dist
    (((branchSystem c hc).finitePullback ω ⟨0, zero_mem_inverseDomain⟩ N 0 : inverseDomain) : ℂ)
    (((branchSystem c hc).orbit ω 0 : inverseDomain) : ℂ) ≤ (3 / 4 : ℝ) ^ N * 6 at h
  simpa only [coe_finitePullback, Nat.zero_add, ← addressPoint_eq hc, mul_comm] using h

theorem quadratic_orbit {c : ℂ} (hc : c ∈ parameterPatch)
    (ω : ℕ → Bool) (n : ℕ) :
    quadratic c ((branchSystem c hc).orbit ω n) =
      ((branchSystem c hc).orbit ω (n + 1) : ℂ) := by
  exact (congrArg (fun z : inverseDomain => quadratic c z)
    ((branchSystem c hc).orbit_coherent ω n)).symm.trans
    (quadratic_inverseBranch c (ω n) _)

theorem iterate_addressPoint {c : ℂ} (hc : c ∈ parameterPatch)
    (ω : ℕ → Bool) (n : ℕ) :
    (quadratic c)^[n] (addressPoint c ω) =
      ((branchSystem c hc).orbit ω n : ℂ) := by
  induction n with
  | zero => exact addressPoint_eq hc ω
  | succ n ih =>
    simpa only [Function.iterate_succ_apply', ih] using quadratic_orbit hc ω n

theorem addressPoint_mem_filledJulia {c : ℂ} (hc : c ∈ parameterPatch)
    (ω : ℕ → Bool) : addressPoint c ω ∈ filledJulia c := by
  have hbound (n : ℕ) : ‖(quadratic c)^[n] (addressPoint c ω)‖ ≤ 3 := by
    simpa only [iterate_addressPoint hc ω n] using
      norm_le_three_of_mem_inverseDomain ((branchSystem c hc).orbit ω n).property
  exact ⟨3, fun _ ⟨n, hn⟩ => hn ▸ hbound n⟩

theorem addressPoint_shift {c : ℂ} (hc : c ∈ parameterPatch)
    (ω : ℕ → Bool) :
    quadratic c (addressPoint c ω) = addressPoint c (fun n => ω (n + 1)) := by
  rw [addressPoint_eq hc, quadratic_orbit]
  exact ((addressPoint_eq hc _).trans
    (congrArg Subtype.val ((branchSystem c hc).orbit_shift ω 1 0))).symm

theorem addressPoint_dist_le {c d : ℂ} (hc : c ∈ parameterPatch)
    (hd : d ∈ parameterPatch) (ω : ℕ → Bool) :
    dist (addressPoint c ω) (addressPoint d ω) ≤ 3 * dist c d := by
  have hclose (b : Bool) (x : inverseDomain) :
      dist ((branchSystem c hc).branch b x) ((branchSystem d hd).branch b x) ≤
        (3 / 4 : ℝ) * dist c d := by
    simpa only [Subtype.dist_eq, branchSystem, dist_self, zero_add] using
      inverseBranch_joint_bound hc hd b x.property x.property
  have h := (branchSystem c hc).orbit_dist_le (branchSystem d hd) ω hclose 0
  change dist (((branchSystem c hc).orbit ω 0 : inverseDomain) : ℂ)
    (((branchSystem d hd).orbit ω 0 : inverseDomain) : ℂ) ≤
      (3 / 4 : ℝ) * dist c d / (1 - (3 / 4 : ℝ)) at h
  simpa only [← addressPoint_eq hc, ← addressPoint_eq hd,
    show (3 / 4 : ℝ) * dist c d / (1 - (3 / 4 : ℝ)) = 3 * dist c d by ring] using h

/-- Select the inverse label of each actual forward orbit point. -/
def addressOf (c z : ℂ) (n : ℕ) : Bool :=
  Classical.choose (exists_inverseBranch c ((quadratic c)^[n] z))

theorem addressOf_spec (c z : ℂ) (n : ℕ) :
    inverseBranch c (addressOf c z n) ((quadratic c)^[n + 1] z) =
      (quadratic c)^[n] z := by
  simpa only [Function.iterate_succ_apply', addressOf] using
    Classical.choose_spec (exists_inverseBranch c ((quadratic c)^[n] z))

/-- The constructed coding exhausts the literal bounded-orbit set. -/
theorem addressPoint_addressOf {c z : ℂ} (hc : c ∈ parameterPatch)
    (hz : z ∈ filledJulia c) : addressPoint c (addressOf c z) = z := by
  let x : ℕ → inverseDomain := fun n =>
    ⟨(quadratic c)^[n] z, filledJulia_subset_inverseDomain hc (iterate_mem_filledJulia hz n)⟩
  have h := (branchSystem c hc).orbit_eq_of_coherent (addressOf c z) x
    (fun n => Subtype.ext (addressOf_spec c z n)) 0
  exact (addressPoint_eq hc _).trans (congrArg Subtype.val h)

theorem range_addressPoint {c : ℂ} (hc : c ∈ parameterPatch) :
    Set.range (addressPoint c) = filledJulia c := by
  exact Set.Subset.antisymm
    (Set.range_subset_iff.mpr (addressPoint_mem_filledJulia hc))
    (fun z hz => ⟨addressOf c z, addressPoint_addressOf hc hz⟩)

/-- Disjoint upper/lower branch images make the complete binary coding injective. -/
theorem addressPoint_injective {c : ℂ} (hc : c ∈ parameterPatch) :
    Function.Injective (addressPoint c) := by
  intro ω ν h
  have horbit (n : ℕ) : ((branchSystem c hc).orbit ω n : ℂ) =
      ((branchSystem c hc).orbit ν n : ℂ) :=
    (iterate_addressPoint hc ω n).symm.trans
      ((congrArg ((quadratic c)^[n]) h).trans (iterate_addressPoint hc ν n))
  funext n
  exact inverseBranch_label_eq hc hc
    ((branchSystem c hc).orbit ω (n + 1)).property
    ((branchSystem c hc).orbit ν (n + 1)).property
    ((congrArg Subtype.val ((branchSystem c hc).orbit_coherent ω n)).trans
      ((horbit n).trans (congrArg Subtype.val
        ((branchSystem c hc).orbit_coherent ν n)).symm))

theorem addressOf_addressPoint {c : ℂ} (hc : c ∈ parameterPatch) (ω : ℕ → Bool) :
    addressOf c (addressPoint c ω) = ω := by
  exact addressPoint_injective hc
    (addressPoint_addressOf hc (addressPoint_mem_filledJulia hc ω))

theorem addressOf_quadratic {c z : ℂ} (hc : c ∈ parameterPatch)
    (hz : z ∈ filledJulia c) :
    addressOf c (quadratic c z) = fun n => addressOf c z (n + 1) := by
  apply addressPoint_injective hc
  rw [addressPoint_addressOf hc ((quadratic_mem_filledJulia_iff c z).mpr hz),
    ← addressPoint_shift hc, addressPoint_addressOf hc hz]

end
end FractalSync.JuliaCantorCoding
