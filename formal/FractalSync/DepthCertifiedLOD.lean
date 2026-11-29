import FractalSync.AdaptiveLODCompleteness
import FractalSync.RecursiveContraction
import Mathlib.Algebra.Order.BigOperators.Group.List
import Mathlib.Analysis.SpecialFunctions.Log.Base

/-!
# Constructing refinement budgets from a certified geometric depth

A finite tolerance depth and a bounded branching factor supply the integer
potential used by `AdaptiveLODCompleteness`. The bound is deliberately a
worst-case full refinement tree; it makes no claim of optimal visible work.
-/

namespace FractalSync.RecursiveLOD

variable {Node : Type}

/-- Number of positions in the full branching-b tree through depth n. -/
def treeWork (branching : ℕ) : ℕ → ℕ
  | 0 => 1
  | n + 1 => 1 + branching * treeWork branching n

theorem one_le_treeWork (branching depth : ℕ) : 1 ≤ treeWork branching depth := by
  cases depth <;> simp [treeWork]

theorem work_le_length_mul (weight : Node → ℕ) (nodes : List Node) (bound : ℕ)
    (hbound : ∀ node ∈ nodes, weight node ≤ bound) :
    work weight nodes ≤ nodes.length * bound := by
  simpa only [work, List.length_map, nsmul_eq_mul] using
    List.sum_le_card_nsmul (nodes.map weight) bound
      (by simpa only [List.forall_mem_map] using hbound)

/-- Acceptance by a finite depth makes full-tree work a valid decreasing
potential. Child depths and branch counts are properties of the actual hierarchy. -/
theorem depth_weight_decreases (children : Node → List Node) (good : Node → Bool)
    (depth : Node → ℕ) (cutoff branching : ℕ)
    (hchildren : ∀ node child, child ∈ children node → depth child = depth node + 1)
    (hbranch : ∀ node, (children node).length ≤ branching)
    (hcutoff : ∀ node, cutoff ≤ depth node → good node = true)
    (node : Node) (hbad : good node = false) :
    work (fun x => treeWork branching (cutoff - depth x)) (children node) + 1 ≤
      treeWork branching (cutoff - depth node) := by
  have hlt : depth node < cutoff := Nat.lt_of_not_ge
    (fun h => Bool.noConfusion ((hcutoff node h).symm.trans hbad))
  cases hdiff : cutoff - depth node
  case succ k =>
    have hchild : ∀ child ∈ children node, cutoff - depth child = k := by
      intro child hc
      rw [hchildren node child hc]
      omega
    have hw := work_le_length_mul (fun x => treeWork branching (cutoff - depth x))
      (children node) (treeWork branching k)
      (fun child hc => le_of_eq (congrArg (treeWork branching) (hchild child hc)))
    simpa only [treeWork, Nat.add_comm] using Nat.add_le_add_right
      (hw.trans (Nat.mul_le_mul_right (treeWork branching k) (hbranch node))) 1
  case zero => omega

/-- A depth certificate now gives sufficient scheduler resources without any
abstract user-supplied work potential. The scheduler may accept much earlier. -/
theorem schedule_complete_of_depth (children : Node → List Node) (good : Node → Bool)
    (depth : Node → ℕ) (cutoff branching capacity fuel : ℕ) (root : Node)
    (hchildren : ∀ node child, child ∈ children node → depth child = depth node + 1)
    (hbranch : ∀ node, (children node).length ≤ branching)
    (hcutoff : ∀ node, cutoff ≤ depth node → good node = true)
    (hfuel : treeWork branching (cutoff - depth root) ≤ fuel)
    (hcapacity : treeWork branching (cutoff - depth root) ≤ capacity) :
    (schedule children good capacity fuel [root] []).frontier.all good = true := by
  exact schedule_complete_of_work children good
    (fun x => treeWork branching (cutoff - depth x))
    (fun x => one_le_treeWork branching (cutoff - depth x))
    (depth_weight_decreases children good depth cutoff branching hchildren hbranch hcutoff)
    capacity fuel [root] [] (by simpa [work] using hfuel)
    (by simpa [work] using hcapacity) rfl

/-- A concrete sufficient depth for a positive geometric error envelope. -/
noncomputable def geometricDepth (constant ratio tolerance : ℝ) : ℕ :=
  Nat.ceil (Real.logb ratio (tolerance / constant))

/-- Every level at or beyond the computed logarithmic cutoff meets the scalar
geometric envelope. Both the ratio and the tolerance/constant are positive. -/
theorem geometricDepth_error (constant ratio tolerance : ℝ)
    (hC : 0 < constant) (hr0 : 0 < ratio) (hr1 : ratio < 1)
    (he : 0 < tolerance) (n : ℕ) (hn : geometricDepth constant ratio tolerance ≤ n) :
    constant * ratio ^ n ≤ tolerance := by
  have hlog : Real.logb ratio (tolerance / constant) ≤ (n : ℝ) :=
    (Nat.le_ceil _).trans (Nat.cast_le.mpr hn)
  have hpow := (Real.logb_le_iff_le_rpow_of_base_lt_one hr0 hr1 (div_pos he hC)).mp hlog
  simpa only [Real.rpow_natCast, mul_comm] using (le_div_iff₀ hC).mp hpow

/-- The computed cutoff is the least natural depth meeting this scalar
envelope; it is zero when the root already meets tolerance. -/
theorem geometricDepth_le_iff (constant ratio tolerance : ℝ)
    (hC : 0 < constant) (hr0 : 0 < ratio) (hr1 : ratio < 1)
    (he : 0 < tolerance) (n : ℕ) :
    geometricDepth constant ratio tolerance ≤ n ↔ constant * ratio ^ n ≤ tolerance := by
  rw [geometricDepth, Nat.ceil_le,
    Real.logb_le_iff_le_rpow_of_base_lt_one hr0 hr1 (div_pos he hC)]
  simp only [Real.rpow_natCast, le_div_iff₀ hC, mul_comm]

/-- The geometric envelope and actual hierarchy determine a sufficient
resource budget for every emitted node to pass its error predicate. -/
theorem schedule_complete_of_geometric_error
    (children : Node → List Node) (good : Node → Bool) (depth : Node → ℕ)
    (error : Node → ℝ) (constant ratio tolerance : ℝ)
    (hC : 0 < constant) (hr0 : 0 < ratio) (hr1 : ratio < 1) (he : 0 < tolerance)
    (branching capacity fuel : ℕ) (root : Node)
    (hchildren : ∀ node child, child ∈ children node → depth child = depth node + 1)
    (hbranch : ∀ node, (children node).length ≤ branching)
    (herror : ∀ node, error node ≤ constant * ratio ^ depth node)
    (haccept : ∀ node, error node ≤ tolerance → good node = true)
    (hfuel : treeWork branching (geometricDepth constant ratio tolerance - depth root) ≤ fuel)
    (hcapacity : treeWork branching (geometricDepth constant ratio tolerance - depth root) ≤ capacity) :
    (schedule children good capacity fuel [root] []).frontier.all good = true := by
  exact schedule_complete_of_depth children good depth
    (geometricDepth constant ratio tolerance) branching capacity fuel root hchildren hbranch
    (fun node hn => haccept node ((herror node).trans
      (geometricDepth_error constant ratio tolerance hC hr0 hr1 he (depth node) hn)))
    hfuel hcapacity

/-- For branching at least two, the full traversal budget is less than twice
the number of leaves at the cutoff depth. -/
theorem treeWork_le_twice_power (branching depth : ℕ) (hb : 2 ≤ branching) :
    treeWork branching depth + 1 ≤ 2 * branching ^ depth := by
  induction depth
  case succ n ih =>
    have h := Nat.mul_le_mul_left branching ih
    simp only [treeWork, pow_succ, Nat.mul_add, Nat.mul_one,
      Nat.mul_assoc, Nat.mul_comm] at h ⊢
    omega
  case zero => simp [treeWork]

end FractalSync.RecursiveLOD
