import FractalSync.RecursiveLODCertificates

/-!
# Traversal counts controlled by the returned frontier

For expansions with at least two children, a bounded scheduler can inspect at
most twice the final frontier size minus its root count. This counts callback
invocations and generated references, not GPU time or the cost of list operations.
Unary chains are treated separately because they invalidate this bound.
-/

namespace FractalSync.RecursiveLOD

variable {Node : Type}

/-- Nonunary expansions are charged to newly created frontier positions.
Nodes retained by budget exhaustion need not have passed the error predicate. -/
theorem schedule_count_relations (children : Node → List Node) (good : Node → Bool)
    (capacity fuel : ℕ) (pending emitted : List Node)
    (hbranch : ∀ node, good node = false → 2 ≤ (children node).length) :
    let r := schedule children good capacity fuel pending emitted
    r.examined + emitted.length ≤ r.expanded + r.frontier.length ∧
      2 * r.expanded ≤ r.generated := by
  induction fuel generalizing pending emitted
  case succ n ih =>
    cases pending
    case cons node pending =>
      simp only [schedule]
      split
      case isFalse hbad =>
        split
        case isTrue =>
          have h := And.intro (ih (children node ++ pending) emitted)
            (hbranch node (by simpa using hbad))
          dsimp only at h ⊢
          omega
        case isFalse =>
          simpa only [List.length_cons, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
            using ih pending (node :: emitted)
      case isTrue =>
        simpa only [List.length_cons, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
          using ih pending (node :: emitted)
    case nil => simp [schedule]
  case zero => simp [schedule]

/-- Inspection and child-reference counts depend on the returned frontier,
not the depth or total size of the implicit world, provided every actual split
has at least two children. This does not assert that all returned nodes meet
the approximation tolerance. -/
theorem schedule_output_counts (children : Node → List Node) (good : Node → Bool)
    (capacity fuel : ℕ) (roots : List Node)
    (hbranch : ∀ node, good node = false → 2 ≤ (children node).length) :
    let r := schedule children good capacity fuel roots []
    r.examined + roots.length ≤ 2 * r.frontier.length ∧
      r.expanded + roots.length ≤ r.frontier.length ∧
      r.generated + 2 * roots.length ≤ 2 * r.frontier.length := by
  have h := And.intro (schedule_accounting children good capacity fuel roots [])
    (schedule_count_relations children good capacity fuel roots [] hbranch)
  dsimp only [List.length_nil] at h ⊢
  omega

/-- With valid per-operation costs, the abstract charged cost is linear in
the returned frontier. Real list traversal, shader work and overdraw must be
included in those costs or bounded separately. -/
theorem operationCost_output_bound (children : Node → List Node) (good : Node → Bool)
    (capacity fuel inspectCost childCost outputCost : ℕ) (roots : List Node)
    (hbranch : ∀ node, good node = false → 2 ≤ (children node).length) :
    let r := schedule children good capacity fuel roots []
    operationCost inspectCost childCost outputCost r ≤
      (2 * inspectCost + 2 * childCost + outputCost) * r.frontier.length := by
  have h := schedule_output_counts children good capacity fuel roots hbranch
  have bound := Nat.add_le_add
    (Nat.add_le_add
      (Nat.mul_le_mul_left inspectCost ((Nat.le_add_right _ _).trans h.1))
      (Nat.mul_le_mul_left childCost ((Nat.le_add_right _ _).trans h.2.2)))
    (Nat.le_refl (outputCost * (schedule children good capacity fuel roots []).frontier.length))
  simpa only [operationCost, Nat.add_mul, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm]
    using bound

/-- A one-child chain retains one output node while spending arbitrary fuel.
Contraction alone does not exclude this traversal pattern. -/
theorem unary_chain_report (start fuel : ℕ) :
    schedule (fun n : ℕ => [n + 1]) (fun _ => false) 1 fuel [start] [] =
      ⟨[start + fuel], fuel, fuel, fuel⟩ := by
  induction fuel generalizing start
  case succ n ih => simp [schedule, ih, Nat.add_comm, Nat.add_left_comm]
  case zero => rfl

/-- No universal traversal bound can depend only on output cardinality when
arbitrary unary chains are permitted: that cardinality stays exactly one. -/
theorem unary_work_exceeds (bound : ℕ) :
    ∃ fuel, (schedule (fun n : ℕ => [n + 1]) (fun _ => false) 1 fuel [0] []).frontier.length = 1 ∧
      bound < (schedule (fun n : ℕ => [n + 1]) (fun _ => false) 1 fuel [0] []).examined := by
  exact ⟨bound + 1, by simp [unary_chain_report]⟩

end FractalSync.RecursiveLOD
