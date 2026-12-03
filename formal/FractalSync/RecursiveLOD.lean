import Std

/-!
# Bounded-work refinement of a recursive architecture

Research for issue #283. The scheduler has separate inspection and live-frontier
budgets. A failed refinement keeps the parent, so stopping cannot create a hole
in the semantic geometry. `children` and `good` are mathematical inputs: the
counts below do not bound the implementation cost of either callback or GPU
time. Geometry represented by a node is distinct from its rendered mesh.
-/

namespace FractalSync.RecursiveLOD

variable {Node Point : Type}

/-- The actual output frontier and the operations charged by the scheduler. -/
structure Report (Node : Type) where
  frontier : List Node
  examined : Nat
  expanded : Nat
  generated : Nat

/-- Fuel bounds node inspections. Capacity bounds pending plus emitted nodes.
The parent is retained whenever its expansion would exceed capacity. -/
def schedule (children : Node → List Node) (good : Node → Bool) (capacity : Nat) :
    Nat → List Node → List Node → Report Node
  | 0, pending, emitted => ⟨emitted ++ pending, 0, 0, 0⟩
  | _ + 1, [], emitted => ⟨emitted, 0, 0, 0⟩
  | fuel + 1, node :: pending, emitted =>
    if good node then
      let result := schedule children good capacity fuel pending (node :: emitted)
      { result with examined := result.examined + 1 }
    else if (children node).length + pending.length + emitted.length ≤ capacity then
      let result := schedule children good capacity fuel (children node ++ pending) emitted
      { result with
        examined := result.examined + 1
        expanded := result.expanded + 1
        generated := result.generated + (children node).length }
    else
      let result := schedule children good capacity fuel pending (node :: emitted)
      { result with examined := result.examined + 1 }

/-- A point is covered when one frontier node represents it. -/
def Covers (region : Node → Point → Prop) (nodes : List Node) (x : Point) : Prop :=
  ∃ node ∈ nodes, region node x

@[simp] theorem covers_append (region : Node → Point → Prop) (left right : List Node)
    (x : Point) : Covers region (left ++ right) x ↔
      Covers region left x ∨ Covers region right x := by
  simp only [Covers, List.mem_append, or_and_right, exists_or]

@[simp] theorem covers_cons (region : Node → Point → Prop) (node : Node) (nodes : List Node)
    (x : Point) : Covers region (node :: nodes) x ↔
      region node x ∨ Covers region nodes x := by
  simp only [Covers, List.mem_cons, or_and_right, exists_or, exists_eq_left]

/-- Every early-stop and capacity-stop branch preserves the represented world.
Exact coverage requires each child family to cover its parent's semantic region. -/
theorem schedule_covers (children : Node → List Node) (good : Node → Bool)
    (capacity fuel : Nat) (pending emitted : List Node) (region : Node → Point → Prop)
    (hchildren : ∀ node x, Covers region (children node) x ↔ region node x) (x : Point) :
    Covers region (schedule children good capacity fuel pending emitted).frontier x ↔
      Covers region (emitted ++ pending) x := by
  induction fuel generalizing pending emitted
  case succ n ih =>
    cases pending
    case cons node pending =>
      simp only [schedule]
      split
      case isFalse =>
        split
        case isTrue =>
          simp only [ih, covers_append, covers_cons, hchildren]
        case isFalse =>
          simp only [ih, covers_append, covers_cons, or_assoc, or_left_comm]
      case isTrue =>
        simp only [ih, covers_append, covers_cons, or_assoc, or_left_comm]
    case nil => simp only [schedule, List.append_nil]
  case zero => rfl

/-- Counts are derived from the actual recursive program. Each expansion removes
one parent and introduces exactly the charged number of children. -/
theorem schedule_accounting (children : Node → List Node) (good : Node → Bool)
    (capacity fuel : Nat) (pending emitted : List Node) :
    let r := schedule children good capacity fuel pending emitted
    r.examined ≤ fuel ∧ r.expanded ≤ r.examined ∧
      r.frontier.length + r.expanded = emitted.length + pending.length + r.generated := by
  induction fuel generalizing pending emitted
  case succ n ih =>
    cases pending
    case cons node pending =>
      simp only [schedule]
      split
      case isFalse =>
        split
        case isTrue =>
          have h := ih (children node ++ pending) emitted
          simp only [List.length_append, List.length_cons] at h ⊢
          omega
        case isFalse =>
          have h := ih pending (node :: emitted)
          simp only [List.length_cons] at h ⊢
          omega
      case isTrue =>
        have h := ih pending (node :: emitted)
        simp only [List.length_cons] at h ⊢
        omega
    case nil => simp [schedule]
  case zero => simp [schedule]

/-- The live frontier never exceeds capacity, and child production is charged
to actual expansions rather than to the potentially exponential full tree. -/
theorem schedule_resources (children : Node → List Node) (good : Node → Bool)
    (capacity fuel branching : Nat) (pending emitted : List Node)
    (hbranch : ∀ node, (children node).length ≤ branching)
    (hcapacity : pending.length + emitted.length ≤ capacity) :
    let r := schedule children good capacity fuel pending emitted
    r.frontier.length ≤ capacity ∧ r.generated ≤ branching * r.expanded := by
  induction fuel generalizing pending emitted
  case succ n ih =>
    cases pending
    case cons node pending =>
      simp only [schedule]
      split
      case isFalse =>
        split
        case isTrue hallow =>
          have h := ih (children node ++ pending) emitted
            (by simpa only [List.length_append] using hallow)
          have hb := hbranch node
          simp only [Nat.mul_add, Nat.mul_one] at h ⊢
          omega
        case isFalse =>
          exact ih pending (node :: emitted)
            (by simpa only [List.length_cons, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hcapacity)
      case isTrue =>
        exact ih pending (node :: emitted)
          (by simpa only [List.length_cons, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hcapacity)
    case nil => simpa [schedule] using hcapacity
  case zero => simpa [schedule, Nat.add_comm] using hcapacity

/-- Separate hard limits for inspections, expansions, produced child references,
and the final active frontier. No lower bound on branching is required. -/
theorem schedule_budget (children : Node → List Node) (good : Node → Bool)
    (capacity fuel branching : Nat) (pending emitted : List Node)
    (hbranch : ∀ node, (children node).length ≤ branching)
    (hcapacity : pending.length + emitted.length ≤ capacity) :
    let r := schedule children good capacity fuel pending emitted
    r.examined ≤ fuel ∧ r.expanded ≤ fuel ∧
      r.generated ≤ branching * fuel ∧ r.frontier.length ≤ capacity := by
  have ha := schedule_accounting children good capacity fuel pending emitted
  have hr := schedule_resources children good capacity fuel branching pending emitted hbranch hcapacity
  exact ⟨ha.1, Nat.le_trans ha.2.1 ha.1,
    Nat.le_trans hr.2 (Nat.mul_le_mul_left branching (Nat.le_trans ha.2.1 ha.1)), hr.1⟩

end FractalSync.RecursiveLOD
