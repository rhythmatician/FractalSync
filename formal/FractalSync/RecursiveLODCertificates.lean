import FractalSync.RecursiveLOD
import Mathlib.Topology.MetricSpace.HausdorffDistance

/-!
# Error acceptance and explicit operation costs for bounded recursive LOD

Issue #283. Capacity and coverage alone do not imply a requested visual error.
This module connects the actual output frontier to checked per-node geometry
approximations and an explicit abstract operation-cost model.
-/

namespace FractalSync.RecursiveLOD

variable {Node Point : Type}

/-- Semantic or rendered geometry represented by a finite node list. -/
def coveredSet (region : Node → Set Point) (nodes : List Node) : Set Point :=
  {x | Covers (fun node x => x ∈ region node) nodes x}

/-- Costs in abstract units. `inspectCost` must include the actual predicate,
child lookup, capacity check and other inspection work, even on rejected splits.
It may depend on capacity/branching. This is not a GPU time estimator. -/
def operationCost (inspectCost childCost outputCost : ℕ) (r : Report Node) : ℕ :=
  inspectCost * r.examined + childCost * r.generated + outputCost * r.frontier.length

/-- A tolerance certificate for every final node gives a real Hausdorff bound
for the complete represented geometry. Budget-stop nodes must pass this same
test; no implicit claim that stopping meets the requested tolerance is made. -/
theorem schedule_hausdorff_error [MetricSpace Point]
    (children : Node → List Node) (good : Node → Bool)
    (capacity fuel : ℕ) (pending emitted : List Node)
    (region rendered : Node → Set Point) (error : ℝ) (he : 0 ≤ error)
    (hchildren : ∀ node x,
      Covers (fun node x => x ∈ region node) (children node) x ↔ x ∈ region node)
    (hgood : ∀ node, good node = true →
      (∀ x ∈ region node, ∃ y ∈ rendered node, dist x y ≤ error) ∧
      (∀ y ∈ rendered node, ∃ x ∈ region node, dist y x ≤ error))
    (haccepted : (schedule children good capacity fuel pending emitted).frontier.all good = true) :
    Metric.hausdorffDist (coveredSet region (emitted ++ pending))
      (coveredSet rendered (schedule children good capacity fuel pending emitted).frontier) ≤ error := by
  apply Metric.hausdorffDist_le_of_mem_dist he
  case H1 =>
    intro x hx
    obtain ⟨node, hn, hxnode⟩ := (schedule_covers children good capacity fuel pending emitted
      (fun node x => x ∈ region node) hchildren x).mpr hx
    obtain ⟨y, hy, hd⟩ := (hgood node ((List.all_eq_true.mp haccepted) node hn)).1 x hxnode
    exact ⟨y, ⟨node, hn, hy⟩, hd⟩
  case H2 =>
    rintro y ⟨node, hn, hy⟩
    obtain ⟨x, hx, hd⟩ := (hgood node ((List.all_eq_true.mp haccepted) node hn)).2 y hy
    exact ⟨x, (schedule_covers children good capacity fuel pending emitted
      (fun node x => x ∈ region node) hchildren x).mp ⟨node, hn, hx⟩, hd⟩

/-- An explicit operation budget, conditional on the chosen unit costs covering
all work attributed to an inspection, produced child and final output node. -/
theorem operationCost_schedule_bound (children : Node → List Node) (good : Node → Bool)
    (capacity fuel branching inspectCost childCost outputCost : ℕ)
    (pending emitted : List Node)
    (hbranch : ∀ node, (children node).length ≤ branching)
    (hcapacity : pending.length + emitted.length ≤ capacity) :
    operationCost inspectCost childCost outputCost
      (schedule children good capacity fuel pending emitted) ≤
      (inspectCost + childCost * branching) * fuel + outputCost * capacity := by
  have h := schedule_budget children good capacity fuel branching pending emitted hbranch hcapacity
  have hc := Nat.add_le_add
    (Nat.add_le_add (Nat.mul_le_mul_left inspectCost h.1)
      (Nat.mul_le_mul_left childCost h.2.2.1))
    (Nat.mul_le_mul_left outputCost h.2.2.2)
  simpa only [operationCost, Nat.add_mul, Nat.mul_assoc] using hc

/-- More traversal fuel cannot overcome an insufficient frontier capacity.
The rejected root remains present and the output correctly fails acceptance. -/
theorem unaffordable_root_retained (children : Node → List Node) (good : Node → Bool)
    (capacity fuel : ℕ) (node : Node) (hbad : good node = false)
    (hlarge : capacity < (children node).length) :
    (schedule children good capacity fuel [node] []).frontier = [node] ∧
      (schedule children good capacity fuel [node] []).frontier.all good = false := by
  cases fuel
  case succ n =>
    cases n
    all_goals simp [schedule, hbad, Nat.not_le.mpr hlarge]
  case zero => simp [schedule, hbad]

end FractalSync.RecursiveLOD
