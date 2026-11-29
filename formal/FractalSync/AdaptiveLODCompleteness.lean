import FractalSync.RecursiveLODCertificates
import Mathlib.Algebra.BigOperators.Group.List.Basic

/-!
# Sufficient budgets for certified adaptive refinement

Issue #283. The bounded scheduler already preserves semantic coverage when it
runs out of resources. Here an integer work potential proves that sufficient
resources actually produce an accepted frontier. The potential is attached to
the required refinement, not to the full implicit recursive world.
-/

namespace FractalSync.RecursiveLOD

variable {Node Point : Type}

/-- Remaining inspection work represented by a pending list. -/
def work (weight : Node → ℕ) (nodes : List Node) : ℕ :=
  (nodes.map weight).sum

theorem length_le_work (weight : Node → ℕ) (hpos : ∀ node, 1 ≤ weight node)
    (nodes : List Node) : nodes.length ≤ work weight nodes := by
  simpa only [List.length_map, work] using
    List.length_le_sum_of_one_le (nodes.map weight)
      (by simpa only [List.forall_mem_map] using fun node (_ : node ∈ nodes) => hpos node)

/-- If every unresolved node has positive weight and an unsuccessful acceptance
test decreases total weight by at least one when expanded, this much fuel and
capacity suffice. The result derives acceptance rather than assuming it. -/
theorem schedule_complete_of_work
    (children : Node → List Node) (good : Node → Bool) (weight : Node → ℕ)
    (hpos : ∀ node, 1 ≤ weight node)
    (hdecrease : ∀ node, good node = false → work weight (children node) + 1 ≤ weight node)
    (capacity fuel : ℕ) (pending emitted : List Node)
    (hfuel : work weight pending ≤ fuel)
    (hcapacity : work weight pending + emitted.length ≤ capacity)
    (hemit : emitted.all good = true) :
    (schedule children good capacity fuel pending emitted).frontier.all good = true := by
  induction fuel generalizing pending emitted
  case succ n ih =>
    cases pending
    case cons node pending =>
      simp only [schedule]
      split
      case isFalse hbad =>
        have hd := hdecrease node (by simpa using hbad)
        have hallow : (children node).length + pending.length + emitted.length ≤ capacity := by
          have bounds := And.intro (length_le_work weight hpos (children node)) (length_le_work weight hpos pending)
          simp only [work, List.map_cons, List.sum_cons] at *
          omega
        rw [if_pos hallow]
        refine ih (children node ++ pending) emitted ?_ ?_ hemit
        all_goals simp only [work, List.map_append, List.sum_append, List.map_cons, List.sum_cons] at *
        all_goals omega
      case isTrue hgood =>
        have hp := hpos node
        refine ih pending (node :: emitted) ?_ ?_ ?_
        all_goals simp only [work, List.map_cons, List.sum_cons, List.length_cons,
          List.all_cons, hgood, hemit, Bool.and_self] at *
        all_goals omega
    case nil => exact hemit
  case zero =>
    have hpending : pending = [] := List.eq_nil_of_length_eq_zero
      (Nat.eq_zero_of_le_zero ((length_le_work weight hpos pending).trans hfuel))
    simpa only [hpending, schedule, List.append_nil] using hemit

/-- An end-to-end error certificate: local geometry matches and sufficient
integer work budgets imply the whole scheduled approximation meets tolerance.
There is no assumed acceptance check on the resulting frontier. -/
theorem schedule_hausdorff_of_work [MetricSpace Point]
    (children : Node → List Node) (good : Node → Bool) (weight : Node → ℕ)
    (hpos : ∀ node, 1 ≤ weight node)
    (hdecrease : ∀ node, good node = false → work weight (children node) + 1 ≤ weight node)
    (capacity fuel : ℕ) (pending emitted : List Node)
    (hfuel : work weight pending ≤ fuel)
    (hcapacity : work weight pending + emitted.length ≤ capacity)
    (hemit : emitted.all good = true)
    (region rendered : Node → Set Point) (error : ℝ) (he : 0 ≤ error)
    (hchildren : ∀ node x,
      Covers (fun node x => x ∈ region node) (children node) x ↔ x ∈ region node)
    (hgood : ∀ node, good node = true →
      (∀ x ∈ region node, ∃ y ∈ rendered node, dist x y ≤ error) ∧
      (∀ y ∈ rendered node, ∃ x ∈ region node, dist y x ≤ error)) :
    Metric.hausdorffDist (coveredSet region (emitted ++ pending))
      (coveredSet rendered (schedule children good capacity fuel pending emitted).frontier) ≤ error := by
  exact schedule_hausdorff_error children good capacity fuel pending emitted region rendered
    error he hchildren hgood
    (schedule_complete_of_work children good weight hpos hdecrease capacity fuel pending
      emitted hfuel hcapacity hemit)

end FractalSync.RecursiveLOD
