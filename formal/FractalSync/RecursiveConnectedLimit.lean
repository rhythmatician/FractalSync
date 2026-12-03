import Mathlib.Topology.Separation.Regular

/-!
# Connected limits for nested compact recursive approximants

A standard compactness argument used in the prospective binary IFS topology
research. These are general topological facts, not claims of new mathematics.
-/

namespace FractalSync.RecursiveTopology

open Set

variable {X : Type*} [TopologicalSpace X] [T2Space X] [NormalSpace X]

/-- A decreasing sequence of compact preconnected sets has a preconnected
intersection. Empty intersections are permitted by `IsPreconnected`. -/
theorem isPreconnected_iInter_of_nested_compact (K : ℕ → Set X)
    (hcompact : ∀ n, IsCompact (K n)) (hnested : Antitone K)
    (hconnected : ∀ n, IsPreconnected (K n)) : IsPreconnected (⋂ n, K n) := by
  rw [isPreconnected_iff_subset_of_fully_disjoint_closed
    (isClosed_iInter (fun n => (hcompact n).isClosed))]
  intro a b ha hb hcover hab
  obtain ⟨u, v, hu, hv, hau, hbv, huv⟩ := normal_separation ha hb hab
  obtain ⟨n, hn⟩ := exists_subset_nhds_of_isCompact' hnested.directed_ge hcompact
    (fun n => (hcompact n).isClosed)
    (fun x hx => (hu.union hv).mem_nhds ((union_subset_union hau hbv) (hcover hx)))
  rcases (hconnected n).subset_or_subset hu hv huv hn with hnu | hnv
  · left
    intro x hx
    rcases hcover hx with hxa | hxb
    · exact hxa
    · exact False.elim (Set.disjoint_left.mp huv (hnu ((mem_iInter.mp hx) n)) (hbv hxb))
  · right
    intro x hx
    rcases hcover hx with hxa | hxb
    · exact False.elim (Set.disjoint_left.mp huv (hau hxa) (hnv ((mem_iInter.mp hx) n)))
    · exact hxb

/-- Nested compact connected approximants have a nonempty connected limit. -/
theorem isConnected_iInter_of_nested_compact (K : ℕ → Set X)
    (hcompact : ∀ n, IsCompact (K n)) (hnested : Antitone K)
    (hconnected : ∀ n, IsConnected (K n)) : IsConnected (⋂ n, K n) := by
  exact ⟨IsCompact.nonempty_iInter_of_sequence_nonempty_isCompact_isClosed K
      (fun n => hnested (Nat.le_succ n)) (fun n => (hconnected n).nonempty)
      (hcompact 0) (fun n => (hcompact n).isClosed),
    isPreconnected_iInter_of_nested_compact K hcompact hnested
      (fun n => (hconnected n).isPreconnected)⟩

end FractalSync.RecursiveTopology
