import FractalSync.RecursiveContraction
import Mathlib.Data.Set.Card

/-!
# Finite branching and the cost of full-depth materialization

Issue #283. Finite depth gives a finite set only when the alphabet is finite.
The bound counts distinct represented points; different recursive addresses may
coincide, so equality with `b^n` is not asserted for arbitrary generators.
-/

namespace FractalSync.RecursiveArchitecture

variable {E I : Type*}

/-- The infinite-address prefix is exactly the finite recursive word used by
the hereditary-clearance proofs. No renderer-specific representation is added. -/
theorem addressPrefix_eq_foldr (T : I → E → E) (n : ℕ) (a : ℕ → I) (seed : E) :
    addressPrefix T n a seed =
      (List.ofFn (fun k : Fin n => a k)).foldr (fun i x => T i x) seed := by
  induction n generalizing a
  case succ n ih =>
    simp only [addressPrefix, List.ofFn_succ, List.foldr_cons, Fin.val_zero, Fin.val_succ, ih]
  case zero => rfl

/-- All finite words, before identifying addresses that produce the same point. -/
def finiteWordGeometry (T : I → E → E) (seed : E) (n : ℕ) : Set E :=
  Set.range (fun word : Fin n → I => (List.ofFn word).foldr (fun i x => T i x) seed)

theorem recursiveApproximation_subset_finiteWords (T : I → E → E) (seed : E) (n : ℕ) :
    recursiveApproximation T seed n ⊆ finiteWordGeometry T seed n := by
  rintro x ⟨a, rfl⟩
  exact ⟨fun k => a k, (addressPrefix_eq_foldr T n a seed).symm⟩

/-- Full-depth materialization has at most `b^n` distinct points. Coincident
addresses can make the inequality strict; the bound does not certify cost. -/
theorem recursiveApproximation_card_le [Fintype I] (T : I → E → E) (seed : E) (n : ℕ) :
    (recursiveApproximation T seed n).ncard ≤ Fintype.card I ^ n := by
  apply (Set.ncard_le_ncard (recursiveApproximation_subset_finiteWords T seed n)
    (Set.finite_range _)).trans
  have h := Set.ncard_image_le (s := (Set.univ : Set (Fin n → I)))
    (f := fun word : Fin n → I => (List.ofFn word).foldr (fun i x => T i x) seed)
  simpa [finiteWordGeometry, Nat.card_eq_fintype_card] using h

/-- Finite branching is the explicit premise that makes finite-depth geometry
a finite set. Contraction and completeness are not needed for this fact. -/
theorem recursiveApproximation_finite [Finite I] (T : I → E → E) (seed : E) (n : ℕ) :
    (recursiveApproximation T seed n).Finite := by
  exact (Set.finite_range (fun word : Fin n → I =>
    (List.ofFn word).foldr (fun i x => T i x) seed)).subset
    (recursiveApproximation_subset_finiteWords T seed n)

end FractalSync.RecursiveArchitecture
