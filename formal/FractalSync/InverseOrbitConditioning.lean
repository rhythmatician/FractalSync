import Mathlib.Analysis.Complex.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# Exact finite inverse-state recovery and its conditioning

For issue #322. Exact endpoints determine finite ancestors, but reconstructing
those ancestors applies expanding forward maps. These statements concern exact
complex arithmetic, not the accuracy of a binary64 implementation.
-/

namespace FractalSync.InverseOrbitConditioning

open scoped BigOperators

noncomputable def forwardOrbit (c z : ℂ) : ℕ → ℂ
  | 0 => z
  | n + 1 => forwardOrbit c z n ^ 2 + c

/-- The full difference amplification is an exact product along both orbits. -/
theorem forwardOrbit_sub (c x y : ℂ) (n : ℕ) :
    forwardOrbit c x n - forwardOrbit c y n =
      (x - y) * ∏ k ∈ Finset.range n, (forwardOrbit c x k + forwardOrbit c y k) := by
  induction n with
  | zero => simp [forwardOrbit]
  | succ n ih =>
    rw [forwardOrbit, forwardOrbit, Finset.prod_range_succ, ← mul_assoc, ← ih]
    ring

/-- Conditioning depends on the complete forward orbit, not just its endpoint. -/
theorem norm_forwardOrbit_sub (c x y : ℂ) (n : ℕ) :
    ‖forwardOrbit c x n - forwardOrbit c y n‖ =
      ‖x - y‖ * ∏ k ∈ Finset.range n, ‖forwardOrbit c x k + forwardOrbit c y k‖ := by
  rw [forwardOrbit_sub, norm_mul, norm_prod]

theorem forwardOrbit_succ_input (c z : ℂ) (n : ℕ) :
    forwardOrbit c (z ^ 2 + c) n = forwardOrbit c z (n + 1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simpa only [forwardOrbit] using congrArg (fun w : ℂ => w ^ 2 + c) ih

/-- A finite stored state includes the anchor at index zero. -/
def IsInverseChain (c : ℂ) (a : ℕ → ℂ) (depth : ℕ) : Prop :=
  ∀ j < depth, a (j + 1) ^ 2 + c = a j

/-- With exact arithmetic, the endpoint really does determine every ancestor. -/
theorem recover_ancestor (c : ℂ) (a : ℕ → ℂ) (j k : ℕ)
    (hchain : IsInverseChain c a (j + k)) :
    forwardOrbit c (a (j + k)) k = a j := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [← forwardOrbit_succ_input, ← Nat.add_assoc, hchain (j + k) (Nat.lt_succ_self _)]
    exact ih (fun i hi => hchain i (hi.trans (Nat.lt_succ_self _)))

/-- There is no ambiguity in exact finite-state reconstruction at fixed `c`. -/
theorem endpoint_determines_ancestor (c : ℂ) (a b : ℕ → ℂ) (j k : ℕ)
    (ha : IsInverseChain c a (j + k)) (hb : IsInverseChain c b (j + k))
    (hend : a (j + k) = b (j + k)) : a j = b j := by
  rw [← recover_ancestor c a j k ha, hend, recover_ancestor c b j k hb]

/-- Expanding forward factors amplify endpoint error at least geometrically. -/
theorem forward_error_lower (c x y : ℂ) (n : ℕ) (L : ℝ) (hL : 0 ≤ L)
    (hfactor : ∀ k < n, L ≤ ‖forwardOrbit c x k + forwardOrbit c y k‖) :
    ‖x - y‖ * L ^ n ≤ ‖forwardOrbit c x n - forwardOrbit c y n‖ := by
  rw [norm_forwardOrbit_sub]
  apply mul_le_mul_of_nonneg_left _ (norm_nonneg (x - y))
  simpa using Finset.prod_le_prod (fun k (_ : k ∈ Finset.range n) => hL)
    (fun k hk => hfactor k (Finset.mem_range.mp hk))

/-- The error in recovered ancestors is the exact endpoint error times this product. -/
theorem ancestor_error_product (c : ℂ) (a b : ℕ → ℂ) (j k : ℕ)
    (ha : IsInverseChain c a (j + k)) (hb : IsInverseChain c b (j + k)) :
    ‖a j - b j‖ = ‖a (j + k) - b (j + k)‖ *
      ∏ i ∈ Finset.range k,
        ‖forwardOrbit c (a (j + k)) i + forwardOrbit c (b (j + k)) i‖ := by
  rw [← norm_forwardOrbit_sub, recover_ancestor c a j k ha, recover_ancestor c b j k hb]

end FractalSync.InverseOrbitConditioning
