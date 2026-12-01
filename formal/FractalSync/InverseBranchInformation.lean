import FractalSync.InverseOrbitConditioning
import Mathlib.RingTheory.RootsOfUnity.Complex
import Mathlib.Data.Fintype.Pigeonhole
import Lean.Elab.Tactic.Omega

/-!
# Finite encoding cannot preserve every inverse branch

At `c = 0`, depth-`N` inverse chains rooted at `1` have `2^N` distinct
possible exact endpoints. Any encoding with fewer codes must identify two
of them. This is a cardinality obstruction, not a formalization of IEEE
rounding, and it does not assert ambiguity for exact complex endpoints.
The obstruction concerns recovery of every possible branch from the code
alone. It does not prohibit a prescribed branch word, extra stored metadata,
or causal initialization that intentionally chooses a restricted family.
-/

namespace FractalSync.InverseBranchInformation

open FractalSync.InverseOrbitConditioning

theorem forwardOrbit_zero (z : ℂ) (n : ℕ) :
    forwardOrbit 0 z n = z ^ (2 ^ n) := by
  induction n with
  | zero => simp [forwardOrbit]
  | succ n ih =>
    simp only [forwardOrbit, ih, add_zero, pow_succ, pow_mul]

noncomputable def rootChain (depth : ℕ) (z : ℂ) (j : ℕ) : ℂ :=
  forwardOrbit 0 z (depth - j)

theorem rootChain_isInverseChain (depth : ℕ) (z : ℂ) :
    IsInverseChain 0 (rootChain depth z) depth := by
  intro j hj
  have hindex : depth - j = depth - (j + 1) + 1 := by omega
  simp only [rootChain, hindex, forwardOrbit]

theorem rootChain_anchor (depth : ℕ) (z : rootsOfUnity (2 ^ depth) ℂ) :
    rootChain depth z.val.val 0 = 1 := by
  simpa only [rootChain, Nat.sub_zero, forwardOrbit_zero] using
    (mem_rootsOfUnity' (2 ^ depth) z.val).mp z.property

theorem rootChain_endpoint (depth : ℕ) (z : ℂ) :
    rootChain depth z depth = z := by
  simp [rootChain, forwardOrbit]

/-- Two distinct exact depth-`N` inverse chains receive the same finite code. -/
theorem finite_encoding_collision (depth : ℕ) {Code : Type*} [Fintype Code]
    (encode : ℂ → Code) (hcard : Fintype.card Code < 2 ^ depth) :
    ∃ a b : ℕ → ℂ,
      IsInverseChain 0 a depth ∧ IsInverseChain 0 b depth ∧
      a 0 = 1 ∧ b 0 = 1 ∧ a depth ≠ b depth ∧ encode (a depth) = encode (b depth) := by
  obtain ⟨x, y, hxy, hcode⟩ := Fintype.exists_ne_map_eq_of_card_lt
    (fun z : rootsOfUnity (2 ^ depth) ℂ => encode z.val.val)
    (show Fintype.card Code < Fintype.card (rootsOfUnity (2 ^ depth) ℂ) from
      (Complex.card_rootsOfUnity (2 ^ depth)).symm ▸ hcard)
  refine ⟨rootChain depth x.val.val, rootChain depth y.val.val,
    rootChain_isInverseChain depth _, rootChain_isInverseChain depth _,
    rootChain_anchor depth x, rootChain_anchor depth y, ?_, ?_⟩
  · simpa only [rootChain_endpoint] using (rootsOfUnity.coe_injective.ne hxy)
  · simpa only [rootChain_endpoint] using hcode

/-- No decoder from the finite code can recover every such chain prefix. -/
theorem no_exact_prefix_decoder (depth : ℕ) {Code : Type*} [Fintype Code]
    (encode : ℂ → Code) (decode : Code → ℕ → ℂ)
    (hcard : Fintype.card Code < 2 ^ depth) :
    ¬ (∀ a : ℕ → ℂ, IsInverseChain 0 a depth → a 0 = 1 →
      ∀ j ≤ depth, decode (encode (a depth)) j = a j) := by
  obtain ⟨a, b, ha, hb, ha0, hb0, hne, hcode⟩ :=
    finite_encoding_collision depth encode hcard
  intro hdecode
  exact hne ((hdecode a ha ha0 depth le_rfl).symm.trans
    ((congrArg (fun code => decode code depth) hcode).trans
      (hdecode b hb hb0 depth le_rfl)))

/-- Fewer than `depth` bits cannot distinguish every depth-`depth` endpoint. -/
theorem bit_encoding_collision (depth bits : ℕ) (hbits : bits < depth)
    (encode : ℂ → Fin (2 ^ bits)) :
    ∃ a b : ℕ → ℂ,
      IsInverseChain 0 a depth ∧ IsInverseChain 0 b depth ∧
      a 0 = 1 ∧ b 0 = 1 ∧ a depth ≠ b depth ∧ encode (a depth) = encode (b depth) := by
  apply finite_encoding_collision depth encode
  simpa using (Nat.pow_lt_pow_right (by decide : 1 < 2) hbits)

/-- A 128-bit code, the capacity of two 64-bit words, cannot identify every
depth-250 branch. No particular floating-point encoding is assumed. -/
theorem depth250_128bit_collision (encode : ℂ → Fin (2 ^ 128)) :
    ∃ a b : ℕ → ℂ,
      IsInverseChain 0 a 250 ∧ IsInverseChain 0 b 250 ∧
      a 0 = 1 ∧ b 0 = 1 ∧ a 250 ≠ b 250 ∧ encode (a 250) = encode (b 250) := by
  exact bit_encoding_collision 250 128 (by decide) encode

end FractalSync.InverseBranchInformation
