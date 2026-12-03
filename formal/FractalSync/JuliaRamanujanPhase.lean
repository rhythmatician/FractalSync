import FractalSync.JuliaEffectRhythm
import FractalSync.RamanujanPhase

/-! # Primitive resonance catalogs in the marked effect chart

The finite catalog contains actual parameters, and its spectrum uses the
existing circle-valued `inverseTurn` observable. Primitive order greater than
one guarantees chart validity. Order one is the excluded cusp. Identification
of these resonances with primary satellite attachments remains the classical
satellite bifurcation theorem, not a new theorem proved in this module.
-/

namespace FractalSync.JuliaRamanujanPhase

open FractalSync.JuliaEffectSpectrum
open FractalSync.JuliaMarkedBranch
open FractalSync.JuliaEffectRhythm
open scoped BigOperators ComplexConjugate Classical

noncomputable section

/-- Distinct parameter values belonging to primitive order-`q` resonances. -/
def resonanceCatalog (q : ℕ) : Finset ℂ :=
  (primitiveRoots q ℂ).image parameterFromMultiplier

theorem primitive_re_lt_one {q : ℕ} (hq : 1 < q) {m : ℂ}
    (hm : m ∈ primitiveRoots q ℂ) : m.re < 1 := by
  have hroot := isPrimitiveRoot_of_mem_primitiveRoots hm
  have hn : ‖m‖ = 1 := hroot.norm'_eq_one (Nat.ne_zero_of_lt hq)
  apply lt_of_le_of_ne ((Complex.re_le_norm m).trans_eq hn)
  intro he
  have hi : m.im = 0 := Complex.abs_re_eq_norm.mp (by simp only [he, hn, abs_one])
  exact hroot.ne_one hq (Complex.ext he hi)

theorem parameter_injOn_primitiveRoots {q : ℕ} (hq : 1 < q) :
    Set.InjOn parameterFromMultiplier (primitiveRoots q ℂ) := by
  exact fun m hm n hn h => parameter_injective_halfPlane
    (primitive_re_lt_one hq hm) (primitive_re_lt_one hq hn).le h

theorem primitive_inverseTurn {q : ℕ} (hq : 1 < q) {m : ℂ}
    (hm : m ∈ primitiveRoots q ℂ) :
    inverseTurn (parameterFromMultiplier m) = conj m := by
  simp only [inverseTurn, markedMultiplier_parameter (primitive_re_lt_one hq hm),
    (isPrimitiveRoot_of_mem_primitiveRoots hm).norm'_eq_one (Nat.ne_zero_of_lt hq),
    Complex.ofReal_one, div_one]

/-- Distinct primitive multipliers give exactly `φ(q)` distinct parameters. -/
theorem catalog_card {q : ℕ} (hq : 1 < q) :
    (resonanceCatalog q).card = q.totient := by
  rw [resonanceCatalog, Finset.card_image_of_injOn (parameter_injOn_primitiveRoots hq),
    Complex.card_primitiveRoots]

/-- Distinct proper orders do not duplicate a parameter in the catalog. -/
theorem catalog_disjoint {q r : ℕ} (hq : 1 < q) (hr : 1 < r) (hqr : q ≠ r) :
    Disjoint (resonanceCatalog q) (resonanceCatalog r) := by
  apply Finset.disjoint_left.mpr
  intro c hc hd
  obtain ⟨m, hm, rfl⟩ := Finset.mem_image.mp hc
  obtain ⟨n, hn, he⟩ := Finset.mem_image.mp hd
  have heq := parameter_injective_halfPlane (primitive_re_lt_one hr hn)
    (primitive_re_lt_one hq hm).le he
  exact Finset.disjoint_left.mp (IsPrimitiveRoot.disjoint hqr) hm (heq ▸ hn)

/-- Every proper resonance is a chart-valid, zero-scale boundary parameter. -/
theorem catalog_coordinates {q : ℕ} (hq : 1 < q) {c : ℂ}
    (hc : c ∈ resonanceCatalog q) :
    branchDomain c ∧ c ∈ MainCardioidRuler.boundary ∧ inverseScale c = 0 := by
  obtain ⟨m, hm, rfl⟩ := Finset.mem_image.mp hc
  have hn := (isPrimitiveRoot_of_mem_primitiveRoots hm).norm'_eq_one (Nat.ne_zero_of_lt hq)
  refine ⟨branchDomain_parameter (primitive_re_lt_one hq hm), ⟨m, hn, rfl⟩, ?_⟩
  simp only [inverseScale, markedMultiplier_parameter (primitive_re_lt_one hq hm), hn,
    Real.log_one, neg_zero]

/-- Denominator one supplies exactly the cusp, outside the marked chart. -/
theorem catalog_one_cusp :
    resonanceCatalog 1 = {(1 / 4 : ℂ)} ∧ ¬branchDomain (1 / 4 : ℂ) := by
  norm_num [resonanceCatalog, IsPrimitiveRoot.primitiveRoots_one, parameterFromMultiplier,
    MainCardioidRuler.parameter, branchDomain_iff]

/-- A reduced proper rational resonance needs no additional chart hypothesis. -/
theorem resonance_admissible {p q : ℕ} (hq : 1 < q) (hpq : p.Coprime q) :
    admissible 0 (-resonanceAngle p q) := by
  rw [admissible_iff, resonance_effectMultiplier]
  exact primitive_re_lt_one hq ((mem_primitiveRoots (lt_trans Nat.zero_lt_one hq)).mpr
    (resonance_primitive p q (Nat.ne_zero_of_lt hq) hpq))

/-- The catalog contains all and only the reduced rational representatives. -/
theorem mem_catalog_iff_rational {q : ℕ} (hq : 1 < q) {c : ℂ} :
    c ∈ resonanceCatalog q ↔
      ∃ p < q, p.Coprime q ∧ resonanceParameter p q = c := by
  simp only [resonanceCatalog, Finset.mem_image,
    mem_primitiveRoots (lt_trans Nat.zero_lt_one hq),
    Complex.isPrimitiveRoot_iff _ q (Nat.ne_zero_of_lt hq),
    resonanceParameter, resonanceMultiplier]
  aesop

/-- The actual chart observable yields the conjugate primitive-root spectrum. -/
theorem catalog_turn_spectrum_conj {q : ℕ} (hq : 1 < q) (k : ℕ) :
    (∑ c ∈ resonanceCatalog q, inverseTurn c ^ k) =
      conj (∑ m ∈ primitiveRoots q ℂ, m ^ k) := by
  rw [resonanceCatalog, Finset.sum_image (parameter_injOn_primitiveRoots hq)]
  simpa only [map_sum, map_pow] using
    Finset.sum_congr rfl (fun m hm => congrArg (fun z : ℂ => z ^ k)
      (primitive_inverseTurn hq hm))

/-- The actual marked inverse-turn catalog has exactly the Ramanujan spectrum. -/
theorem catalog_turn_spectrum {q : ℕ} (hq : 1 < q) (k : ℕ) :
    (∑ c ∈ resonanceCatalog q, inverseTurn c ^ k) =
      RamanujanPhase.rootSpectrum q k := by
  exact (catalog_turn_spectrum_conj hq k).trans (RamanujanPhase.rootSpectrum_conj q k)

/-- The first angular moment of each actual proper-order catalog is the Möbius value. -/
theorem catalog_first_moment {q : ℕ} (hq : 1 < q) :
    (∑ c ∈ resonanceCatalog q, inverseTurn c) = (ArithmeticFunction.moebius q : ℂ) := by
  simpa only [pow_one] using
    (catalog_turn_spectrum hq 1).trans (RamanujanPhase.rootSpectrum_one_frequency q)

end
end FractalSync.JuliaRamanujanPhase
