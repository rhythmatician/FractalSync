import Mathlib.NumberTheory.ArithmeticFunction
import Mathlib.RingTheory.RootsOfUnity.Complex
import Mathlib.Algebra.Ring.GeomSum

/-! # Exact denominator-resolved phase sums (#339)

The spectrum is defined as a sum over actual primitive complex roots of unity.
Its integer divisor formula is derived by partitioning all roots by their exact
order and applying Möbius inversion. These finite identities do not assume the
Riemann hypothesis, numerical root finding, or a musical interpretation.
-/

namespace FractalSync.RamanujanPhase

open Finset Polynomial
open scoped BigOperators Classical

noncomputable section

/-- Fourier coefficient of the equally weighted primitive order-`q` phases. -/
def rootSpectrum (q k : ℕ) : ℂ := ∑ z ∈ primitiveRoots q ℂ, z ^ k

/-- The integer Ramanujan divisor formula; `q = 0` is a totalized convention. -/
def divisorSpectrum (q k : ℕ) : ℤ :=
  ∑ d ∈ (q.gcd k).divisors, (d : ℤ) * ArithmeticFunction.moebius (q / d)

/-- All primitive shells through denominator `N`, including order one. -/
def cumulativeSpectrum (N k : ℕ) : ℂ := ∑ q ∈ Icc 1 N, rootSpectrum q k

/-- Primitive shells with denominator at least two; the cusp reference is omitted. -/
def satelliteSpectrum (N k : ℕ) : ℂ := ∑ q ∈ Icc 2 N, rootSpectrum q k

/-- The finite Mertens sum, including the denominator-one reference. -/
def mertens (N : ℕ) : ℤ := ∑ q ∈ Icc 1 N, ArithmeticFunction.moebius q

theorem sum_nthRoots_pow (q k : ℕ) (hq : q ≠ 0) :
    ∑ z ∈ nthRootsFinset q (1 : ℂ), z ^ k = if q ∣ k then (q : ℂ) else 0 := by
  have hz := Complex.isPrimitiveRoot_exp q hq
  simp only [nthRootsFinset, hz.nthRoots_eq (one_pow q), mul_one,
    Multiset.toFinset_map, ← Finset.range_val, Finset.val_toFinset]
  rw [Finset.sum_image hz.injOn_pow]
  simp_rw [pow_right_comm _ _ k]
  split_ifs with hk
  · simp [(hz.pow_eq_one_iff_dvd k).mpr hk]
  · refine eq_zero_of_ne_zero_of_mul_left_eq_zero
      (sub_ne_zero.mpr (Ne.symm ((hz.pow_eq_one_iff_dvd k).not.mpr hk))) ?_
    rw [mul_neg_geom_sum, pow_right_comm _ k q, hz.pow_eq_one, one_pow, sub_self]

theorem rootSpectrum_divisor_sums (q k : ℕ) (hq : q ≠ 0) :
    ∑ d ∈ q.divisors, rootSpectrum d k = if q ∣ k then (q : ℂ) else 0 := by
  simp only [rootSpectrum]
  rw [← Finset.sum_biUnion (fun _ _ _ _ h => IsPrimitiveRoot.disjoint h),
    ← IsPrimitiveRoot.nthRoots_one_eq_biUnion_primitiveRoots]
  exact sum_nthRoots_pow q k hq

theorem rootSpectrum_eq_moebius_sum (q k : ℕ) (hq : q ≠ 0) :
    rootSpectrum q k =
      ∑ d ∈ q.divisors,
        (ArithmeticFunction.moebius (q / d) : ℂ) * (if d ∣ k then (d : ℂ) else 0) := by
  simpa only [Nat.sum_divisorsAntidiagonal'
    (fun a b => (ArithmeticFunction.moebius a : ℂ) * (if b ∣ k then (b : ℂ) else 0))] using
    ((ArithmeticFunction.sum_eq_iff_sum_mul_moebius_eq
      (f := fun d => rootSpectrum d k)
      (g := fun d => if d ∣ k then (d : ℂ) else 0)).mp
      (fun n hn => rootSpectrum_divisor_sums n k hn.ne') q (Nat.pos_of_ne_zero hq)).symm

theorem divisors_filter_gcd (q k : ℕ) (hq : q ≠ 0) :
    q.divisors.filter (fun d => d ∣ k) = (q.gcd k).divisors := by
  ext d
  simp [Nat.mem_divisors, Nat.dvd_gcd_iff, hq, Nat.gcd_ne_zero_left hq]

/-- The actual primitive-root Fourier sum is exactly an integer divisor sum. -/
theorem rootSpectrum_eq_divisorSpectrum (q k : ℕ) (hq : q ≠ 0) :
    rootSpectrum q k = (divisorSpectrum q k : ℂ) := by
  rw [rootSpectrum_eq_moebius_sum q k hq]
  simp only [mul_ite, mul_zero]
  rw [← Finset.sum_filter, divisors_filter_gcd q k hq]
  simp [divisorSpectrum, mul_comm]

/-- The order-zero convention contributes no roots. -/
theorem rootSpectrum_zero_denominator (k : ℕ) : rootSpectrum 0 k = 0 := by
  simp [rootSpectrum]

/-- The zero-frequency coefficient counts the primitive phases. -/
theorem rootSpectrum_zero_frequency (q : ℕ) : rootSpectrum q 0 = (q.totient : ℂ) := by
  simp [rootSpectrum, Complex.card_primitiveRoots]

/-- The first harmonic is exactly the Möbius function. -/
theorem rootSpectrum_one_frequency (q : ℕ) :
    rootSpectrum q 1 = (ArithmeticFunction.moebius q : ℂ) := by
  by_cases hq : q = 0
  · simp [hq, rootSpectrum_zero_denominator]
  · simpa [divisorSpectrum] using rootSpectrum_eq_divisorSpectrum q 1 hq

/-- Reversing every phase does not alter an equally weighted primitive shell. -/
theorem rootSpectrum_conj (q k : ℕ) : star (rootSpectrum q k) = rootSpectrum q k := by
  by_cases hq : q = 0
  · simp [hq, rootSpectrum_zero_denominator]
  · simp [rootSpectrum_eq_divisorSpectrum q k hq]

/-- Order one consists only of the phase-one reference. -/
theorem rootSpectrum_one_denominator (k : ℕ) : rootSpectrum 1 k = 1 := by
  simp [rootSpectrum, IsPrimitiveRoot.primitiveRoots_one]

/-- The first harmonic of the complete finite phase catalog is the Mertens sum. -/
theorem cumulativeSpectrum_one (N : ℕ) : cumulativeSpectrum N 1 = (mertens N : ℂ) := by
  simp [cumulativeSpectrum, mertens, rootSpectrum_one_frequency]

/-- Removing the order-one reference subtracts exactly one at every frequency. -/
theorem satelliteSpectrum_add_one (N k : ℕ) (hN : 1 ≤ N) :
    satelliteSpectrum N k + 1 = cumulativeSpectrum N k := by
  simpa [satelliteSpectrum, cumulativeSpectrum, Finset.Icc_erase_left,
    ← Finset.Icc_succ_left_eq_Ioc, rootSpectrum_one_denominator] using
    Finset.sum_erase_add (Icc 1 N) (fun q => rootSpectrum q k)
      (Finset.mem_Icc.mpr ⟨le_rfl, hN⟩)

/-- The satellite-only first harmonic is `M(N) - 1`, not `M(N)`. -/
theorem satelliteSpectrum_one (N : ℕ) (hN : 1 ≤ N) :
    satelliteSpectrum N 1 = (mertens N : ℂ) - 1 := by
  exact (eq_sub_iff_add_eq.mpr (satelliteSpectrum_add_one N 1 hN)).trans
    (congrArg (fun z : ℂ => z - 1) (cumulativeSpectrum_one N))

/-- Each denominator shell is periodic in the integer harmonic index. -/
theorem rootSpectrum_period (q k : ℕ) : rootSpectrum q (k + q) = rootSpectrum q k := by
  refine Finset.sum_congr rfl ?_
  intro z hz
  rw [pow_add, (isPrimitiveRoot_of_mem_primitiveRoots hz).pow_eq_one, mul_one]

end
end FractalSync.RamanujanPhase
