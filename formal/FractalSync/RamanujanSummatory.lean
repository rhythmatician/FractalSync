import FractalSync.JuliaRamanujanPhase

/-! # Finite cumulative primitive-phase spectra (#339)

The finite sum over all denominator shells rearranges into Mertens sums at
integer quotients. No asymptotic estimate or Riemann-hypothesis input is used.
-/

namespace FractalSync.RamanujanSummatory

open Finset
open FractalSync.RamanujanPhase
open FractalSync.JuliaRamanujanPhase
open FractalSync.JuliaMarkedBranch
open scoped BigOperators Classical

noncomputable section

/-- Reindex a nonzero harmonic by its divisors rather than the shell divisors. -/
theorem rootSpectrum_frequency_divisors (q k : ℕ) (hq : q ≠ 0) (hk : k ≠ 0) :
    rootSpectrum q k = ∑ d ∈ k.divisors,
      if d ∣ q then (d : ℂ) * (ArithmeticFunction.moebius (q / d) : ℂ) else 0 := by
  rw [rootSpectrum_eq_divisorSpectrum q k hq]
  simp only [divisorSpectrum, Int.cast_sum, Int.cast_mul, Int.cast_natCast]
  rw [Nat.gcd_comm, ← divisors_filter_gcd k q hk, Finset.sum_filter]

/-- Multiples of a positive divisor up to `N` correspond to quotients up to `N/d`. -/
theorem sum_Icc_dvd_quotient (N d : ℕ) (hd : 0 < d) (f : ℕ → ℂ) :
    (∑ q ∈ Icc 1 N, if d ∣ q then f (q / d) else 0) =
      ∑ j ∈ Icc 1 (N / d), f j := by
  rw [← Finset.sum_filter]
  refine Finset.sum_bij' (fun q _ => q / d) (fun j _ => d * j) ?_ ?_ ?_ ?_ ?_
  · exact fun q hq => Finset.mem_Icc.mpr ⟨
      Nat.div_pos_iff.mpr ⟨hd, Nat.le_of_dvd
        (lt_of_lt_of_le Nat.zero_lt_one (Finset.mem_Icc.mp (Finset.mem_filter.mp hq).1).1)
        (Finset.mem_filter.mp hq).2⟩,
      Nat.div_le_div_right (Finset.mem_Icc.mp (Finset.mem_filter.mp hq).1).2⟩
  · intro j hj
    refine Finset.mem_filter.mpr ⟨Finset.mem_Icc.mpr
      ⟨Nat.mul_pos hd (Finset.mem_Icc.mp hj).1, ?_⟩, dvd_mul_right d j⟩
    simpa only [Nat.mul_comm] using (Nat.le_div_iff_mul_le hd).mp (Finset.mem_Icc.mp hj).2
  · exact fun q hq => Nat.mul_div_cancel_left' (Finset.mem_filter.mp hq).2
  · exact fun j _ => Nat.mul_div_cancel_left j hd
  · exact fun _ _ => rfl

/-- Every finite nonzero harmonic is a divisor-weighted sum of Mertens values. -/
theorem cumulativeSpectrum_mertens (N k : ℕ) (hk : k ≠ 0) :
    cumulativeSpectrum N k =
      ∑ d ∈ k.divisors, (d : ℂ) * (mertens (N / d) : ℂ) := by
  calc
    (∑ q ∈ Icc 1 N, rootSpectrum q k) =
        ∑ q ∈ Icc 1 N, ∑ d ∈ k.divisors,
          if d ∣ q then (d : ℂ) * (ArithmeticFunction.moebius (q / d) : ℂ) else 0 := by
      exact Finset.sum_congr rfl (fun q hq => rootSpectrum_frequency_divisors q k
        (Nat.ne_of_gt (lt_of_lt_of_le Nat.zero_lt_one (Finset.mem_Icc.mp hq).1)) hk)
    _ = ∑ d ∈ k.divisors, (d : ℂ) * (mertens (N / d) : ℂ) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun d hd => ?_)
      rw [sum_Icc_dvd_quotient N d (Nat.pos_of_mem_divisors hd)
        (fun j => (d : ℂ) * (ArithmeticFunction.moebius j : ℂ))]
      simp [mertens, Finset.mul_sum]

/-- The primary-order spectrum removes the cusp reference at every harmonic. -/
theorem satelliteSpectrum_mertens (N k : ℕ) (hN : 1 ≤ N) (hk : k ≠ 0) :
    satelliteSpectrum N k =
      (∑ d ∈ k.divisors, (d : ℂ) * (mertens (N / d) : ℂ)) - 1 := by
  exact (eq_sub_iff_add_eq.mpr (satelliteSpectrum_add_one N k hN)).trans
    (congrArg (fun z : ℂ => z - 1) (cumulativeSpectrum_mertens N k hk))

/-- The cumulative moment uses the actual marked inverse turn at distinct
proper-order parameter catalogs; the cusp contributes the subtracted one. -/
theorem catalog_cumulative_spectrum (N k : ℕ) (hN : 1 ≤ N) (hk : k ≠ 0) :
    (∑ q ∈ Icc 2 N, ∑ c ∈ resonanceCatalog q, inverseTurn c ^ k) =
      (∑ d ∈ k.divisors, (d : ℂ) * (mertens (N / d) : ℂ)) - 1 := by
  calc
    (∑ q ∈ Icc 2 N, ∑ c ∈ resonanceCatalog q, inverseTurn c ^ k) =
        satelliteSpectrum N k := by
      exact Finset.sum_congr rfl (fun q hq =>
        catalog_turn_spectrum (Finset.mem_Icc.mp hq).1 k)
    _ = (∑ d ∈ k.divisors, (d : ℂ) * (mertens (N / d) : ℂ)) - 1 :=
      satelliteSpectrum_mertens N k hN hk

end
end FractalSync.RamanujanSummatory
