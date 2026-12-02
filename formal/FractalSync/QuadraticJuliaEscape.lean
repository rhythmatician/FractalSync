import FractalSync.QuadraticJuliaInvariance
import Mathlib.Topology.MetricSpace.ProperSpace

/-!
# Escape radius and compactness for actual quadratic filled Julia sets

For `‖c‖ ≤ 2`, a bounded orbit stays in the closed disk of radius two.
Consequently the bounded-orbit set is an intersection of closed preimages,
and is compact. These statements concern the literal complex polynomial.
-/

namespace FractalSync.QuadraticJuliaSet

open Set
open FractalSync.ExteriorRulerBounds (orbitTail)

theorem norm_quadratic_lower (c z : ℂ) :
    ‖z‖ ^ 2 - ‖c‖ ≤ ‖quadratic c z‖ := by
  simpa only [quadratic, norm_neg, sub_neg_eq_add, Complex.norm_pow] using
    norm_sub_norm_le (z ^ (2 : ℕ)) (-c)

theorem norm_iterate_escape_lower {c z : ℂ} (hc : ‖c‖ ≤ 2)
    (hz : 2 ≤ ‖z‖) (n : ℕ) :
    ‖z‖ + n * (‖z‖ - 2) ≤ ‖(quadratic c)^[n] z‖ := by
  induction n with
  | zero => simp
  | succ n ih =>
    have hn : 0 ≤ (n : ℝ) * (‖z‖ - 2) := mul_nonneg (Nat.cast_nonneg n) (sub_nonneg.mpr hz)
    simp only [Function.iterate_succ_apply', Nat.cast_add, Nat.cast_one]
    nlinarith [norm_quadratic_lower c ((quadratic c)^[n] z),
      sq_nonneg (‖(quadratic c)^[n] z‖ - 2)]

/-- Every point with bounded forward orbit lies in the radius-two escape disk. -/
theorem norm_le_two_of_mem_filledJulia {c z : ℂ} (hc : ‖c‖ ≤ 2)
    (hz : z ∈ filledJulia c) : ‖z‖ ≤ 2 := by
  by_contra h
  obtain ⟨B, hB⟩ := hz
  obtain ⟨n, hn⟩ := exists_nat_gt ((B - ‖z‖) / (‖z‖ - 2))
  have hn' := (div_lt_iff₀ (sub_pos.mpr (lt_of_not_ge h))).mp hn
  linarith [norm_iterate_escape_lower hc (lt_of_not_ge h).le n, hB (mem_range_self n)]

theorem iterate_mem_filledJulia {c z : ℂ} (hz : z ∈ filledJulia c) (n : ℕ) :
    (quadratic c)^[n] z ∈ filledJulia c := by
  exact (show MapsTo (quadratic c) (filledJulia c) (filledJulia c) from
    fun w hw => (quadratic_mem_filledJulia_iff c w).mpr hw).iterate n hz

theorem orbitTail_eq_iterate (c z : ℂ) (n : ℕ) :
    orbitTail c z n = (quadratic c)^[n] z := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [orbitTail, Function.iterate_succ_apply', quadratic, ih]

theorem orbitTail_mem_filledJulia {c z : ℂ} (hz : z ∈ filledJulia c) (n : ℕ) :
    orbitTail c z n ∈ filledJulia c := by
  simpa only [orbitTail_eq_iterate] using iterate_mem_filledJulia hz n

theorem mem_filledJulia_iff_forall_norm_le_two {c z : ℂ} (hc : ‖c‖ ≤ 2) :
    z ∈ filledJulia c ↔ ∀ n : ℕ, ‖(quadratic c)^[n] z‖ ≤ 2 := by
  exact ⟨fun hz n => norm_le_two_of_mem_filledJulia hc (iterate_mem_filledJulia hz n),
    fun h => ⟨2, fun _ ⟨n, hn⟩ => hn ▸ h n⟩⟩

theorem isClosed_filledJulia {c : ℂ} (hc : ‖c‖ ≤ 2) : IsClosed (filledJulia c) := by
  have heq : filledJulia c = ⋂ n : ℕ, {z : ℂ | ‖(quadratic c)^[n] z‖ ≤ 2} := by
    ext z
    simp only [mem_iInter, mem_setOf_eq, mem_filledJulia_iff_forall_norm_le_two hc]
  rw [heq]
  exact isClosed_iInter fun n => isClosed_le
    (((continuous_id.pow 2).add continuous_const).iterate n).norm continuous_const

theorem isCompact_filledJulia {c : ℂ} (hc : ‖c‖ ≤ 2) : IsCompact (filledJulia c) := by
  refine (isCompact_closedBall (0 : ℂ) 2).of_isClosed_subset
    (isClosed_filledJulia hc) ?_
  exact fun z hz => by simpa using norm_le_two_of_mem_filledJulia hc hz

end FractalSync.QuadraticJuliaSet
