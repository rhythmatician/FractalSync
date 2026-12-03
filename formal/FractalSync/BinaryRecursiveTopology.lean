import FractalSync.BinaryRecursiveGeometry
import Mathlib.Analysis.Normed.Group.FunctionSeries
import Mathlib.Topology.Compactness.Compact
import Mathlib.Topology.Connected.Clopen

/-!
# Topology of the binary recursive family

The address space is the compact product `Bool^Nat`. Uniform geometric
summability makes the actual spatial address map continuous. This connects
the first-level-overlap calculation to topological statements about the full
compact limit set; no solid thickening or navigability claim is implied.
-/

open Set Filter
open scoped Topology

namespace FractalSync.RecursiveArchitecture

def binaryAttractor (r : ℝ) (zeta : ℂ) : Set (ℂ × ℝ) :=
  Set.range (binaryAddressPoint r zeta)

theorem continuous_signedSeries {K : Type*} [RCLike K] (z : K) (hz : ‖z‖ < 1) :
    Continuous (signedSeries z : (ℕ → Bool) → K) := by
  exact continuous_tsum
    (fun n => ((continuous_of_discreteTopology : Continuous (signedDigit K)).comp
      (continuous_apply n)).mul (continuous_const (y := z ^ n)))
    (summable_geometric_of_lt_one (norm_nonneg z) hz)
    (fun n a => by simp only [norm_mul, norm_signedDigit, norm_pow, one_mul, le_refl])

theorem continuous_binaryAddressPoint (r : ℝ) (zeta : ℂ)
    (hr : |r| < 1) (hzeta : ‖zeta‖ < 1) :
    Continuous (binaryAddressPoint r zeta) := by
  exact (continuous_signedSeries zeta hzeta).prodMk
    (continuous_signedSeries r (by simpa only [Real.norm_eq_abs] using hr))

theorem isCompact_binaryAttractor (r : ℝ) (zeta : ℂ)
    (hr : |r| < 1) (hzeta : ‖zeta‖ < 1) :
    IsCompact (binaryAttractor r zeta) := by
  exact isCompact_range (continuous_binaryAddressPoint r zeta hr hzeta)

theorem isCompact_binaryPiece (r : ℝ) (zeta : ℂ)
    (hr : |r| < 1) (hzeta : ‖zeta‖ < 1) (first : Bool) :
    IsCompact (binaryPiece r zeta first) := by
  exact ((isClosed_singleton.preimage (continuous_apply 0)).isCompact).image
    (continuous_binaryAddressPoint r zeta hr hzeta)

theorem binaryPiece_nonempty (r : ℝ) (zeta : ℂ) (first : Bool) :
    (binaryPiece r zeta first).Nonempty := by
  exact ⟨binaryAddressPoint r zeta (fun _ => first), fun _ => first, rfl, rfl⟩

theorem binaryAttractor_eq_union (r : ℝ) (zeta : ℂ) :
    binaryAttractor r zeta = binaryPiece r zeta true ∪ binaryPiece r zeta false := by
  apply Set.Subset.antisymm
  · rintro x ⟨a, rfl⟩
    cases h : a 0 with
    | false => exact Or.inr ⟨a, h, rfl⟩
    | true => exact Or.inl ⟨a, h, rfl⟩
  · exact Set.union_subset (Set.image_subset_range _ _) (Set.image_subset_range _ _)

/-- Topological connectedness requires first-level overlap for this actual
compact family. The two pieces are nonempty and closed, not assumed connected. -/
theorem binary_preconnected_implies_overlap (r : ℝ) (zeta : ℂ)
    (hr : |r| < 1) (hzeta : ‖zeta‖ < 1)
    (hconnected : IsPreconnected (binaryAttractor r zeta)) :
    (binaryPiece r zeta true ∩ binaryPiece r zeta false).Nonempty := by
  have hplus : binaryPiece r zeta true ⊆ binaryAttractor r zeta := by
    rw [binaryAttractor_eq_union]
    exact Set.subset_union_left
  have hminus : binaryPiece r zeta false ⊆ binaryAttractor r zeta := by
    rw [binaryAttractor_eq_union]
    exact Set.subset_union_right
  exact ((isPreconnected_closed_iff.mp hconnected) _ _
    (isCompact_binaryPiece r zeta hr hzeta true).isClosed
    (isCompact_binaryPiece r zeta hr hzeta false).isClosed
    (binaryAttractor_eq_union r zeta).le
    ((binaryPiece_nonempty r zeta true).mono (fun _ hx => ⟨hplus hx, hx⟩))
    ((binaryPiece_nonempty r zeta false).mono (fun _ hx => ⟨hminus hx, hx⟩))).mono
      Set.inter_subset_right

/-- The small-scale regime is genuinely topologically disconnected, not just
a failure of a particular path planner. This concerns the unthickened set. -/
theorem binary_not_preconnected_of_lt_half (r : ℝ) (zeta : ℂ)
    (hr₀ : 0 ≤ r) (hr : r < 1 / 2) (hzeta : ‖zeta‖ < 1) :
    ¬ IsPreconnected (binaryAttractor r zeta) := by
  intro hconnected
  have hr₁ : |r| < 1 := by rw [abs_of_nonneg hr₀]; linarith
  exact (binaryPiece_disjoint_of_lt_half r zeta hr₀ hr).le_bot
    (binary_preconnected_implies_overlap r zeta hr₁ hzeta hconnected).choose_spec

end FractalSync.RecursiveArchitecture
