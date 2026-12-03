import FractalSync.BinaryRecursiveTopology
import FractalSync.RecursiveConnectedIFS
import Mathlib.Analysis.Convex.PathConnected
import Mathlib.Analysis.Normed.Module.Convex

/-!
# Connectedness of the binary spiral/axial attractor

The series-defined family is the actual invariant set of the affine maps
`(w,z) ↦ (±1 + zeta*w, ±1 + r*z)`, with the same sign in both coordinates.
The explicit invariant cylinder is compact and connected. Nested contractive
images prove that first-level overlap is sufficient for connectedness, and
therefore give the simultaneous ternary-series root criterion for the whole
unthickened attractor. The product metric used for contraction is the maximum
of coordinate distances; the connectedness assertion is topological.
-/

open Set
open scoped NNReal

namespace FractalSync.RecursiveArchitecture

noncomputable def binaryGenerator (r : ℝ) (zeta : ℂ) (i : Bool) (p : ℂ × ℝ) : ℂ × ℝ :=
  (signedDigit ℂ i + zeta * p.1, signedDigit ℝ i + r * p.2)

noncomputable def binaryContraction (r : ℝ) (zeta : ℂ) : ℝ≥0 :=
  ⟨max ‖zeta‖ |r|, le_max_of_le_left (norm_nonneg zeta)⟩

noncomputable def binaryInvariantCylinder (r : ℝ) (zeta : ℂ) : Set (ℂ × ℝ) :=
  Metric.closedBall 0 (1 - ‖zeta‖)⁻¹ ×ˢ Metric.closedBall 0 (1 - |r|)⁻¹

theorem binaryContraction_lt_one (r : ℝ) (zeta : ℂ)
    (hr : |r| < 1) (hzeta : ‖zeta‖ < 1) : binaryContraction r zeta < 1 := by
  exact max_lt hzeta hr

theorem binaryGenerator_lipschitz (r : ℝ) (zeta : ℂ) (i : Bool) :
    LipschitzWith (binaryContraction r zeta) (binaryGenerator r zeta i) := by
  apply LipschitzWith.of_dist_le_mul
  intro x y
  change max (dist (signedDigit ℂ i + zeta * x.1) (signedDigit ℂ i + zeta * y.1))
    (dist (signedDigit ℝ i + r * x.2) (signedDigit ℝ i + r * y.2)) ≤
      max ‖zeta‖ |r| * max (dist x.1 y.1) (dist x.2 y.2)
  simp only [dist_eq_norm, add_sub_add_left_eq_sub, ← mul_sub, norm_mul, Real.norm_eq_abs]
  exact max_le
    (mul_le_mul (le_max_left _ _) (le_max_left _ _) (norm_nonneg _)
      (le_max_of_le_left (norm_nonneg _)))
    (mul_le_mul (le_max_right _ _) (le_max_right _ _) (abs_nonneg _)
      (le_max_of_le_left (norm_nonneg _)))

theorem binaryAddressPoint_head_tail (r : ℝ) (zeta : ℂ)
    (hr : |r| < 1) (hzeta : ‖zeta‖ < 1) (a : ℕ → Bool) :
    binaryAddressPoint r zeta a = binaryGenerator r zeta (a 0)
      (binaryAddressPoint r zeta (fun n => a (n + 1))) := by
  apply Prod.ext
  · exact signedSeries_head_tail zeta hzeta a
  · exact signedSeries_head_tail r (by simpa only [Real.norm_eq_abs] using hr) a

theorem binaryGenerator_image (r : ℝ) (zeta : ℂ)
    (hr : |r| < 1) (hzeta : ‖zeta‖ < 1) (i : Bool) :
    binaryGenerator r zeta i '' binaryAttractor r zeta = binaryPiece r zeta i := by
  apply Set.Subset.antisymm
  · rintro x ⟨y, ⟨a, rfl⟩, rfl⟩
    refine ⟨prependAddress i a, rfl, ?_⟩
    exact binaryAddressPoint_head_tail r zeta hr hzeta (prependAddress i a)
  · rintro x ⟨a, ha, rfl⟩
    refine ⟨binaryAddressPoint r zeta (fun n => a (n + 1)), Set.mem_range_self _, ?_⟩
    change a 0 = i at ha
    simpa only [ha] using (binaryAddressPoint_head_tail r zeta hr hzeta a).symm

theorem binaryAttractor_fixed (r : ℝ) (zeta : ℂ)
    (hr : |r| < 1) (hzeta : ‖zeta‖ < 1) :
    binaryAttractor r zeta = twoMapImage (binaryGenerator r zeta) (binaryAttractor r zeta) := by
  simp only [twoMapImage, binaryGenerator_image r zeta hr hzeta]
  exact binaryAttractor_eq_union r zeta

theorem binaryAttractor_subset_cylinder (r : ℝ) (zeta : ℂ)
    (hr : |r| < 1) (hzeta : ‖zeta‖ < 1) :
    binaryAttractor r zeta ⊆ binaryInvariantCylinder r zeta := by
  rintro p ⟨a, rfl⟩
  constructor
  · simpa only [Metric.mem_closedBall, dist_zero_right] using norm_signedSeries_le zeta hzeta a
  · simpa only [Metric.mem_closedBall, dist_zero_right, Real.norm_eq_abs] using
      norm_signedSeries_le r (by simpa only [Real.norm_eq_abs] using hr) a

theorem signedAffine_norm_bound {K : Type*} [RCLike K] (z : K) (hz : ‖z‖ < 1)
    (i : Bool) (x : K) (hx : ‖x‖ ≤ (1 - ‖z‖)⁻¹) :
    ‖signedDigit K i + z * x‖ ≤ (1 - ‖z‖)⁻¹ := by
  calc
    ‖signedDigit K i + z * x‖ ≤ 1 + ‖z‖ * ‖x‖ := by
      simpa only [norm_signedDigit, norm_mul] using norm_add_le (signedDigit K i) (z * x)
    _ ≤ 1 + ‖z‖ * (1 - ‖z‖)⁻¹ :=
      add_le_add_left (mul_le_mul_of_nonneg_left hx (norm_nonneg z)) _
    _ = (1 - ‖z‖)⁻¹ := by
      have h := mul_inv_cancel₀ (ne_of_gt (sub_pos.mpr hz))
      nlinarith

theorem binaryCylinder_invariant (r : ℝ) (zeta : ℂ)
    (hr : |r| < 1) (hzeta : ‖zeta‖ < 1) :
    twoMapImage (binaryGenerator r zeta) (binaryInvariantCylinder r zeta) ⊆
      binaryInvariantCylinder r zeta := by
  intro p hp
  obtain ⟨i, x, hx, rfl⟩ := (mem_twoMapImage_iff _ _ p).mp hp
  constructor
  · simpa only [Metric.mem_closedBall, dist_zero_right] using
      signedAffine_norm_bound zeta hzeta i x.1 (by simpa only
        [Metric.mem_closedBall, dist_zero_right] using hx.1)
  · simpa only [Metric.mem_closedBall, dist_zero_right, Real.norm_eq_abs] using
      signedAffine_norm_bound r (by simpa only [Real.norm_eq_abs] using hr) i x.2
        (by simpa only [Metric.mem_closedBall, dist_zero_right, Real.norm_eq_abs] using hx.2)

theorem isCompact_binaryInvariantCylinder (r : ℝ) (zeta : ℂ) :
    IsCompact (binaryInvariantCylinder r zeta) := by
  exact (isCompact_closedBall _ _).prod (isCompact_closedBall _ _)

theorem isConnected_binaryInvariantCylinder (r : ℝ) (zeta : ℂ)
    (hr : |r| < 1) (hzeta : ‖zeta‖ < 1) :
    IsConnected (binaryInvariantCylinder r zeta) := by
  apply IsConnected.prod
  · exact (convex_closedBall (0 : ℂ) _).isConnected
      ⟨0, Metric.mem_closedBall_self (inv_nonneg.mpr (sub_nonneg.mpr hzeta.le))⟩
  · exact (convex_closedBall (0 : ℝ) _).isConnected
      ⟨0, Metric.mem_closedBall_self (inv_nonneg.mpr (sub_nonneg.mpr hr.le))⟩

/-- For the actual compact binary affine attractor, first-level overlap is
both necessary and sufficient for topological connectedness. -/
theorem binary_connected_iff_overlap (r : ℝ) (zeta : ℂ)
    (hr : |r| < 1) (hzeta : ‖zeta‖ < 1) :
    IsConnected (binaryAttractor r zeta) ↔
      (binaryPiece r zeta true ∩ binaryPiece r zeta false).Nonempty := by
  constructor
  · intro h
    exact binary_preconnected_implies_overlap r zeta hr hzeta h.isPreconnected
  · intro hoverlap
    apply isConnected_invariant_of_twoMap_overlap (binaryGenerator r zeta)
      (binaryContraction r zeta) (binaryAttractor r zeta) (binaryInvariantCylinder r zeta)
      (binaryGenerator_lipschitz r zeta) (binaryContraction_lt_one r zeta hr hzeta)
      (binaryAttractor_fixed r zeta hr hzeta) (isCompact_binaryAttractor r zeta hr hzeta).isClosed
      (Set.range_nonempty _) (binaryAttractor_subset_cylinder r zeta hr hzeta)
      (isCompact_binaryInvariantCylinder r zeta) (isConnected_binaryInvariantCylinder r zeta hr hzeta)
      (binaryCylinder_invariant r zeta hr hzeta)
    simpa only [binaryGenerator_image r zeta hr hzeta] using hoverlap

/-- The two evaluations must use the same ternary coefficients, with
constant coefficient one. Both series converge under the stated hypotheses. -/
theorem binary_connected_iff_common_ternary_root (r : ℝ) (zeta : ℂ)
    (hr : |r| < 1) (hzeta : ‖zeta‖ < 1) :
    IsConnected (binaryAttractor r zeta) ↔
      ∃ a : ℕ → TernaryDigit, a 0 = .plus ∧
        ternarySeries r a = 0 ∧ ternarySeries zeta a = 0 := by
  exact (binary_connected_iff_overlap r zeta hr hzeta).trans
    (binary_overlap_iff_common_ternary_root r zeta hr hzeta)

end FractalSync.RecursiveArchitecture
