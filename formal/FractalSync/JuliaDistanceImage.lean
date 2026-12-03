import Mathlib.Topology.MetricSpace.HausdorffDistance
import Mathlib.Topology.MetricSpace.Lipschitz

/-!
# Distance-field images controlled by Hausdorff distance

The renderer in this module is the explicit observable
`x ↦ ψ (Metric.infDist x A / r)`, with positive spatial scale `r` and a
Lipschitz profile `ψ`. Its pointwise output change is controlled by the
Hausdorff distance of the underlying sets. This does not assert a bound for
escape-time coloring, arbitrary Julia renderers, or a perceptual image norm.
-/

namespace FractalSync.JuliaMorphology

open Set
open scoped NNReal

variable {E F : Type*} [PseudoMetricSpace E] [PseudoMetricSpace F]

/-- Finite Hausdorff distance controls the exact distance field at every point. -/
theorem infDist_dist_le_hausdorffDist {A B : Set E}
    (hfin : EMetric.hausdorffEdist A B ≠ ⊤) (x : E) :
    dist (Metric.infDist x A) (Metric.infDist x B) ≤ Metric.hausdorffDist A B := by
  rw [Real.dist_eq]
  apply abs_sub_le_iff.mpr
  constructor
  · simpa only [sub_le_iff_le_add, add_comm, Metric.hausdorffDist_comm] using
      (Metric.infDist_le_infDist_add_hausdorffDist (s := B) (t := A) (x := x)
        (by simpa only [EMetric.hausdorffEdist_comm] using hfin))
  · simpa only [sub_le_iff_le_add, add_comm] using
      (Metric.infDist_le_infDist_add_hausdorffDist (x := x) hfin)

/-- Nonempty compact sets satisfy the finiteness hypothesis of distance-field control. -/
theorem infDist_dist_le_hausdorffDist_of_isCompact {A B : Set E}
    (hA : IsCompact A) (hB : IsCompact B) (hAn : A.Nonempty) (hBn : B.Nonempty)
    (x : E) :
    dist (Metric.infDist x A) (Metric.infDist x B) ≤ Metric.hausdorffDist A B := by
  exact infDist_dist_le_hausdorffDist
    (Metric.hausdorffEdist_ne_top_of_nonempty_of_bounded hAn hBn hA.isBounded hB.isBounded) x

/-- A spatially scaled distance field followed by a chosen output profile. -/
noncomputable def distanceImage (ψ : ℝ → F) (r : ℝ) (A : Set E) (x : E) : F :=
  ψ (Metric.infDist x A / r)

/-- The explicit distance-field renderer has sensitivity at most `K / r`
to finite Hausdorff changes of the input set. -/
theorem distanceImage_dist_le_hausdorffDist {A B : Set E}
    (hfin : EMetric.hausdorffEdist A B ≠ ⊤) {ψ : ℝ → F} {K : ℝ≥0}
    (hψ : LipschitzWith K ψ) {r : ℝ} (hr : 0 < r) (x : E) :
    dist (distanceImage ψ r A x) (distanceImage ψ r B x) ≤
      (K : ℝ) / r * Metric.hausdorffDist A B := by
  apply (hψ.dist_le_mul (Metric.infDist x A / r) (Metric.infDist x B / r)).trans
  rw [Real.dist_eq, ← sub_div, abs_div, abs_of_pos hr, mul_div_left_comm, mul_comm]
  simpa only [Real.dist_eq] using
    mul_le_mul_of_nonneg_left (infDist_dist_le_hausdorffDist hfin x) (div_nonneg K.2 hr.le)

/-- The image estimate applies in particular to nonempty compact shapes. -/
theorem distanceImage_dist_le_hausdorffDist_of_isCompact {A B : Set E}
    (hA : IsCompact A) (hB : IsCompact B) (hAn : A.Nonempty) (hBn : B.Nonempty)
    {ψ : ℝ → F} {K : ℝ≥0} (hψ : LipschitzWith K ψ) {r : ℝ} (hr : 0 < r) (x : E) :
    dist (distanceImage ψ r A x) (distanceImage ψ r B x) ≤
      (K : ℝ) / r * Metric.hausdorffDist A B := by
  exact distanceImage_dist_le_hausdorffDist
    (Metric.hausdorffEdist_ne_top_of_nonempty_of_bounded hAn hBn hA.isBounded hB.isBounded)
    hψ hr x

/-- On a finite sampling grid, the same bound controls the product metric,
which is the maximum of the pixel distances. -/
theorem distanceImage_grid_dist_le_hausdorffDist {ι : Type*} [Fintype ι]
    (sample : ι → E) {A B : Set E} (hfin : EMetric.hausdorffEdist A B ≠ ⊤)
    {ψ : ℝ → F} {K : ℝ≥0} (hψ : LipschitzWith K ψ) {r : ℝ} (hr : 0 < r) :
    dist (fun i => distanceImage ψ r A (sample i))
      (fun i => distanceImage ψ r B (sample i)) ≤
        (K : ℝ) / r * Metric.hausdorffDist A B := by
  exact (dist_pi_le_iff
    (mul_nonneg (div_nonneg K.2 hr.le) Metric.hausdorffDist_nonneg)).2
    (fun i => distanceImage_dist_le_hausdorffDist hfin hψ hr (sample i))

end FractalSync.JuliaMorphology
