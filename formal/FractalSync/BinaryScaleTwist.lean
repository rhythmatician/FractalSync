import FractalSync.BinaryMetricCoordinates
import FractalSync.BinaryRecursiveIFS
import Mathlib.Topology.MetricSpace.Contracting

/-!
# The coupled scale/twist specialization from issue #283

The structural results allow independent axial and planar contractions. These
corollaries impose the proposed relation `zeta = r exp(i theta)`, using the same
normalization as the address derivative metric.
-/

namespace FractalSync.RecursiveArchitecture

open FractalSync.BinaryMetricCoordinates

/-- The scale/twist generators are actual contractions with gain `abs r` in
the product metric. The topology theorem below uses no Euclidean-norm identity. -/
theorem scaleTwist_generator_contracting (r theta : ℝ) (hr : |r| < 1) (i : Bool) :
    ContractingWith ‖r‖₊ (binaryGenerator r (spiralParameter r theta) i) := by
  have hgain : binaryContraction r (spiralParameter r theta) = ‖r‖₊ := by
    apply Subtype.ext
    change max ‖spiralParameter r theta‖ |r| = ‖r‖
    rw [norm_spiralParameter, Real.norm_eq_abs, max_self]
  refine ⟨by simpa only [← NNReal.coe_lt_coe, coe_nnnorm, Real.norm_eq_abs] using hr, ?_⟩
  simpa only [hgain] using
    binaryGenerator_lipschitz r (spiralParameter r theta) i

/-- The proposed two-parameter scale/twist family has exactly the shared-series
connectedness locus described in the issue, for its unthickened attractor. -/
theorem scaleTwist_connected_iff_common_ternary_root (r theta : ℝ) (hr : |r| < 1) :
    IsConnected (binaryAttractor r (spiralParameter r theta)) ↔
      ∃ a : ℕ → TernaryDigit, a 0 = .plus ∧
        ternarySeries r a = 0 ∧ ternarySeries (spiralParameter r theta) a = 0 := by
  exact binary_connected_iff_common_ternary_root r (spiralParameter r theta) hr
    (by simpa only [norm_spiralParameter] using hr)

/-- No twist restores connectedness in the physical small-scale regime. -/
theorem scaleTwist_not_preconnected_of_lt_half (r theta : ℝ)
    (hr0 : 0 ≤ r) (hr : r < 1 / 2) :
    ¬ IsPreconnected (binaryAttractor r (spiralParameter r theta)) := by
  apply binary_not_preconnected_of_lt_half r (spiralParameter r theta) hr0 hr
  rw [norm_spiralParameter, abs_of_nonneg hr0]
  linarith

end FractalSync.RecursiveArchitecture
