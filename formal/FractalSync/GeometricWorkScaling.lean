import FractalSync.DepthCertifiedLOD
import Mathlib.Tactic.Ring

/-!
# Tolerance scaling of a full recursive refinement budget

The exponent below describes branching versus contraction. It is not asserted
to equal Hausdorff dimension: overlapping generators and projected occlusion
can change the true observable complexity.
-/

namespace FractalSync.RecursiveLOD

/-- Branching exponent, without any separation or dimension claim. -/
noncomputable def branchingExponent (branching ratio : ℝ) : ℝ :=
  Real.log branching / (-Real.log ratio)

theorem branchingExponent_pos (branching ratio : ℝ)
    (hb : 1 < branching) (hr0 : 0 < ratio) (hr1 : ratio < 1) :
    0 < branchingExponent branching ratio := by
  exact div_pos (Real.log_pos hb) (neg_pos.mpr (Real.log_neg hr0 hr1))

/-- Geometric depth converted to its equivalent power of inverse tolerance. -/
theorem branching_log_depth (branching ratio constant tolerance : ℝ)
    (hb : 0 < branching) (hC : 0 < constant) (he : 0 < tolerance) :
    branching ^ Real.logb ratio (tolerance / constant) =
      (constant / tolerance) ^ branchingExponent branching ratio := by
  rw [Real.rpow_def_of_pos hb, Real.rpow_def_of_pos (div_pos hC he)]
  congr 1
  simp only [branchingExponent, Real.logb, Real.log_div (ne_of_gt hC) (ne_of_gt he),
    Real.log_div (ne_of_gt he) (ne_of_gt hC), div_neg]
  ring

/-- Rounding the tolerance depth to an integer costs at most one branching
factor. The hypothesis tolerance <= constant excludes an already-coarse root. -/
theorem branching_pow_geometricDepth_le (branching ratio constant tolerance : ℝ)
    (hb : 1 ≤ branching) (hr0 : 0 < ratio) (hr1 : ratio < 1)
    (hC : 0 < constant) (he : 0 < tolerance) (heC : tolerance ≤ constant) :
    branching ^ geometricDepth constant ratio tolerance ≤
      branching * (constant / tolerance) ^ branchingExponent branching ratio := by
  have ht : 0 ≤ Real.logb ratio (tolerance / constant) :=
    Real.logb_nonneg_of_base_lt_one hr0 hr1 (div_pos he hC) ((div_le_one hC).mpr heC)
  have hpow := Real.rpow_le_rpow_of_exponent_le hb (Nat.ceil_lt_add_one ht).le
  simpa only [geometricDepth, Real.rpow_natCast,
    Real.rpow_add (zero_lt_one.trans_le hb), Real.rpow_one,
    branching_log_depth branching ratio constant tolerance (zero_lt_one.trans_le hb) hC he,
    mul_comm] using hpow

/-- A fully quantified worst-case inspection/capacity budget at tolerance
epsilon. The exponent is log(branching)/log(1/ratio), without asserting an
optimal covering number or a fractal dimension. -/
theorem treeWork_geometricDepth_lt (branching : ℕ) (hb : 2 ≤ branching)
    (ratio constant tolerance : ℝ) (hr0 : 0 < ratio) (hr1 : ratio < 1)
    (hC : 0 < constant) (he : 0 < tolerance) (heC : tolerance ≤ constant) :
    (treeWork branching (geometricDepth constant ratio tolerance) : ℝ) <
      2 * branching * (constant / tolerance) ^ branchingExponent branching ratio := by
  have htree : (treeWork branching (geometricDepth constant ratio tolerance) : ℝ) + 1 ≤
      2 * (branching : ℝ) ^ geometricDepth constant ratio tolerance := by
    exact_mod_cast treeWork_le_twice_power branching (geometricDepth constant ratio tolerance) hb
  have hpow := branching_pow_geometricDepth_le (branching : ℝ) ratio constant tolerance
    (by exact_mod_cast Nat.le_trans (by decide : 1 ≤ 2) hb) hr0 hr1 hC he heC
  nlinarith

end FractalSync.RecursiveLOD
