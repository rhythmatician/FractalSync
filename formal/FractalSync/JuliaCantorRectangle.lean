import FractalSync.QuadraticJuliaInvariance
import FractalSync.JuliaCantorRegion
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.LinearCombination

/-!
# A certified inverse-branch rectangle for quadratic Cantor Julia sets

The parameter rectangle lies strictly inside `‖c‖ < 2`. Both square-root
inverse branches preserve a fixed closed rectangle, avoid a strip around the
real axis, and satisfy uniform spatial and parameter contraction estimates.
All constants below are exact rational bounds.
-/

namespace FractalSync.JuliaCantorRectangle

open Set
open FractalSync.QuadraticJuliaSet

noncomputable section

/-- The inverse with positive imaginary part on the certified domain. -/
def upperBranch (c z : ℂ) : ℂ := Complex.I * (c - z) ^ (1 / 2 : ℂ)

/-- `false` is the upper inverse and `true` is the lower inverse. -/
def inverseBranch (c : ℂ) (b : Bool) (z : ℂ) : ℂ :=
  if b then -upperBranch c z else upperBranch c z

theorem upperBranch_sq (c z : ℂ) : upperBranch c z ^ 2 = z - c := by
  simp [upperBranch, mul_pow, one_div]

theorem upperBranch_im_nonneg (c z : ℂ) : 0 ≤ (upperBranch c z).im := by
  simpa only [upperBranch, Complex.mul_im, Complex.I_re, Complex.I_im, zero_mul,
    one_mul, zero_add, one_div, Complex.cpow_inv_two_re]
    using Real.sqrt_nonneg ((‖c - z‖ + (c - z).re) / 2)

theorem upperBranch_im_lower {c z : ℂ} (hc : c ∈ parameterPatch)
    (hz : z ∈ inverseDomain) : (2 / 3 : ℝ) ≤ (upperBranch c z).im := by
  have hreal : (upperBranch c z).re ^ 2 - (upperBranch c z).im ^ 2 = z.re - c.re := by
    simpa only [pow_two, Complex.mul_re, Complex.sub_re]
      using congrArg Complex.re (upperBranch_sq c z)
  exact le_of_sq_le_sq
    (by nlinarith only [hreal, hc.1, (abs_le.mp hz.1).2,
      sq_nonneg (upperBranch c z).re]) (upperBranch_im_nonneg c z)

theorem root_mem_inverseDomain {c z u : ℂ} (hc : c ∈ parameterPatch)
    (hz : z ∈ inverseDomain) (hu : u ^ 2 = z - c) : u ∈ inverseDomain := by
  have hreal : u.re ^ 2 - u.im ^ 2 = z.re - c.re := by
    simpa only [pow_two, Complex.mul_re, Complex.sub_re] using congrArg Complex.re hu
  have hnorm : u.re ^ 2 + u.im ^ 2 = ‖z - c‖ := by
    simpa only [norm_pow, Complex.sq_norm, Complex.normSq_apply, ← pow_two] using congrArg norm hu
  rcases And.intro hc hz with ⟨⟨hcl, hcu, hci⟩, hzr, hzi⟩
  have hbi : (z.im - c.im) ^ 2 ≤ (15 / 8 : ℝ) ^ 2 :=
    sq_le_sq' (by linarith [(abs_le.mp hci).2, (abs_le.mp hzi).1])
      (by linarith [(abs_le.mp hci).1, (abs_le.mp hzi).2])
  have hsq : ‖z - c‖ ^ 2 = (z.re - c.re) ^ 2 + (z.im - c.im) ^ 2 := by
    simpa only [Complex.normSq_apply, Complex.sub_re, Complex.sub_im, ← pow_two]
      using Complex.sq_norm (z - c)
  have hnr : ‖z - c‖ ≤ c.re - z.re + 2 :=
    le_of_sq_le_sq (by nlinarith only [hbi, hsq, hcl, (abs_le.mp hzr).2])
      (by linarith [(abs_le.mp hzr).2])
  have hni : ‖z - c‖ ≤ 49 / 8 - (c.re - z.re) :=
    le_of_sq_le_sq (by nlinarith only [hbi, hsq, hcu, (abs_le.mp hzr).1])
      (by linarith [(abs_le.mp hzr).1])
  exact ⟨abs_le_of_sq_le_sq (by nlinarith only [hreal, hnorm, hnr]) (by norm_num),
    abs_le_of_sq_le_sq (by nlinarith only [hreal, hnorm, hni]) (by norm_num)⟩

theorem upperBranch_mem_inverseDomain {c z : ℂ} (hc : c ∈ parameterPatch)
    (hz : z ∈ inverseDomain) : upperBranch c z ∈ inverseDomain := by
  exact root_mem_inverseDomain hc hz (upperBranch_sq c z)

theorem upperBranch_joint_bound {c d z w : ℂ}
    (hc : c ∈ parameterPatch) (hd : d ∈ parameterPatch)
    (hz : z ∈ inverseDomain) (hw : w ∈ inverseDomain) :
    ‖upperBranch c z - upperBranch d w‖ ≤
      (3 / 4 : ℝ) * (‖z - w‖ + ‖c - d‖) := by
  have hprod : (upperBranch c z - upperBranch d w) *
      (upperBranch c z + upperBranch d w) = (z - w) - (c - d) := by
    linear_combination upperBranch_sq c z - upperBranch_sq d w
  have hnorm : ‖upperBranch c z - upperBranch d w‖ *
      ‖upperBranch c z + upperBranch d w‖ ≤ ‖z - w‖ + ‖c - d‖ := by
    simpa only [← norm_mul, hprod] using norm_sub_le (z - w) (c - d)
  have hsum : (4 / 3 : ℝ) ≤ ‖upperBranch c z + upperBranch d w‖ := by
    linarith [upperBranch_im_lower hc hz, upperBranch_im_lower hd hw,
      show (upperBranch c z).im + (upperBranch d w).im ≤
          ‖upperBranch c z + upperBranch d w‖ from
        Complex.im_le_norm (upperBranch c z + upperBranch d w)]
  nlinarith [mul_nonneg (norm_nonneg (upperBranch c z - upperBranch d w))
    (sub_nonneg.mpr hsum)]

theorem quadratic_inverseBranch (c : ℂ) (b : Bool) (z : ℂ) :
    quadratic c (inverseBranch c b z) = z := by
  cases b <;> simp [inverseBranch, quadratic, upperBranch_sq]

theorem inverseBranch_mem_inverseDomain {c z : ℂ} (hc : c ∈ parameterPatch)
    (b : Bool) (hz : z ∈ inverseDomain) : inverseBranch c b z ∈ inverseDomain := by
  cases b <;> simpa [inverseBranch, inverseDomain] using upperBranch_mem_inverseDomain hc hz

theorem inverseBranch_im_abs_lower {c z : ℂ} (hc : c ∈ parameterPatch)
    (b : Bool) (hz : z ∈ inverseDomain) :
    (2 / 3 : ℝ) ≤ |(inverseBranch c b z).im| := by
  cases b <;> simpa [inverseBranch, abs_of_nonneg (upperBranch_im_nonneg c z)]
    using upperBranch_im_lower hc hz

theorem inverseBranch_joint_bound {c d z w : ℂ}
    (hc : c ∈ parameterPatch) (hd : d ∈ parameterPatch)
    (b : Bool) (hz : z ∈ inverseDomain) (hw : w ∈ inverseDomain) :
    dist (inverseBranch c b z) (inverseBranch d b w) ≤
      (3 / 4 : ℝ) * (dist z w + dist c d) := by
  cases b <;> simpa [inverseBranch, dist_eq_norm, neg_add_eq_sub, norm_sub_rev]
    using upperBranch_joint_bound hc hd hz hw

theorem exists_inverseBranch (c w : ℂ) :
    ∃ b : Bool, inverseBranch c b (quadratic c w) = w := by
  have hs : upperBranch c (quadratic c w) ^ 2 = w ^ 2 := by
    simpa only [quadratic, add_sub_cancel_right] using upperBranch_sq c (quadratic c w)
  rcases sq_eq_sq_iff_eq_or_eq_neg.mp hs with h | h
  case inr => exact ⟨true, by simp [inverseBranch, h]⟩
  case inl => exact ⟨false, by simp [inverseBranch, h]⟩

/-- The upper and lower images stay disjoint, even across the parameter patch. -/
theorem inverseBranch_label_eq {c d z w : ℂ}
    (hc : c ∈ parameterPatch) (hd : d ∈ parameterPatch)
    (hz : z ∈ inverseDomain) (hw : w ∈ inverseDomain) {b e : Bool}
    (h : inverseBranch c b z = inverseBranch d e w) : b = e := by
  have hi := congrArg Complex.im h
  cases b <;> cases e <;> try rfl
  all_goals simp only [inverseBranch, Bool.false_eq_true, ↓reduceIte, Complex.neg_im] at hi
  all_goals linarith only [hi, upperBranch_im_lower hc hz, upperBranch_im_lower hd hw]

theorem inverseBranch_label_injective {c z : ℂ} (hc : c ∈ parameterPatch)
    (hz : z ∈ inverseDomain) : Function.Injective (fun b : Bool => inverseBranch c b z) := by
  exact fun _ _ h => inverseBranch_label_eq hc hc hz hz h

end

end FractalSync.JuliaCantorRectangle
