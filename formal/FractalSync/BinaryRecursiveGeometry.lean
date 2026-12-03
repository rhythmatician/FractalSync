import Mathlib.Analysis.RCLike.Basic
import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-!
# Binary spiral/axial recursive geometry

The candidate in issue #283 has address points
`(sum epsilon_n * zeta^n, sum epsilon_n * r^n)` in `Complex × Real`.
This module concerns that exact series-defined family. First-level overlap is
distinct from connectedness and from traversability of thickened geometry.
-/

open Set Filter
open scoped Topology

namespace FractalSync.RecursiveArchitecture

inductive TernaryDigit
  | minus | zero | plus
  deriving DecidableEq

def signedDigit (K : Type*) [One K] [Neg K] (b : Bool) : K :=
  if b then 1 else -1

def ternaryDigit (K : Type*) [Zero K] [One K] [Neg K] : TernaryDigit → K
  | .minus => -1
  | .zero => 0
  | .plus => 1

def differenceDigit : Bool → Bool → TernaryDigit
  | true, false => .plus
  | false, true => .minus
  | _, _ => .zero

def leftSign : TernaryDigit → Bool
  | .minus => false
  | _ => true

def rightSign : TernaryDigit → Bool
  | .plus => false
  | _ => true

noncomputable def signedSeries {K : Type*} [RCLike K] (z : K) (a : ℕ → Bool) : K :=
  ∑' n, signedDigit K (a n) * z ^ n

noncomputable def ternarySeries {K : Type*} [RCLike K]
    (z : K) (a : ℕ → TernaryDigit) : K :=
  ∑' n, ternaryDigit K (a n) * z ^ n

noncomputable def binaryAddressPoint (r : ℝ) (zeta : ℂ) (a : ℕ → Bool) : ℂ × ℝ :=
  (signedSeries zeta a, signedSeries r a)

/-- A first-level piece consists of addresses with the indicated first sign. -/
def binaryPiece (r : ℝ) (zeta : ℂ) (first : Bool) : Set (ℂ × ℝ) :=
  binaryAddressPoint r zeta '' {a | a 0 = first}

theorem norm_signedDigit {K : Type*} [RCLike K] (b : Bool) :
    ‖signedDigit K b‖ = 1 := by
  cases b <;> simp [signedDigit]

theorem norm_ternaryDigit_le {K : Type*} [RCLike K] (d : TernaryDigit) :
    ‖ternaryDigit K d‖ ≤ 1 := by
  cases d <;> simp [ternaryDigit]

theorem summable_signedSeries {K : Type*} [RCLike K]
    (z : K) (hz : ‖z‖ < 1) (a : ℕ → Bool) :
    Summable (fun n => signedDigit K (a n) * z ^ n) := by
  exact (summable_geometric_of_lt_one (norm_nonneg z) hz).of_norm_bounded
    (fun n => by simp only [norm_mul, norm_signedDigit, norm_pow, one_mul, le_refl])

/-- Every typed ternary series in the overlap criterion is genuinely
convergent throughout the open unit disk. -/
theorem summable_ternarySeries {K : Type*} [RCLike K]
    (z : K) (hz : ‖z‖ < 1) (a : ℕ → TernaryDigit) :
    Summable (fun n => ternaryDigit K (a n) * z ^ n) := by
  exact (summable_geometric_of_lt_one (norm_nonneg z) hz).of_norm_bounded
    (fun n => by simpa only [norm_mul, norm_pow, one_mul] using
      (mul_le_mul_of_nonneg_right (norm_ternaryDigit_le (K := K) (a n))
        (pow_nonneg (norm_nonneg z) n)))

/-- Geometric enclosure for the actual convergent address series. -/
theorem norm_signedSeries_le {K : Type*} [RCLike K]
    (z : K) (hz : ‖z‖ < 1) (a : ℕ → Bool) :
    ‖signedSeries z a‖ ≤ (1 - ‖z‖)⁻¹ := by
  exact tsum_of_norm_bounded (hasSum_geometric_of_lt_one (norm_nonneg z) hz)
    (fun n => by simp only [norm_mul, norm_signedDigit, norm_pow, one_mul, le_refl])

/-- The series exactly realizes the affine recursive generator `x ↦ ±1 + z*x`. -/
theorem signedSeries_head_tail {K : Type*} [RCLike K]
    (z : K) (hz : ‖z‖ < 1) (a : ℕ → Bool) :
    signedSeries z a = signedDigit K (a 0) +
      z * signedSeries z (fun n => a (n + 1)) := by
  calc
    signedSeries z a = signedDigit K (a 0) +
        ∑' n, (signedDigit K (a (n + 1)) * z ^ n) * z := by
      simpa only [signedSeries, pow_zero, mul_one, pow_succ, mul_assoc] using
        (summable_signedSeries z hz a).tsum_eq_zero_add
    _ = _ := by rw [tsum_mul_right, mul_comm]; rfl

theorem signedDigit_sub {K : Type*} [RCLike K] (a b : Bool) :
    signedDigit K a - signedDigit K b = 2 * ternaryDigit K (differenceDigit a b) := by
  cases a <;> cases b <;> norm_num [signedDigit, ternaryDigit, differenceDigit]

theorem signedSeries_sub {K : Type*} [RCLike K]
    (z : K) (hz : ‖z‖ < 1) (a b : ℕ → Bool) :
    signedSeries z a - signedSeries z b =
      2 * ternarySeries z (fun n => differenceDigit (a n) (b n)) := by
  simpa only [signedSeries, ternarySeries, ← sub_mul, signedDigit_sub, mul_assoc,
    tsum_mul_left] using ((summable_signedSeries z hz a).tsum_sub
      (summable_signedSeries z hz b)).symm

theorem signedSeries_eq_iff_difference_root {K : Type*} [RCLike K]
    (z : K) (hz : ‖z‖ < 1) (a b : ℕ → Bool) :
    signedSeries z a = signedSeries z b ↔
      ternarySeries z (fun n => differenceDigit (a n) (b n)) = 0 := by
  rw [← sub_eq_zero, signedSeries_sub z hz a b]
  simp

theorem differenceDigit_signs (d : TernaryDigit) :
    differenceDigit (leftSign d) (rightSign d) = d := by
  cases d <;> rfl

/-- Exact common-root criterion for first-level overlap. The same coefficient
sequence, with constant coefficient one, must vanish at both the axial and
planar parameters. It is insufficient to find unrelated roots separately. -/
theorem binary_overlap_iff_common_ternary_root (r : ℝ) (zeta : ℂ)
    (hr : |r| < 1) (hzeta : ‖zeta‖ < 1) :
    (binaryPiece r zeta true ∩ binaryPiece r zeta false).Nonempty ↔
      ∃ a : ℕ → TernaryDigit, a 0 = .plus ∧
        ternarySeries r a = 0 ∧ ternarySeries zeta a = 0 := by
  constructor
  · rintro ⟨x, ⟨a, ha, hax⟩, ⟨b, hb, hbx⟩⟩
    refine ⟨fun n => differenceDigit (a n) (b n),
      by simp only [show a 0 = true from ha, show b 0 = false from hb, differenceDigit], ?_, ?_⟩
    · exact (signedSeries_eq_iff_difference_root r (by simpa only [Real.norm_eq_abs] using hr)
        a b).mp (congrArg Prod.snd (hax.trans hbx.symm))
    · exact (signedSeries_eq_iff_difference_root zeta hzeta a b).mp
        (congrArg Prod.fst (hax.trans hbx.symm))
  · rintro ⟨a, ha, har, haz⟩
    refine ⟨binaryAddressPoint r zeta (fun n => leftSign (a n)),
      ⟨fun n => leftSign (a n), by simp only [Set.mem_setOf_eq, ha, leftSign], rfl⟩,
      fun n => rightSign (a n), by simp only [Set.mem_setOf_eq, ha, rightSign], ?_⟩
    symm
    apply Prod.ext
    · exact (signedSeries_eq_iff_difference_root zeta hzeta _ _).mpr
        (by simpa only [differenceDigit_signs] using haz)
    · exact (signedSeries_eq_iff_difference_root r
        (by simpa only [Real.norm_eq_abs] using hr) _ _).mpr
        (by simpa only [differenceDigit_signs] using har)

/-- Guaranteed axial gap between the two first-level pieces. It becomes
positive exactly below scale ratio one half. -/
noncomputable def binaryAxialGap (r : ℝ) : ℝ := 2 - 2 * r / (1 - r)

theorem binaryAxialGap_eq (r : ℝ) (hr : r < 1) :
    binaryAxialGap r = 2 * (1 - 2 * r) / (1 - r) := by
  unfold binaryAxialGap
  field_simp [ne_of_gt (sub_pos.mpr hr)]
  ring

theorem binaryAxialGap_pos_iff (r : ℝ) (hr : r < 1) :
    0 < binaryAxialGap r ↔ r < 1 / 2 := by
  rw [binaryAxialGap_eq r hr, div_pos_iff_of_pos_right (sub_pos.mpr hr)]
  constructor <;> intro h
  all_goals linarith

theorem signedSeries_first_sign_gap (r : ℝ) (hr₀ : 0 ≤ r) (hr : r < 1)
    (a b : ℕ → Bool) (ha : a 0 = true) (hb : b 0 = false) :
    binaryAxialGap r ≤ signedSeries r a - signedSeries r b := by
  have hnorm : ‖r‖ < 1 := by simpa only [Real.norm_eq_abs, abs_of_nonneg hr₀] using hr
  have habound : |signedSeries r (fun n => a (n + 1))| ≤ (1 - r)⁻¹ := by
    simpa only [Real.norm_eq_abs, abs_of_nonneg hr₀] using
      norm_signedSeries_le r hnorm (fun n => a (n + 1))
  have hbbound : |signedSeries r (fun n => b (n + 1))| ≤ (1 - r)⁻¹ := by
    simpa only [Real.norm_eq_abs, abs_of_nonneg hr₀] using
      norm_signedSeries_le r hnorm (fun n => b (n + 1))
  rw [signedSeries_head_tail r hnorm a, signedSeries_head_tail r hnorm b, ha, hb]
  simp only [binaryAxialGap, signedDigit, Bool.false_eq_true, ↓reduceIte, div_eq_mul_inv]
  nlinarith [mul_le_mul_of_nonneg_left (abs_le.mp habound).1 hr₀,
    mul_le_mul_of_nonneg_left (abs_le.mp hbbound).2 hr₀]

/-- Every point in the positive piece lies above every point in the negative
piece by this axial amount, independently of the planar twist. -/
theorem binaryPiece_axial_gap (r : ℝ) (zeta : ℂ) (hr₀ : 0 ≤ r) (hr : r < 1)
    {x y : ℂ × ℝ} (hx : x ∈ binaryPiece r zeta true)
    (hy : y ∈ binaryPiece r zeta false) :
    binaryAxialGap r ≤ x.2 - y.2 := by
  rcases hx with ⟨a, ha, rfl⟩
  rcases hy with ⟨b, hb, rfl⟩
  exact signedSeries_first_sign_gap r hr₀ hr a b ha hb

/-- No amount of planar twisting produces first-level overlap below one half. -/
theorem binaryPiece_disjoint_of_lt_half (r : ℝ) (zeta : ℂ)
    (hr₀ : 0 ≤ r) (hr : r < 1 / 2) :
    Disjoint (binaryPiece r zeta true) (binaryPiece r zeta false) := by
  have hr₁ : r < 1 := by linarith
  refine Set.disjoint_left.mpr (fun x hx hy => ?_)
  exact (not_le_of_gt ((binaryAxialGap_pos_iff r hr₁).mpr hr))
    (by simpa only [sub_self] using binaryPiece_axial_gap r zeta hr₀ hr₁ hx hy)

/-- Bounded axial deformation or thickening consumes the gap additively.
This statement is independent of any choice of norm on `Complex × Real`. -/
theorem binaryPiece_robust_axial_gap (r : ℝ) (zeta : ℂ) (hr₀ : 0 ≤ r) (hr : r < 1)
    {x y x' y' : ℂ × ℝ} (hx : x ∈ binaryPiece r zeta true)
    (hy : y ∈ binaryPiece r zeta false) (deltaPlus deltaMinus : ℝ)
    (hplus : |x'.2 - x.2| ≤ deltaPlus) (hminus : |y'.2 - y.2| ≤ deltaMinus) :
    binaryAxialGap r - deltaPlus - deltaMinus ≤ x'.2 - y'.2 := by
  linarith [binaryPiece_axial_gap r zeta hr₀ hr hx hy,
    (abs_le.mp hplus).1, (abs_le.mp hminus).2]

end FractalSync.RecursiveArchitecture
