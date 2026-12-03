import FractalSync.PseudoKleinianEndpoint
import Mathlib.Tactic.FinCases
import Mathlib.Algebra.BigOperators.Field

/-!
# Coordinatewise folds and exact regular fixed-point equations

The open branches below exclude fold seams. `invertedStep` is the exact
inversion formula on a chosen fold branch, without the renderer's numerical
floor or bailout. Its connection to the scalar equation is proved here.
-/

namespace FractalSync.PseudoKleinianBranch

inductive AxisBranch
  | negative
  | middle
  | positive
  deriving DecidableEq

def slope : AxisBranch → ℝ
  | .negative => -1
  | .middle => 1
  | .positive => -1

def shift : AxisBranch → ℝ → ℝ
  | .negative, a => -2 * a
  | .middle, _ => 0
  | .positive, a => 2 * a

noncomputable def folded (b : AxisBranch) (a x : ℝ) : ℝ := slope b * x + shift b a

noncomputable def coordinate (b : AxisBranch) (a C k : ℝ) : ℝ :=
  (k * shift b a + C) / (1 - k * slope b)

def InAxisBranch : AxisBranch → ℝ → ℝ → Prop
  | .negative, a, x => x < -a
  | .middle, a, x => |x| < a
  | .positive, a, x => a < x

noncomputable def axisThreshold : AxisBranch → ℝ → ℝ → ℝ
  | .negative, a, C => 1 + C / a
  | .middle, a, C => 1 + |C| / a
  | .positive, a, C => 1 - C / a

noncomputable def axisA : AxisBranch → ℝ → ℝ
  | .negative, _ => 0
  | .middle, C => C ^ 2
  | .positive, _ => 0

noncomputable def axisB : AxisBranch → ℝ → ℝ → ℝ
  | .negative, a, C => (-2 * a - C) ^ 2
  | .middle, _, _ => 0
  | .positive, a, C => (2 * a - C) ^ 2

theorem coordinate_mem_iff (b : AxisBranch) {a C k : ℝ} (ha : 0 < a) (hk : 1 < k) :
    InAxisBranch b a (coordinate b a C k) ↔ axisThreshold b a C < k := by
  cases b
  case negative =>
    simp only [InAxisBranch, coordinate, slope, shift, mul_neg_one, sub_neg_eq_add,
      axisThreshold]
    rw [div_lt_iff₀ (show 0 < 1 + k by linarith)]
    conv_rhs => rw [← lt_sub_iff_add_lt', div_lt_iff₀ ha]
    constructor <;> intro h <;> nlinarith
  case positive =>
    simp only [InAxisBranch, coordinate, slope, shift, mul_neg_one, sub_neg_eq_add,
      axisThreshold]
    rw [lt_div_iff₀ (show 0 < 1 + k by linarith)]
    conv_rhs => rw [sub_lt_iff_lt_add', ← sub_lt_iff_lt_add, lt_div_iff₀ ha]
    constructor <;> intro h <;> nlinarith
  case middle =>
    simp only [InAxisBranch, coordinate, slope, shift, mul_zero, zero_add, mul_one,
      axisThreshold, abs_div, abs_of_neg (sub_neg.mpr hk), neg_sub]
    rw [div_lt_iff₀ (sub_pos.mpr hk), ← lt_sub_iff_add_lt', div_lt_iff₀ ha]
    rw [mul_comm a]

theorem coordinate_denominator_ne (b : AxisBranch) {k : ℝ} (hk : 1 < k) :
    1 - k * slope b ≠ 0 := by
  cases b <;> simp only [slope] <;> linarith

theorem coordinate_fixed (b : AxisBranch) (a C k : ℝ) (hk : 1 < k) :
    k * folded b a (coordinate b a C k) + C = coordinate b a C k := by
  unfold folded coordinate
  field_simp [coordinate_denominator_ne b hk]
  ring

theorem fixed_iff_coordinate (b : AxisBranch) (a C k x : ℝ) (hk : 1 < k) :
    k * folded b a x + C = x ↔ x = coordinate b a C k := by
  rw [coordinate, eq_div_iff (coordinate_denominator_ne b hk)]
  unfold folded
  constructor <;> intro h <;> linear_combination -h

theorem folded_coordinate_sq (b : AxisBranch) (a C k : ℝ) (hk : 1 < k) :
    folded b a (coordinate b a C k) ^ 2 =
      axisA b C / (k - 1) ^ 2 + axisB b a C / (k + 1) ^ 2 := by
  have hm : k - 1 ≠ 0 := ne_of_gt (sub_pos.mpr hk)
  have hp : k + 1 ≠ 0 := ne_of_gt (by linarith)
  cases b <;> simp only [folded, coordinate, slope, shift, axisA, axisB,
    mul_zero, zero_add, mul_one, zero_div, add_zero, mul_neg_one, sub_neg_eq_add]
  all_goals field_simp [hm, hp, show 1 + k ≠ 0 by linarith, show 1 - k ≠ 0 by linarith]
  all_goals ring

noncomputable def coefficientA (s : Fin 3 → AxisBranch) (C : Fin 3 → ℝ) : ℝ :=
  ∑ i, axisA (s i) (C i)

noncomputable def coefficientB (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ) : ℝ :=
  ∑ i, axisB (s i) (a i) (C i)

noncomputable def candidate (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ) (k : ℝ) :
    Fin 3 → ℝ := fun i => coordinate (s i) (a i) (C i) k

noncomputable def radiusSq (s : Fin 3 → AxisBranch) (a x : Fin 3 → ℝ) : ℝ :=
  ∑ i, folded (s i) (a i) (x i) ^ 2

noncomputable def branchThreshold (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ) : ℝ :=
  max 1 (max (axisThreshold (s 0) (a 0) (C 0))
    (max (axisThreshold (s 1) (a 1) (C 1)) (axisThreshold (s 2) (a 2) (C 2))))

def InBranch (s : Fin 3 → AxisBranch) (a x : Fin 3 → ℝ) : Prop :=
  ∀ i, InAxisBranch (s i) (a i) (x i)

noncomputable def invertedStep (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ)
    (K : ℝ) (x : Fin 3 → ℝ) : Fin 3 → ℝ :=
  fun i => K / radiusSq s a x * folded (s i) (a i) (x i) + C i

/-- Exact open inverted branch, with positive radius and inversion factor >1. -/
def RegularFixed (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ)
    (K : ℝ) (x : Fin 3 → ℝ) : Prop :=
  InBranch s a x ∧ 0 < radiusSq s a x ∧ radiusSq s a x < K ∧ invertedStep s a C K x = x

theorem candidate_radius (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ)
    {k : ℝ} (hk : 1 < k) :
    k * radiusSq s a (candidate s a C k) = H (coefficientA s C) (coefficientB s a C) k := by
  simp only [radiusSq, candidate, folded_coordinate_sq _ _ _ _ hk, Finset.sum_add_distrib,
    ← Finset.sum_div, coefficientA, coefficientB, H]
  ring

theorem branchThreshold_lt_iff (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ) (k : ℝ) :
    branchThreshold s a C < k ↔ 1 < k ∧ ∀ i, axisThreshold (s i) (a i) (C i) < k := by
  simp [branchThreshold, Fin.forall_fin_succ]

theorem branchThreshold_le_iff (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ) (k : ℝ) :
    branchThreshold s a C ≤ k ↔ 1 ≤ k ∧ ∀ i, axisThreshold (s i) (a i) (C i) ≤ k := by
  simp [branchThreshold, Fin.forall_fin_succ]

theorem candidate_mem_iff (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ)
    (ha : ∀ i, 0 < a i) {k : ℝ} (hk : 1 < k) :
    InBranch s a (candidate s a C k) ↔ branchThreshold s a C < k := by
  simp only [InBranch, candidate, coordinate_mem_iff _ (ha _) hk, branchThreshold_lt_iff,
    hk, true_and]

theorem one_le_branchThreshold (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ) :
    1 ≤ branchThreshold s a C := le_max_left _ _

theorem coefficientA_nonneg (s : Fin 3 → AxisBranch) (C : Fin 3 → ℝ) :
    0 ≤ coefficientA s C := by
  apply Finset.sum_nonneg
  intro i _
  cases s i <;> simp only [axisA] <;> positivity

theorem coefficientB_nonneg (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ) :
    0 ≤ coefficientB s a C := by
  apply Finset.sum_nonneg
  intro i _
  cases s i <;> simp only [axisB] <;> positivity

/-- Exact correspondence between a regular inverted fixed point and an admissible
scalar root. This includes every choice of the three fold states. -/
theorem regularFixed_iff_scale (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ)
    (ha : ∀ i, 0 < a i) (K : ℝ) (hK : 0 < K) (x : Fin 3 → ℝ) :
    RegularFixed s a C K x ↔ ∃ k : ℝ, branchThreshold s a C < k ∧
      H (coefficientA s C) (coefficientB s a C) k = K ∧ x = candidate s a C k := by
  constructor
  · rintro ⟨hmem, hr0, hrK, hstep⟩
    let k := K / radiusSq s a x
    have hk : 1 < k := (one_lt_div hr0).mpr hrK
    have hx : x = candidate s a C k := by
      funext i
      exact (fixed_iff_coordinate (s i) (a i) (C i) k (x i) hk).mp (congrFun hstep i)
    refine ⟨k, (candidate_mem_iff s a C ha hk).mp (hx ▸ hmem), ?_, hx⟩
    rw [← candidate_radius s a C hk, ← hx]
    exact div_mul_cancel₀ K hr0.ne'
  · rintro ⟨k, hbound, hH, rfl⟩
    have hk : 1 < k := (one_le_branchThreshold s a C).trans_lt hbound
    have hproduct : k * radiusSq s a (candidate s a C k) = K :=
      (candidate_radius s a C hk).trans hH
    have hr0 : 0 < radiusSq s a (candidate s a C k) :=
      (mul_pos_iff_of_pos_left (show 0 < k by linarith)).mp (hproduct.symm ▸ hK)
    have hinv : K / radiusSq s a (candidate s a C k) = k :=
      (div_eq_iff hr0.ne').mpr hproduct.symm
    refine ⟨(candidate_mem_iff s a C ha hk).mpr hbound, hr0, ?_, ?_⟩
    · nlinarith
    · funext i
      simpa only [invertedStep, hinv, candidate] using coordinate_fixed (s i) (a i) (C i) k hk

/-- On a strict branch, the affine fold is literally the clamp-based formula. -/
theorem folded_eq_clamp (b : AxisBranch) {a x : ℝ} (ha : 0 < a)
    (hx : InAxisBranch b a x) :
    folded b a x = 2 * min a (max (-a) x) - x := by
  cases b
  case negative =>
    rw [max_eq_left (show x ≤ -a from hx.le), min_eq_right (by linarith : -a ≤ a)]
    simp only [folded, slope, shift]
    ring
  case middle =>
    rw [max_eq_right (abs_lt.mp hx).1.le, min_eq_right (abs_lt.mp hx).2.le]
    simp only [folded, slope, shift, one_mul, add_zero]
    ring
  case positive =>
    have hax : a < x := hx
    rw [max_eq_right (by linarith : -a ≤ x), min_eq_left hax.le]
    simp only [folded, slope, shift]
    ring

/-- The abstract divergent endpoint A>0,L=1 cannot occur for a genuine fold
threshold with positive widths. -/
theorem coefficientA_zero_of_threshold_one (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ)
    (ha : ∀ i, 0 < a i) (hL : branchThreshold s a C = 1) : coefficientA s C = 0 := by
  have haxes := ((branchThreshold_le_iff s a C 1).mp hL.le).2
  apply Finset.sum_eq_zero
  intro i _
  cases hi : s i
  case negative => rfl
  case positive => rfl
  case middle =>
    have hbound : 1 + |C i| / a i ≤ 1 := by simpa only [hi, axisThreshold] using haxes i
    have hdiv : |C i| / a i ≤ 0 := by linarith
    have habs : |C i| ≤ 0 := by simpa only [zero_mul] using (div_le_iff₀ (ha i)).mp hdiv
    simp only [axisA, abs_nonpos_iff.mp habs, zero_pow (by decide : 2 ≠ 0)]

theorem exists_regularFixed_iff_scale (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ)
    (ha : ∀ i, 0 < a i) (K : ℝ) (hK : 0 < K) :
    (∃ x, RegularFixed s a C K x) ↔
      ∃ k : ℝ, branchThreshold s a C < k ∧ H (coefficientA s C) (coefficientB s a C) k = K := by
  constructor
  · rintro ⟨x, hx⟩
    obtain ⟨k, hk, heq, _⟩ := (regularFixed_iff_scale s a C ha K hK x).mp hx
    exact ⟨k, hk, heq⟩
  · rintro ⟨k, hk, heq⟩
    exact ⟨candidate s a C k, (regularFixed_iff_scale s a C ha K hK _).mpr ⟨k, hk, heq, rfl⟩⟩

theorem existsUnique_regularFixed_iff_scale (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ)
    (ha : ∀ i, 0 < a i) (K : ℝ) (hK : 0 < K) :
    (∃! x, RegularFixed s a C K x) ↔
      ∃! k : ℝ, branchThreshold s a C < k ∧
        H (coefficientA s C) (coefficientB s a C) k = K := by
  constructor
  · rintro ⟨x, hx, _⟩
    obtain ⟨k, hk, heq, _⟩ := (regularFixed_iff_scale s a C ha K hK x).mp hx
    exact ⟨k, ⟨hk, heq⟩, fun j hj => scale_unique_of_positive_size
      (coefficientA_nonneg s C) (coefficientB_nonneg s a C) hK
      ((one_le_branchThreshold s a C).trans_lt hj.1)
      ((one_le_branchThreshold s a C).trans_lt hk) hj.2 heq⟩
  · rintro ⟨k, hk, huniq⟩
    refine ⟨candidate s a C k, (regularFixed_iff_scale s a C ha K hK _).mpr
      ⟨k, hk.1, hk.2, rfl⟩, ?_⟩
    intro x hx
    obtain ⟨j, hj, heq, hxj⟩ := (regularFixed_iff_scale s a C ha K hK x).mp hx
    exact hxj.trans (congrArg (candidate s a C) (huniq j ⟨hj, heq⟩))

/-- Complete regular inverted fixed-branch criterion for positive widths and
positive inversion size. It includes the degenerate A=B=0 case and the finite
L=1 endpoint, so no nondegeneracy assumption is left implicit. -/
theorem existsUnique_regularFixed_iff_threshold (s : Fin 3 → AxisBranch)
    (a C : Fin 3 → ℝ) (ha : ∀ i, 0 < a i) (K : ℝ) (hK : 0 < K) :
    (∃! x, RegularFixed s a C K x) ↔
      (branchThreshold s a C = 1 ∧ K < coefficientB s a C / 4) ∨
      (1 < branchThreshold s a C ∧
        K < H (coefficientA s C) (coefficientB s a C) (branchThreshold s a C)) := by
  rw [existsUnique_regularFixed_iff_scale s a C ha K hK]
  rcases lt_or_eq_of_le (one_le_branchThreshold s a C) with hL | hL
  · simpa only [ne_of_gt hL, false_and, false_or, hL, true_and] using
      existsUnique_scale_iff_nonneg (coefficientA_nonneg s C) (coefficientB_nonneg s a C) hK hL
  · have hA0 := coefficientA_zero_of_threshold_one s a C ha hL.symm
    simpa only [hL.symm, hA0, lt_self_iff_false, false_and, true_and, or_false] using
      existsUnique_scale_zero_A_iff (coefficientB_nonneg s a C) hK

theorem regularFixed_unique (s : Fin 3 → AxisBranch) (a C : Fin 3 → ℝ)
    (ha : ∀ i, 0 < a i) (K : ℝ) (hK : 0 < K) {x y : Fin 3 → ℝ}
    (hx : RegularFixed s a C K x) (hy : RegularFixed s a C K y) : x = y := by
  obtain ⟨u, hu, hHu, hxu⟩ := (regularFixed_iff_scale s a C ha K hK x).mp hx
  obtain ⟨v, hv, hHv, hyv⟩ := (regularFixed_iff_scale s a C ha K hK y).mp hy
  have huv : u = v := scale_unique_of_positive_size (coefficientA_nonneg s C)
    (coefficientB_nonneg s a C) hK ((one_le_branchThreshold s a C).trans_lt hu)
    ((one_le_branchThreshold s a C).trans_lt hv) hHu hHv
  exact hxu.trans ((congrArg (candidate s a C) huv).trans hyv.symm)

/-- The same criterion classifies existence itself, so failure means no regular
inverted fixed point, rather than a failure of uniqueness. -/
theorem exists_regularFixed_iff_threshold (s : Fin 3 → AxisBranch)
    (a C : Fin 3 → ℝ) (ha : ∀ i, 0 < a i) (K : ℝ) (hK : 0 < K) :
    (∃ x, RegularFixed s a C K x) ↔
      (branchThreshold s a C = 1 ∧ K < coefficientB s a C / 4) ∨
      (1 < branchThreshold s a C ∧
        K < H (coefficientA s C) (coefficientB s a C) (branchThreshold s a C)) := by
  constructor
  · rintro ⟨x, hx⟩
    exact (existsUnique_regularFixed_iff_threshold s a C ha K hK).mp
      ⟨x, hx, fun y hy => regularFixed_unique s a C ha K hK hy hx⟩
  · exact fun h => ((existsUnique_regularFixed_iff_threshold s a C ha K hK).mpr h).exists

end FractalSync.PseudoKleinianBranch
