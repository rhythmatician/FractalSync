import FractalSync.PseudoKleinianBranch
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.ContDiff.Operations
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.ContDiff
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Convert

/-!
# Regular pseudo-Kleinian return coordinates

On a marked single-axis reflection branch, let `m = 2 * s * a` be the
reflected-axis translation and let `ρ > 0` be the fixed transverse Julia
constant's norm. The rational angle coordinate is `r = cot (θ / 2)`.
Its continuous forward angle is `π - 2 * arctan r`, so the inverse return
has signed angle `2 * arctan r - π`; no cut is introduced at a half turn.

The results below concern exact real arithmetic on `k > 1`. Fold
admissibility is a separate restriction. They do not identify a visible
feature, certify the finite shader's shell, or verify floating-point code.
-/

namespace FractalSync.PseudoKleinianChart

open scoped Topology ContDiff

noncomputable section

def axisCoefficient (ρ k : ℝ) : ℝ := (k + 1) * ρ / (k - 1)

def sizeCoefficient (ρ k : ℝ) : ℝ := k * ρ ^ 2 / (k - 1) ^ 2

def parameterX (m ρ k r : ℝ) : ℝ := m - axisCoefficient ρ k * r

def parameterSize (ρ k r : ℝ) : ℝ :=
  sizeCoefficient ρ k * (1 + r ^ 2)

def parameterMap (m ρ : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  (parameterX m ρ p.1 p.2, parameterSize ρ p.1 p.2)

def ratioFromParameter (m ρ k x : ℝ) : ℝ :=
  (m - x) * (k - 1) / ((k + 1) * ρ)

def inverseLogScale (k : ℝ) : ℝ := -Real.log k

def inverseAngle (r : ℝ) : ℝ := 2 * Real.arctan r - Real.pi

def effectMap (p : ℝ × ℝ) : ℝ × ℝ :=
  (inverseLogScale p.1, inverseAngle p.2)

def linearMap2 (a b c d : ℝ) : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ) :=
  (a • ContinuousLinearMap.fst ℝ ℝ ℝ + b • ContinuousLinearMap.snd ℝ ℝ ℝ).prod
    (c • ContinuousLinearMap.fst ℝ ℝ ℝ + d • ContinuousLinearMap.snd ℝ ℝ ℝ)

def parameterDifferential (ρ k r : ℝ) : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ) :=
  linearMap2 (2 * ρ * r / (k - 1) ^ 2) (-axisCoefficient ρ k)
    (-(ρ ^ 2 * (1 + r ^ 2) * (k + 1)) / (k - 1) ^ 3)
    (2 * sizeCoefficient ρ k * r)

theorem hasDerivAt_axisCoefficient (ρ k : ℝ) (hk : k - 1 ≠ 0) :
    HasDerivAt (axisCoefficient ρ) (-2 * ρ / (k - 1) ^ 2) k := by
  convert (((hasDerivAt_id k).add_const 1).mul_const ρ).div
    ((hasDerivAt_id k).sub_const 1) hk using 1
  simp only [id_eq]
  ring

theorem hasDerivAt_sizeCoefficient (ρ k : ℝ) (hk : k - 1 ≠ 0) :
    HasDerivAt (sizeCoefficient ρ) (-(ρ ^ 2 * (k + 1)) / (k - 1) ^ 3) k := by
  convert ((hasDerivAt_id k).mul_const (ρ ^ 2)).div
    (((hasDerivAt_id k).sub_const 1).pow 2) (pow_ne_zero 2 hk) using 1
  simp only [Pi.pow_apply, id_eq]
  field_simp [hk]
  ring

theorem hasFDerivAt_parameterMap (m ρ k r : ℝ) (hk : k - 1 ≠ 0) :
    HasFDerivAt (parameterMap m ρ) (parameterDifferential ρ k r) (k, r) := by
  convert ((hasFDerivAt_const m (k, r)).sub
    (((hasDerivAt_axisCoefficient ρ k hk).comp_hasFDerivAt (k, r)
      (ContinuousLinearMap.fst ℝ ℝ ℝ).hasFDerivAt).mul
      (ContinuousLinearMap.snd ℝ ℝ ℝ).hasFDerivAt)).prodMk
    (((hasDerivAt_sizeCoefficient ρ k hk).comp_hasFDerivAt (k, r)
      (ContinuousLinearMap.fst ℝ ℝ ℝ).hasFDerivAt).mul
      (((ContinuousLinearMap.snd ℝ ℝ ℝ).hasFDerivAt.pow 2).const_add 1)) using 1
  ext <;> simp [parameterDifferential, linearMap2]
  all_goals ring

/-- Coordinate determinant of a literal continuous linear map in the standard
product basis. -/
def determinant2 (L : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ)) : ℝ :=
  (L (1, 0)).1 * (L (0, 1)).2 - (L (0, 1)).1 * (L (1, 0)).2

theorem determinant2_linearMap2 (a b c d : ℝ) :
    determinant2 (linearMap2 a b c d) = a * d - b * c := by
  simp [determinant2, linearMap2]

/-- Determinant of the actual Fréchet derivative, not a postulated response matrix. -/
theorem determinant2_fderiv_parameterMap (m ρ k r : ℝ) (hk : k - 1 ≠ 0) :
    determinant2 (fderiv ℝ (parameterMap m ρ) (k, r)) =
      -(ρ ^ 3 * ((k - 1) ^ 2 * r ^ 2 + (k + 1) ^ 2)) / (k - 1) ^ 4 := by
  rw [(hasFDerivAt_parameterMap m ρ k r hk).fderiv, parameterDifferential,
    determinant2_linearMap2]
  simp only [axisCoefficient, sizeCoefficient]
  field_simp [hk]
  ring

theorem determinant2_fderiv_parameterMap_neg (m ρ k r : ℝ)
    (hρ : 0 < ρ) (hk : 1 < k) :
    determinant2 (fderiv ℝ (parameterMap m ρ) (k, r)) < 0 := by
  rw [determinant2_fderiv_parameterMap m ρ k r (sub_pos.mpr hk).ne']
  have hkp : 0 < k + 1 := by linarith
  exact div_neg_of_neg_of_pos (neg_neg_of_pos (by positivity))
    (pow_pos (sub_pos.mpr hk) 4)

theorem linearMap2_isInvertible (a b c d : ℝ) (h : a * d - b * c ≠ 0) :
    (linearMap2 a b c d).IsInvertible := by
  apply ContinuousLinearMap.IsInvertible.of_inverse
    (g := linearMap2 (d / (a * d - b * c)) (-b / (a * d - b * c))
      (-c / (a * d - b * c)) (a / (a * d - b * c)))
  all_goals ext
  all_goals simp [linearMap2]
  all_goals field_simp [h, mul_comm]
  all_goals ring

/-- The parameterization has an invertible actual derivative everywhere on
`ρ > 0`, `k > 1`. Restricting to a strict fold branch preserves this result. -/
theorem isInvertible_fderiv_parameterMap (m ρ k r : ℝ) (hρ : 0 < ρ) (hk : 1 < k) :
    (fderiv ℝ (parameterMap m ρ) (k, r)).IsInvertible := by
  rw [(hasFDerivAt_parameterMap m ρ k r (sub_pos.mpr hk).ne').fderiv,
    parameterDifferential]
  apply linearMap2_isInvertible
  simpa only [(hasFDerivAt_parameterMap m ρ k r (sub_pos.mpr hk).ne').fderiv,
    parameterDifferential, determinant2_linearMap2] using
    (determinant2_fderiv_parameterMap_neg m ρ k r hρ hk).ne

theorem contDiffAt_parameterMap (n : WithTop ℕ∞) (m ρ k r : ℝ) (hk : k - 1 ≠ 0) :
    ContDiffAt ℝ n (parameterMap m ρ) (k, r) := by
  unfold parameterMap parameterX parameterSize axisCoefficient sizeCoefficient
  fun_prop (disch := positivity)

theorem hasFDerivAt_effectMap (k r : ℝ) (hk : k ≠ 0) :
    HasFDerivAt effectMap (linearMap2 (-1 / k) 0 0 (2 / (1 + r ^ 2))) (k, r) := by
  convert (((Real.hasDerivAt_log hk).neg).comp_hasFDerivAt (k, r)
    (ContinuousLinearMap.fst ℝ ℝ ℝ).hasFDerivAt).prodMk
    ((((Real.hasDerivAt_arctan r).const_mul 2).sub_const Real.pi).comp_hasFDerivAt
      (k, r) (ContinuousLinearMap.snd ℝ ℝ ℝ).hasFDerivAt) using 1
  ext
  all_goals simp [linearMap2, div_eq_mul_inv]

theorem isInvertible_fderiv_effectMap (k r : ℝ) (hk : k ≠ 0) :
    (fderiv ℝ effectMap (k, r)).IsInvertible := by
  rw [(hasFDerivAt_effectMap k r hk).fderiv]
  apply linearMap2_isInvertible
  simp only [mul_zero, sub_zero, mul_ne_zero_iff, div_ne_zero_iff]
  exact ⟨⟨neg_ne_zero.mpr one_ne_zero, hk⟩, two_ne_zero, by positivity⟩

theorem cos_inverseAngle (r : ℝ) :
    Real.cos (inverseAngle r) = (r ^ 2 - 1) / (1 + r ^ 2) := by
  rw [inverseAngle, Real.cos_sub_pi, Real.cos_two_mul, Real.cos_sq_arctan]
  field_simp
  ring

theorem sin_inverseAngle (r : ℝ) :
    Real.sin (inverseAngle r) = -2 * r / (1 + r ^ 2) := by
  rw [inverseAngle, Real.sin_sub_pi, Real.sin_two_mul, Real.sin_arctan, Real.cos_arctan]
  field_simp
  rw [Real.sq_sqrt (by positivity : 0 ≤ 1 + r ^ 2)]

theorem inverseAngle_bounds (r : ℝ) : -2 * Real.pi < inverseAngle r ∧ inverseAngle r < 0 := by
  unfold inverseAngle
  constructor
  · linarith only [Real.neg_pi_div_two_lt_arctan r]
  · linarith only [Real.arctan_lt_pi_div_two r]

/-- Plane-coordinate formula for reflection with normal `(r, 1)`. -/
def normalReflection (r : ℝ) : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ) :=
  linearMap2 (1 - 2 * r ^ 2 / (1 + r ^ 2)) (-2 * r / (1 + r ^ 2))
    (-2 * r / (1 + r ^ 2)) (1 - 2 / (1 + r ^ 2))

def axisReflection : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ) := linearMap2 (-1) 0 0 1

def planeRotation (θ : ℝ) : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ) :=
  linearMap2 (Real.cos θ) (-Real.sin θ) (Real.sin θ) (Real.cos θ)

/-- The inverse-order product of the two concrete plane reflection matrices
has the continuous signed angle `2*atan(r)-pi`. This coordinate identity does
not itself identify a three-dimensional invariant plane of the shader. -/
theorem inverse_reflections_eq_rotation (r : ℝ) :
    axisReflection.comp (normalReflection r) = planeRotation (inverseAngle r) := by
  ext
  all_goals simp [axisReflection, normalReflection, planeRotation, linearMap2,
    cos_inverseAngle, sin_inverseAngle]
  all_goals field_simp
  all_goals ring

/-- The rational parameterization satisfies the exact single-reflection fixed-scale equation. -/
theorem fixed_scale_equation (m ρ k r : ℝ) (hk : 1 < k) :
    PseudoKleinianBranch.H (ρ ^ 2) ((m - parameterX m ρ k r) ^ 2) k =
      parameterSize ρ k r := by
  unfold PseudoKleinianBranch.H parameterX parameterSize axisCoefficient sizeCoefficient
  field_simp [(sub_pos.mpr hk).ne', (show k + 1 ≠ 0 by linarith)]
  ring

theorem ratioFromParameter_parameterX (m ρ k r : ℝ) (hρ : ρ ≠ 0) (hk : 1 < k) :
    ratioFromParameter m ρ k (parameterX m ρ k r) = r := by
  unfold ratioFromParameter parameterX axisCoefficient
  field_simp [hρ, (sub_pos.mpr hk).ne', (show k + 1 ≠ 0 by linarith)]
  ring

theorem parameterX_ratioFromParameter (m ρ k x : ℝ) (hρ : ρ ≠ 0) (hk : 1 < k) :
    parameterX m ρ k (ratioFromParameter m ρ k x) = x := by
  unfold ratioFromParameter parameterX axisCoefficient
  field_simp [hρ, (sub_pos.mpr hk).ne', (show k + 1 ≠ 0 by linarith)]
  ring

theorem parameterSize_ratioFromParameter (m ρ k x : ℝ) (hρ : ρ ≠ 0) (hk : 1 < k) :
    parameterSize ρ k (ratioFromParameter m ρ k x) =
      PseudoKleinianBranch.H (ρ ^ 2) ((m - x) ^ 2) k := by
  simpa only [parameterX_ratioFromParameter m ρ k x hρ hk] using
    (fixed_scale_equation m ρ k (ratioFromParameter m ρ k x) hk).symm

/-- Global uniqueness before restricting to a fold-admissible subdomain. -/
theorem parameterMap_injective (m ρ : ℝ) (hρ : 0 < ρ) {p q : ℝ × ℝ}
    (hp : 1 < p.1) (hq : 1 < q.1) (hpq : parameterMap m ρ p = parameterMap m ρ q) :
    p = q := by
  have hx : parameterX m ρ p.1 p.2 = parameterX m ρ q.1 q.2 := congrArg Prod.fst hpq
  have hs : parameterSize ρ p.1 p.2 = parameterSize ρ q.1 q.2 := congrArg Prod.snd hpq
  have hqe := fixed_scale_equation m ρ q.1 q.2 hq
  rw [← hx] at hqe
  have hscale : p.1 = q.1 :=
    (PseudoKleinianBranch.H_strictAntiOn (sq_nonneg ρ)
      (sq_nonneg (m - parameterX m ρ p.1 p.2))
      (add_pos_of_pos_of_nonneg (sq_pos_of_pos hρ) (sq_nonneg _))).injOn hp hq
      ((fixed_scale_equation m ρ p.1 p.2 hp).trans (hs.trans hqe.symm))
  apply Prod.ext hscale
  calc
    p.2 = ratioFromParameter m ρ p.1 (parameterX m ρ p.1 p.2) :=
      (ratioFromParameter_parameterX m ρ p.1 p.2 hρ.ne' hp).symm
    _ = ratioFromParameter m ρ q.1 (parameterX m ρ q.1 q.2) :=
      congrArg₂ (ratioFromParameter m ρ) hscale hx
    _ = q.2 := ratioFromParameter_parameterX m ρ q.1 q.2 hρ.ne' hq

/-- Every positive inversion size has exactly one scale/ratio coordinate pair.
This is before applying the strict fold-domain inequalities. -/
theorem existsUnique_parameter_coordinates (m ρ x K : ℝ) (hρ : 0 < ρ) (hK : 0 < K) :
    ∃! p : ℝ × ℝ, 1 < p.1 ∧ parameterMap m ρ p = (x, K) := by
  obtain ⟨k, hk, _⟩ := PseudoKleinianBranch.existsUnique_scale_of_A_pos
    (sq_pos_of_pos hρ) (sq_nonneg (m - x)) hK
  have hm : parameterMap m ρ (k, ratioFromParameter m ρ k x) = (x, K) :=
    Prod.ext (parameterX_ratioFromParameter m ρ k x hρ.ne' hk.1)
      ((parameterSize_ratioFromParameter m ρ k x hρ.ne' hk.1).trans hk.2)
  exact ⟨(k, ratioFromParameter m ρ k x), ⟨hk.1, hm⟩, fun q hq =>
    parameterMap_injective m ρ hρ hq.1 hk.1 (hq.2.trans hm.symm)⟩

theorem parameterSize_pos (ρ k r : ℝ) (hρ : 0 < ρ) (hk : 1 < k) :
    0 < parameterSize ρ k r := by
  exact mul_pos (div_pos (mul_pos (lt_trans zero_lt_one hk) (sq_pos_of_pos hρ))
    (sq_pos_of_pos (sub_pos.mpr hk))) (by positivity)

/-- Explicit inverse from signed log scale and signed inverse angle to `(k,r)`. -/
def effectInverse (e : ℝ × ℝ) : ℝ × ℝ :=
  (Real.exp (-e.1), Real.tan ((e.2 + Real.pi) / 2))

theorem effectInverse_effectMap (k r : ℝ) (hk : 0 < k) :
    effectInverse (effectMap (k, r)) = (k, r) := by
  simp [effectInverse, effectMap, inverseLogScale, inverseAngle, Real.exp_log hk]

theorem effectMap_effectInverse (e : ℝ × ℝ)
    (hlo : -2 * Real.pi < e.2) (hhi : e.2 < 0) :
    effectMap (effectInverse e) = e := by
  have ha : -(Real.pi / 2) < (e.2 + Real.pi) / 2 := by linarith
  have hb : (e.2 + Real.pi) / 2 < Real.pi / 2 := by linarith
  simp [effectMap, effectInverse, inverseLogScale, inverseAngle, Real.arctan_tan ha hb]
  convert (show (e.1, e.2) = e from rfl) using 2
  ring

/-- The literal parameter map has a smooth local two-sided inverse. -/
theorem exists_smooth_local_inverse (m ρ k r : ℝ) (hρ : 0 < ρ) (hk : 1 < k) :
    ∃ g : (ℝ × ℝ) → (ℝ × ℝ),
      ContDiffAt ℝ ∞ g (parameterMap m ρ (k, r)) ∧
      (∀ᶠ p in 𝓝 (k, r), g (parameterMap m ρ p) = p) ∧
      (∀ᶠ q in 𝓝 (parameterMap m ρ (k, r)), parameterMap m ρ (g q) = q) := by
  obtain ⟨L, hL⟩ := isInvertible_fderiv_parameterMap m ρ k r hρ hk
  have hf := contDiffAt_parameterMap ∞ m ρ k r (sub_pos.mpr hk).ne'
  have hd : HasFDerivAt (parameterMap m ρ) (L : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ)) (k, r) :=
    hL.symm ▸ (hasFDerivAt_parameterMap m ρ k r (sub_pos.mpr hk).ne').differentiableAt.hasFDerivAt
  exact ⟨hf.localInverse hd (by simp), hf.to_localInverse hd (by simp),
    (hf.hasStrictFDerivAt' hd (by simp)).eventually_left_inverse,
    (hf.hasStrictFDerivAt' hd (by simp)).eventually_right_inverse⟩

end

end FractalSync.PseudoKleinianChart
