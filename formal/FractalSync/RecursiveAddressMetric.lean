import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Data.Nat.Choose.Cast
import Mathlib.LinearAlgebra.CrossProduct
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination

/-!
# The binary address derivative metric

Issue #283's candidate address metric is derived from actual finite-generation
coordinate derivatives and a convergent series of their Gram coefficients.
Generation zero is constant in the parameters and contributes no derivative;
`n` below indexes the positive generation `n+1`.

The final interpretation is a limit of finite-address mean-square derivative
energies under explicit orthogonal sign moments. This does not interchange an
infinite random sum with differentiation, identify geometric distance between
unlabelled attractors, or prove any perceptual property.
-/

namespace FractalSync.RecursiveAddressMetric

open scoped BigOperators Topology Matrix
open Filter

/-- The derivative-energy generating series, obtained from two binomial
geometric series rather than postulated as a metric coefficient. -/
theorem hasSum_successor_sq_geometric {q : ℝ} (hq : |q| < 1) :
    HasSum (fun n : ℕ => (n + 1 : ℝ) ^ 2 * q ^ n) ((1 + q) / (1 - q) ^ 3) := by
  have h2 := (hasSum_choose_mul_geometric_of_norm_lt_one 2 hq).mul_left (2 : ℝ)
  have h1 := hasSum_choose_mul_geometric_of_norm_lt_one (r := q) 1 hq
  convert h2.sub h1 using 1
  case h.e'_6 =>
    have hq1 : 1 - q ≠ 0 := (sub_pos.mpr ((le_abs_self q).trans_lt hq)).ne'
    field_simp
    ring
  ext n
  simp only [Nat.cast_choose_two, Nat.choose_one_right, Nat.cast_add, Nat.cast_ofNat, Nat.cast_one]
  ring

/-- Unit circular complex direction together with the axial coordinate. -/
noncomputable def phaseDirection (phi : ℝ) : Fin 3 → ℝ :=
  ![Real.cos phi, Real.sin phi, 1]

/-- Its actual angular tangent, with no axial motion. -/
noncomputable def phaseTangent (phi : ℝ) : Fin 3 → ℝ :=
  ![-Real.sin phi, Real.cos phi, 0]

/-- Positive-generation coefficient of the normalized C × R binary address. -/
noncomputable def coefficient (n : ℕ) (r theta : ℝ) : Fin 3 → ℝ :=
  r ^ (n + 1) • phaseDirection ((n + 1 : ℝ) * theta)

noncomputable def radialCoefficient (n : ℕ) (r theta : ℝ) : Fin 3 → ℝ :=
  ((n + 1 : ℝ) * r ^ n) • phaseDirection ((n + 1 : ℝ) * theta)

noncomputable def angularCoefficient (n : ℕ) (r theta : ℝ) : Fin 3 → ℝ :=
  ((n + 1 : ℝ) * r ^ (n + 1)) • phaseTangent ((n + 1 : ℝ) * theta)

/-- The radial derivative comes from the actual generation coordinate. -/
theorem hasDerivAt_coefficient_radial (n : ℕ) (r theta : ℝ) :
    HasDerivAt (fun a => coefficient n a theta) (radialCoefficient n r theta) r := by
  simpa [coefficient, radialCoefficient] using
    ((hasDerivAt_id r).pow (n + 1)).smul_const (phaseDirection ((n + 1 : ℝ) * theta))

theorem hasDerivAt_phaseDirection (phi : ℝ) :
    HasDerivAt phaseDirection (phaseTangent phi) phi := by
  apply hasDerivAt_pi.mpr
  intro i
  fin_cases i
  · exact Real.hasDerivAt_cos phi
  · exact Real.hasDerivAt_sin phi
  · exact hasDerivAt_const phi 1

/-- The angular derivative comes from the same actual generation coordinate. -/
theorem hasDerivAt_coefficient_angular (n : ℕ) (r theta : ℝ) :
    HasDerivAt (coefficient n r) (angularCoefficient n r theta) theta := by
  have h := (hasDerivAt_phaseDirection ((n + 1 : ℝ) * theta)).scomp theta
    ((hasDerivAt_id theta).const_mul (n + 1 : ℝ))
  change HasDerivAt (fun a => r ^ (n + 1) • phaseDirection ((n + 1 : ℝ) * a))
    (angularCoefficient n r theta) theta
  simpa [angularCoefficient, Function.comp_def, smul_smul, mul_comm] using
    h.fun_const_smul (r ^ (n + 1))

/-- Generation-wise differential applied to a radial/angular velocity. -/
noncomputable def tangentCoefficient (n : ℕ) (r theta dr dtheta : ℝ) : Fin 3 → ℝ :=
  dr • radialCoefficient n r theta + dtheta • angularCoefficient n r theta

/-- Simultaneous parameter motion has the stated actual generation derivative. -/
theorem hasDerivAt_coefficient_curve (n : ℕ) {r theta : ℝ → ℝ} {dr dtheta t : ℝ}
    (hr : HasDerivAt r dr t) (htheta : HasDerivAt theta dtheta t) :
    HasDerivAt (fun a => coefficient n (r a) (theta a))
      (tangentCoefficient n (r t) (theta t) dr dtheta) t := by
  have hp := (hasDerivAt_phaseDirection ((n + 1 : ℝ) * theta t)).scomp t
    (htheta.const_mul (n + 1 : ℝ))
  simpa [coefficient, tangentCoefficient, radialCoefficient, angularCoefficient,
    Function.comp_def, smul_smul, mul_comm, mul_left_comm, add_comm] using
    (hr.pow (n + 1)).fun_smul hp

theorem phaseDirection_dot_self (phi : ℝ) : phaseDirection phi ⬝ᵥ phaseDirection phi = 2 := by
  simp [phaseDirection]
  nlinarith [Real.sin_sq_add_cos_sq phi]

theorem phaseTangent_dot_self (phi : ℝ) : phaseTangent phi ⬝ᵥ phaseTangent phi = 1 := by
  simp [phaseTangent]
  nlinarith [Real.sin_sq_add_cos_sq phi]

theorem phaseDirection_dot_tangent (phi : ℝ) :
    phaseDirection phi ⬝ᵥ phaseTangent phi = 0 := by
  simp [phaseDirection, phaseTangent, mul_comm]

/-- Radial Gram coefficient of an actual generation derivative. -/
theorem radial_gram (n : ℕ) (r theta : ℝ) :
    radialCoefficient n r theta ⬝ᵥ radialCoefficient n r theta =
      2 * (n + 1 : ℝ) ^ 2 * (r ^ 2) ^ n := by
  simp only [radialCoefficient, smul_dotProduct, dotProduct_smul,
    phaseDirection_dot_self, smul_eq_mul]
  rw [← pow_mul, pow_mul']
  ring

/-- Angular Gram coefficient; the factor r² records polar degeneration at r=0. -/
theorem angular_gram (n : ℕ) (r theta : ℝ) :
    angularCoefficient n r theta ⬝ᵥ angularCoefficient n r theta =
      r ^ 2 * (n + 1 : ℝ) ^ 2 * (r ^ 2) ^ n := by
  simp only [angularCoefficient, smul_dotProduct, dotProduct_smul,
    phaseTangent_dot_self, smul_eq_mul, pow_succ r n]
  rw [← pow_mul, pow_mul']
  ring

/-- The mixed term vanishes at each generation, before any expectation or sum. -/
theorem mixed_gram (n : ℕ) (r theta : ℝ) :
    radialCoefficient n r theta ⬝ᵥ angularCoefficient n r theta = 0 := by
  simp [radialCoefficient, angularCoefficient, phaseDirection_dot_tangent]

/-- Exact squared Euclidean energy of a generation's actual parameter
velocity. Radial and angular motion are orthogonal in this coefficient model. -/
theorem tangentCoefficient_energy (n : ℕ) (r theta dr dtheta : ℝ) :
    tangentCoefficient n r theta dr dtheta ⬝ᵥ tangentCoefficient n r theta dr dtheta =
      (n + 1 : ℝ) ^ 2 * (r ^ 2) ^ n * (2 * dr ^ 2 + r ^ 2 * dtheta ^ 2) := by
  simp only [tangentCoefficient, add_dotProduct, dotProduct_add, smul_dotProduct,
    dotProduct_smul, smul_eq_mul, radial_gram, angular_gram, mixed_gram,
    dotProduct_comm (angularCoefficient n r theta) (radialCoefficient n r theta)]
  ring

/-- Candidate address-displacement quadratic form, derived below as a sum of
actual generation-derivative energies. -/
noncomputable def addressMetric (r dr dtheta : ℝ) : ℝ :=
  (1 + r ^ 2) / (1 - r ^ 2) ^ 3 * (2 * dr ^ 2 + r ^ 2 * dtheta ^ 2)

/-- The exact issue-#283 metric is the convergent Gram-energy sum for |r|<1. -/
theorem hasSum_tangentCoefficient_energy {r : ℝ} (hr : |r| < 1)
    (theta dr dtheta : ℝ) :
    HasSum (fun n => tangentCoefficient n r theta dr dtheta ⬝ᵥ
      tangentCoefficient n r theta dr dtheta) (addressMetric r dr dtheta) := by
  have hsq : |r ^ 2| < 1 := by
    simpa only [abs_pow] using pow_lt_one₀ (abs_nonneg r) hr (show (2 : ℕ) ≠ 0 from by decide)
  simpa only [tangentCoefficient_energy, addressMetric] using
    (hasSum_successor_sq_geometric hsq).mul_right (2 * dr ^ 2 + r ^ 2 * dtheta ^ 2)

/-- A finite probability ensemble of signs with zero off-diagonal second
moments. Independence is stronger than this contract. The probabilities and
sign values are explicit; no infinite probability space is postulated. -/
structure OrthogonalSignEnsemble (Omega I : Type*) [Fintype Omega] where
  weight : Omega → ℝ
  weight_nonneg : ∀ omega, 0 ≤ weight omega
  mass_one : ∑ omega, weight omega = 1
  sign : Omega → I → ℝ
  sign_value : ∀ omega i, sign omega i = 1 ∨ sign omega i = -1
  off_diagonal : ∀ i j, i ≠ j → ∑ omega, weight omega * sign omega i * sign omega j = 0

namespace OrthogonalSignEnsemble

variable {Omega I : Type*} [Fintype Omega]

/-- Every sign has unit square, so its weighted diagonal moment is determined
by probability normalization rather than supplied as another assumption. -/
theorem sign_sq (S : OrthogonalSignEnsemble Omega I) (omega : Omega) (i : I) :
    S.sign omega i ^ 2 = 1 := by
  rcases S.sign_value omega i with h | h
  all_goals simp [h]

theorem second_moment [DecidableEq I] (S : OrthogonalSignEnsemble Omega I) (i j : I) :
    ∑ omega, S.weight omega * S.sign omega i * S.sign omega j = if i = j then 1 else 0 := by
  by_cases h : i = j
  case pos =>
    subst j
    simpa [mul_assoc, ← pow_two, S.sign_sq] using S.mass_one
  case neg =>
    simpa only [if_neg h] using S.off_diagonal i j h

/-- Weighted squared Euclidean size of a finite signed coefficient sum. -/
noncomputable def meanSquare [Fintype I] (S : OrthogonalSignEnsemble Omega I)
    (v : I → Fin 3 → ℝ) : ℝ :=
  ∑ omega, S.weight omega *
    ((∑ i, S.sign omega i • v i) ⬝ᵥ (∑ i, S.sign omega i • v i))

/-- Explicit finite expectation identity. Off-diagonal second moments remove
cross-generation terms; the diagonal moments give the sum of squared lengths. -/
theorem meanSquare_eq_sum [Fintype I] [DecidableEq I]
    (S : OrthogonalSignEnsemble Omega I) (v : I → Fin 3 → ℝ) :
    S.meanSquare v = ∑ i, v i ⬝ᵥ v i := by
  simp only [meanSquare, sum_dotProduct, dotProduct_sum, smul_dotProduct,
    dotProduct_smul, smul_eq_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_comm]
  simp [← mul_assoc, ← Finset.sum_mul, S.second_moment]

end OrthogonalSignEnsemble

/-- The first N nonconstant generations of a signed address. Adding the omitted
constant generation zero leaves every derivative and energy below unchanged. -/
noncomputable def finiteAddress (N : ℕ) (sign : Fin N → ℝ) (r theta : ℝ) : Fin 3 → ℝ :=
  ∑ i, sign i • coefficient i.val r theta

/-- Actual derivative of the finite signed address along a parameter curve. -/
theorem hasDerivAt_finiteAddress_curve (N : ℕ) (sign : Fin N → ℝ)
    {r theta : ℝ → ℝ} {dr dtheta t : ℝ}
    (hr : HasDerivAt r dr t) (htheta : HasDerivAt theta dtheta t) :
    HasDerivAt (fun a => finiteAddress N sign (r a) (theta a))
      (∑ i, sign i • tangentCoefficient i.val (r t) (theta t) dr dtheta) t := by
  exact HasDerivAt.fun_sum (fun i _ =>
    (hasDerivAt_coefficient_curve i.val hr htheta).fun_const_smul (sign i))

/-- Finite signed-address derivative energy equals the partial Gram series. -/
theorem finite_meanSquare_eq_gram_sum {Omega : Type*} [Fintype Omega] (N : ℕ)
    (S : OrthogonalSignEnsemble Omega (Fin N)) (r theta dr dtheta : ℝ) :
    S.meanSquare (fun i => tangentCoefficient i.val r theta dr dtheta) =
      ∑ n ∈ Finset.range N,
        tangentCoefficient n r theta dr dtheta ⬝ᵥ tangentCoefficient n r theta dr dtheta := by
  rw [S.meanSquare_eq_sum]
  exact Fin.sum_univ_eq_sum_range (fun n =>
    tangentCoefficient n r theta dr dtheta ⬝ᵥ tangentCoefficient n r theta dr dtheta) N

/-- The finite probability average of the squared Euclidean derivative of the
actual finite signed address, rather than a postulated derivative sequence. -/
noncomputable def finiteDerivativeEnergy {Omega : Type*} [Fintype Omega] {N : ℕ}
    (S : OrthogonalSignEnsemble Omega (Fin N)) (r theta : ℝ → ℝ) (t : ℝ) : ℝ :=
  ∑ omega, S.weight omega *
    (deriv (fun a => finiteAddress N (S.sign omega) (r a) (theta a)) t ⬝ᵥ
      deriv (fun a => finiteAddress N (S.sign omega) (r a) (theta a)) t)

/-- The finite weighted actual-derivative average is exactly the partial series. -/
theorem finiteDerivativeEnergy_eq_gram_sum {Omega : Type*} [Fintype Omega] (N : ℕ)
    (S : OrthogonalSignEnsemble Omega (Fin N)) {r theta : ℝ → ℝ} {dr dtheta t : ℝ}
    (hr : HasDerivAt r dr t) (htheta : HasDerivAt theta dtheta t) :
    finiteDerivativeEnergy S r theta t =
      ∑ n ∈ Finset.range N, tangentCoefficient n (r t) (theta t) dr dtheta ⬝ᵥ
        tangentCoefficient n (r t) (theta t) dr dtheta := by
  have hderiv (omega : Omega) := (hasDerivAt_finiteAddress_curve N (S.sign omega) hr htheta).deriv
  simpa only [finiteDerivativeEnergy, hderiv, OrthogonalSignEnsemble.meanSquare] using
    finite_meanSquare_eq_gram_sum N S (r t) (theta t) dr dtheta

/-- The proposed address metric is the limit of exact finite probability
averages of actual address derivatives. The finite ensembles may vary with N;
only their explicitly stated orthogonal sign moments are used. -/
theorem tendsto_finiteDerivativeEnergy {Omega : ℕ → Type*} [∀ N, Fintype (Omega N)]
    (S : ∀ N, OrthogonalSignEnsemble (Omega N) (Fin N))
    {r theta : ℝ → ℝ} {dr dtheta t : ℝ} (hr : HasDerivAt r dr t)
    (htheta : HasDerivAt theta dtheta t) (hradius : |r t| < 1) :
    Tendsto (fun N => finiteDerivativeEnergy (S N) r theta t) atTop
      (𝓝 (addressMetric (r t) dr dtheta)) := by
  simpa only [finiteDerivativeEnergy_eq_gram_sum _ _ hr htheta] using
    (hasSum_tangentCoefficient_energy hradius (theta t) dr dtheta).tendsto_sum_nat

/-- At the polar origin, angular motion is invisible in this coefficient
metric; it is not a positive-definite metric in the polar coordinates there. -/
theorem addressMetric_at_zero (dr dtheta : ℝ) : addressMetric 0 dr dtheta = 2 * dr ^ 2 := by
  simp [addressMetric]

/-- Away from the polar origin and the unit-circle singularity, every nonzero
parameter velocity has strictly positive coefficient energy. -/
theorem addressMetric_pos {r dr dtheta : ℝ} (hr0 : 0 < r) (hr1 : r < 1)
    (hv : dr ≠ 0 ∨ dtheta ≠ 0) : 0 < addressMetric r dr dtheta := by
  have hrSq : r ^ 2 < 1 := pow_lt_one₀ hr0.le hr1 (show (2 : ℕ) ≠ 0 from by decide)
  have hprefactor : 0 < (1 + r ^ 2) / (1 - r ^ 2) ^ 3 :=
    div_pos (add_pos_of_pos_of_nonneg zero_lt_one (sq_nonneg r))
      (pow_pos (sub_pos.mpr hrSq) 3)
  apply mul_pos hprefactor
  rcases hv with h | h
  · exact add_pos_of_pos_of_nonneg (mul_pos (by norm_num) (sq_pos_of_ne_zero h))
      (mul_nonneg (sq_nonneg r) (sq_nonneg dtheta))
  · exact add_pos_of_nonneg_of_pos (mul_nonneg (by norm_num) (sq_nonneg dr))
      (mul_pos (sq_pos_of_pos hr0) (sq_pos_of_ne_zero h))

end FractalSync.RecursiveAddressMetric
