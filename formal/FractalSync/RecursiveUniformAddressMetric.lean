import FractalSync.RecursiveAddressMetric

/-!
# Uniform finite sign addresses realize the derived metric

The sample space is literally every Boolean sign vector of length N, with equal
weight. Coordinate-flip involutions discharge the zero off-diagonal moment
premises of `OrthogonalSignEnsemble`. Consequently the metric limit no longer
requires an externally supplied moment certificate. The limit remains a limit
of finite actual-derivative averages, not an unproved interchange of infinite
random differentiation and expectation.
-/

namespace FractalSync.RecursiveAddressMetric

open scoped BigOperators Topology
open Filter

/-- A Boolean choice interpreted as a symmetric sign. -/
def boolSign (b : Bool) : ℝ := if b then 1 else -1

/-- Flip one coordinate of a finite sign address. -/
def flipAddress {N : ℕ} (i : Fin N) (omega : Fin N → Bool) : Fin N → Bool :=
  Function.update omega i (!(omega i))

/-- A coordinate flip is its own inverse and therefore permutes all addresses. -/
theorem flipAddress_involutive {N : ℕ} (i : Fin N) : Function.Involutive (flipAddress i) := by
  intro omega
  ext j
  by_cases h : j = i
  all_goals simp [flipAddress, h]

theorem boolSign_not (b : Bool) : boolSign (!b) = -boolSign b := by
  cases b
  all_goals norm_num [boolSign]

theorem sign_flipAddress_self {N : ℕ} (i : Fin N) (omega : Fin N → Bool) :
    boolSign (flipAddress i omega i) = -boolSign (omega i) := by
  simp [flipAddress, boolSign_not]

theorem sign_flipAddress_other {N : ℕ} {i j : Fin N} (h : i ≠ j) (omega : Fin N → Bool) :
    boolSign (flipAddress i omega j) = boolSign (omega j) := by
  simp [flipAddress, Ne.symm h]

/-- Pairing every address with its coordinate flip proves cancellation of
cross-coordinate second moments in the actual finite uniform sample space. -/
theorem sign_cross_sum_zero {N : ℕ} {i j : Fin N} (h : i ≠ j) :
    ∑ omega : Fin N → Bool, boolSign (omega i) * boolSign (omega j) = 0 := by
  have hsum := (flipAddress_involutive i).bijective.sum_comp
    (fun omega => boolSign (omega i) * boolSign (omega j))
  simp only [sign_flipAddress_self, sign_flipAddress_other h, neg_mul,
    Finset.sum_neg_distrib] at hsum
  linarith

theorem finite_sign_address_count (N : ℕ) : Fintype.card (Fin N → Bool) = 2 ^ N := by
  simp

/-- Every length-N sign word has the same probability 2^(-N). -/
noncomputable def uniformAddressWeight (N : ℕ) : ℝ := ((2 : ℝ) ^ N)⁻¹

theorem uniformAddressWeight_pos (N : ℕ) : 0 < uniformAddressWeight N := by
  exact inv_pos.mpr (pow_pos zero_lt_two N)

/-- The explicit weights sum to one, including the single empty address. -/
theorem uniformAddressWeight_mass (N : ℕ) :
    ∑ _omega : Fin N → Bool, uniformAddressWeight N = 1 := by
  simp [uniformAddressWeight]

theorem boolSign_value (b : Bool) : boolSign b = 1 ∨ boolSign b = -1 := by
  cases b
  all_goals simp [boolSign]

theorem uniform_sign_off_diagonal {N : ℕ} {i j : Fin N} (h : i ≠ j) :
    ∑ omega : Fin N → Bool,
      uniformAddressWeight N * boolSign (omega i) * boolSign (omega j) = 0 := by
  simp only [mul_assoc, ← Finset.mul_sum, sign_cross_sum_zero h, mul_zero]

/-- The concrete uniform model discharges every moment assumption used in the
finite-address metric derivation. -/
noncomputable def uniformSignEnsemble (N : ℕ) :
    OrthogonalSignEnsemble (Fin N → Bool) (Fin N) where
  weight := fun _ => uniformAddressWeight N
  weight_nonneg := fun _ => (uniformAddressWeight_pos N).le
  mass_one := uniformAddressWeight_mass N
  sign := fun omega i => boolSign (omega i)
  sign_value := fun omega i => boolSign_value (omega i)
  off_diagonal := fun _ _ h => uniform_sign_off_diagonal h

/-- For literal equiprobable sign words, the finite mean-square energies of
actual address derivatives converge to the claimed binary address metric.
There is no externally assumed moment or independence certificate. -/
theorem tendsto_uniform_finiteDerivativeEnergy {r theta : ℝ → ℝ} {dr dtheta t : ℝ}
    (hr : HasDerivAt r dr t) (htheta : HasDerivAt theta dtheta t)
    (hradius : |r t| < 1) :
    Tendsto (fun N => finiteDerivativeEnergy (uniformSignEnsemble N) r theta t) atTop
      (𝓝 (addressMetric (r t) dr dtheta)) := by
  exact tendsto_finiteDerivativeEnergy uniformSignEnsemble hr htheta hradius

/-- The concrete expectation is exactly the arithmetic mean over all 2^N
address words. This exposes the normalization in the limit theorem. -/
theorem uniform_finiteDerivativeEnergy_average (N : ℕ) (r theta : ℝ → ℝ) (t : ℝ) :
    finiteDerivativeEnergy (uniformSignEnsemble N) r theta t =
      (∑ omega : Fin N → Bool,
        deriv (fun a => finiteAddress N (fun i => boolSign (omega i)) (r a) (theta a)) t ⬝ᵥ
          deriv (fun a => finiteAddress N (fun i => boolSign (omega i)) (r a) (theta a)) t) /
        (2 : ℝ) ^ N := by
  simp [finiteDerivativeEnergy, uniformSignEnsemble, uniformAddressWeight,
    div_eq_mul_inv, Finset.mul_sum, mul_comm]

end FractalSync.RecursiveAddressMetric
