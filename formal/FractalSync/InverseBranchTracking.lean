import Mathlib.Analysis.Complex.Polynomial.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Certified nearest-root continuation

Exact complex-arithmetic certificates for the causal inverse-branch step in
issue #322. A stored previous root supplies branch memory; the new root is
chosen from a square-root pair by proximity. These statements certify local
sampled updates, not rendered visibility or IEEE arithmetic. Endpoint checks
alone do not rule out branch winding along an unobserved path between samples.
-/

namespace FractalSync.InverseBranchTracking

/-- The square difference is the product of the same- and opposite-root distances. -/
theorem norm_square_difference (a b : ℂ) :
    ‖b ^ 2 - a ^ 2‖ = ‖b - a‖ * ‖b + a‖ := by
  rw [sq_sub_sq, norm_mul, mul_comm]

/-- The two candidate distances jointly bound twice the stored-root magnitude. -/
theorem two_norm_le_separation (a b : ℂ) :
    2 * ‖a‖ ≤ ‖b - a‖ + ‖b + a‖ := by
  have h := norm_sub_le (b + a) (b - a)
  rw [show b + a - (b - a) = 2 * a by ring, norm_mul, Complex.norm_ofNat] at h
  linarith

/-- Choosing the nearer sign keeps the opposite-root denominator away from zero. -/
theorem nearest_root_sum_floor {a b : ℂ}
    (hnear : ‖b - a‖ ≤ ‖b + a‖) : ‖a‖ ≤ ‖b + a‖ := by
  linarith [two_norm_le_separation a b]

/-- A finite-step perturbation bound; no differentiability assumption is needed. -/
theorem nearest_root_displacement {a b : ℂ} (ha : a ≠ 0)
    (hnear : ‖b - a‖ ≤ ‖b + a‖) :
    ‖b - a‖ ≤ ‖b ^ 2 - a ^ 2‖ / ‖a‖ := by
  apply (le_div_iff₀ (norm_pos_iff.mpr ha)).2
  simpa only [norm_square_difference] using
    mul_le_mul_of_nonneg_left (nearest_root_sum_floor hnear) (norm_nonneg (b - a))

/-- A prescribed radius below the old-root magnitude is certified by a quadratic budget. -/
theorem nearest_root_radius {a b : ℂ} {r : ℝ}
    (hnear : ‖b - a‖ ≤ ‖b + a‖) (hr0 : 0 ≤ r) (hr : r < ‖a‖)
    (hstep : ‖b ^ 2 - a ^ 2‖ ≤ r * (2 * ‖a‖ - r)) :
    ‖b - a‖ ≤ r := by
  have ha : 0 < ‖a‖ := lt_of_le_of_lt hr0 hr
  have hstep' : ‖b ^ 2 - a ^ 2‖ < ‖a‖ ^ 2 := by
    nlinarith [sq_pos_of_pos (sub_pos.mpr hr)]
  have hsmall : ‖b - a‖ < ‖a‖ :=
    lt_of_le_of_lt (nearest_root_displacement (norm_pos_iff.mp ha) hnear)
      ((div_lt_iff₀ ha).2 (by simpa [pow_two] using hstep'))
  have hprod := mul_le_mul_of_nonneg_left (two_norm_le_separation a b)
    (norm_nonneg (b - a))
  by_contra! hfail
  nlinarith [norm_square_difference a b,
    mul_pos (sub_pos.mpr hfail) (show 0 < 2 * ‖a‖ - ‖b - a‖ - r by linarith)]

/-- On a certified radius, the finite-step gain approaches the differential gain. -/
theorem nearest_root_refined_displacement {a b : ℂ} {r : ℝ}
    (hnear : ‖b - a‖ ≤ ‖b + a‖) (hr0 : 0 ≤ r) (hr : r < ‖a‖)
    (hstep : ‖b ^ 2 - a ^ 2‖ ≤ r * (2 * ‖a‖ - r)) :
    ‖b - a‖ ≤ ‖b ^ 2 - a ^ 2‖ / (2 * ‖a‖ - r) := by
  have hsum : 2 * ‖a‖ - r ≤ ‖b + a‖ := by
    linarith [two_norm_le_separation a b, nearest_root_radius hnear hr0 hr hstep]
  apply (le_div_iff₀ (show 0 < 2 * ‖a‖ - r by linarith)).2
  simpa only [norm_square_difference] using
    mul_le_mul_of_nonneg_left hsum (norm_nonneg (b - a))

/-- A positive lower bound on this gap certifies unambiguous sign selection. -/
theorem nearest_root_gap {a b : ℂ} (ha : a ≠ 0)
    (hnear : ‖b - a‖ ≤ ‖b + a‖) :
    2 * (‖a‖ - ‖b ^ 2 - a ^ 2‖ / ‖a‖) ≤ ‖b + a‖ - ‖b - a‖ := by
  linarith [two_norm_le_separation a b, nearest_root_displacement ha hnear]

/-- The square-distance guard rules out an exact nearest-root tie. -/
theorem nearest_root_strict {a b : ℂ} (ha : a ≠ 0)
    (hnear : ‖b - a‖ ≤ ‖b + a‖) (hstep : ‖b ^ 2 - a ^ 2‖ < ‖a‖ ^ 2) :
    ‖b - a‖ < ‖b + a‖ := by
  have hsmall : ‖b - a‖ < ‖a‖ :=
    lt_of_le_of_lt (nearest_root_displacement ha hnear)
      ((div_lt_iff₀ (norm_pos_iff.mpr ha)).2 (by simpa [pow_two] using hstep))
  linarith [two_norm_le_separation a b]

/-- Once one sign is strictly nearer, it is the only nearest square root. -/
theorem nearest_root_unique {a b d : ℂ}
    (hstrict : ‖b - a‖ < ‖b + a‖) (hroot : d ^ 2 = b ^ 2)
    (hnear : ‖d - a‖ ≤ ‖d + a‖) : d = b := by
  rcases sq_eq_sq_iff_eq_or_eq_neg.mp hroot with h | h
  case inr =>
    have hrev : ‖b + a‖ ≤ ‖b - a‖ := by
      simpa only [h, show -b - a = -(b + a) by ring,
        show -b + a = -(b - a) by ring, norm_neg] using hnear
    exact (not_le_of_gt hstrict hrev).elim
  exact h

/-- Every new target has at least one root nearest to the stored old root. -/
theorem nearest_root_exists (a q : ℂ) :
    ∃ b : ℂ, b ^ 2 = q ∧ ‖b - a‖ ≤ ‖b + a‖ := by
  obtain ⟨b, hb⟩ := IsAlgClosed.exists_pow_nat_eq q (show 0 < 2 by decide)
  rcases le_total ‖b - a‖ ‖b + a‖ with hnear | hnear
  case inr =>
    exact ⟨-b, by simpa only [neg_sq] using hb,
      by simpa only [show -b - a = -(b + a) by ring,
        show -b + a = -(b - a) by ring, norm_neg] using hnear⟩
  exact ⟨b, hb, hnear⟩

/-- The radius test accepts an independently certified magnitude floor and perturbation budget. -/
theorem nearest_root_radius_of_budget {a b : ℂ} {m r B : ℝ}
    (hnear : ‖b - a‖ ≤ ‖b + a‖) (hr0 : 0 ≤ r) (hrm : r < m)
    (hm : m ≤ ‖a‖) (hD : ‖b ^ 2 - a ^ 2‖ ≤ B)
    (hB : B ≤ r * (2 * m - r)) : ‖b - a‖ ≤ r := by
  exact nearest_root_radius hnear hr0 (lt_of_lt_of_le hrm hm)
    (hD.trans (hB.trans (mul_le_mul_of_nonneg_left (by linarith) hr0)))

/-- The floor-and-budget certificate gives a quantitative finite-step error bound. -/
theorem nearest_root_displacement_of_budget {a b : ℂ} {m r B : ℝ}
    (hnear : ‖b - a‖ ≤ ‖b + a‖) (hr0 : 0 ≤ r) (hrm : r < m)
    (hm : m ≤ ‖a‖) (hD : ‖b ^ 2 - a ^ 2‖ ≤ B)
    (hB : B ≤ r * (2 * m - r)) : ‖b - a‖ ≤ B / (2 * m - r) := by
  have hsum : 2 * m - r ≤ ‖b + a‖ := by
    linarith [two_norm_le_separation a b,
      nearest_root_radius_of_budget hnear hr0 hrm hm hD hB]
  apply (le_div_iff₀ (show 0 < 2 * m - r by linarith)).2
  nlinarith [norm_square_difference a b,
    mul_le_mul_of_nonneg_left hsum (norm_nonneg (b - a))]

/-- The same certificate supplies a strictly positive sign-selection margin. -/
theorem nearest_root_gap_of_budget {a b : ℂ} {m r B : ℝ}
    (hnear : ‖b - a‖ ≤ ‖b + a‖) (hr0 : 0 ≤ r) (hrm : r < m)
    (hm : m ≤ ‖a‖) (hD : ‖b ^ 2 - a ^ 2‖ ≤ B)
    (hB : B ≤ r * (2 * m - r)) :
    2 * (m - r) ≤ ‖b + a‖ - ‖b - a‖ := by
  linarith [two_norm_le_separation a b,
    nearest_root_radius_of_budget hnear hr0 hrm hm hD hB]

/-- Updating a quadratic preimage separates parent motion from parameter motion. -/
theorem parent_square_difference {a b p q c d : ℂ}
    (ha : a ^ 2 + c = p) (hb : b ^ 2 + d = q) :
    b ^ 2 - a ^ 2 = (q - p) - (d - c) := by
  rw [(eq_sub_iff_add_eq).mpr hb, (eq_sub_iff_add_eq).mpr ha]
  ring

/-- A causal upper bound using only the two parent states and the parameter increment. -/
theorem parent_square_difference_bound {a b p q c d : ℂ}
    (ha : a ^ 2 + c = p) (hb : b ^ 2 + d = q) :
    ‖b ^ 2 - a ^ 2‖ ≤ ‖q - p‖ + ‖d - c‖ := by
  simpa only [parent_square_difference ha hb] using norm_sub_le (q - p) (d - c)

/-- Independent parent and parameter budgets add before division by a root magnitude. -/
theorem parent_square_difference_of_budget {a b p q c d : ℂ} {E δ : ℝ}
    (ha : a ^ 2 + c = p) (hb : b ^ 2 + d = q)
    (hparent : ‖q - p‖ ≤ E) (hparameter : ‖d - c‖ ≤ δ) :
    ‖b ^ 2 - a ^ 2‖ ≤ E + δ := by
  exact (parent_square_difference_bound ha hb).trans (add_le_add hparent hparameter)

/-- Inside the strict square-distance guard, the causal nearest root exists uniquely. -/
theorem nearest_root_exists_unique (a q : ℂ) (hstep : ‖q - a ^ 2‖ < ‖a‖ ^ 2) :
    ∃! b : ℂ, b ^ 2 = q ∧ ‖b - a‖ ≤ ‖b + a‖ := by
  have ha : a ≠ 0 := norm_ne_zero_iff.mp
    (sq_pos_iff.mp (lt_of_le_of_lt (norm_nonneg _) hstep))
  obtain ⟨b, hb, hnear⟩ := nearest_root_exists a q
  refine ⟨b, ⟨hb, hnear⟩, fun d hd => ?_⟩
  exact nearest_root_unique (nearest_root_strict ha hnear (by simpa only [hb] using hstep))
    (hd.1.trans hb.symm) hd.2

/-- An accepted update retains an explicit distance from root coalescence. -/
theorem nearest_root_norm_floor_of_budget {a b : ℂ} {m r B : ℝ}
    (hnear : ‖b - a‖ ≤ ‖b + a‖) (hr0 : 0 ≤ r) (hrm : r < m)
    (hm : m ≤ ‖a‖) (hD : ‖b ^ 2 - a ^ 2‖ ≤ B)
    (hB : B ≤ r * (2 * m - r)) : m - r ≤ ‖b‖ := by
  linarith [norm_sub_norm_le a b, norm_sub_rev a b,
    nearest_root_radius_of_budget hnear hr0 hrm hm hD hB]

/-- Certified distance-evaluation errors smaller than the half-gap preserve the decision. -/
theorem reported_distance_order_of_budget {a b : ℂ} {m r B η near far : ℝ}
    (hnear : ‖b - a‖ ≤ ‖b + a‖) (hr0 : 0 ≤ r) (hrm : r < m)
    (hm : m ≤ ‖a‖) (hD : ‖b ^ 2 - a ^ 2‖ ≤ B)
    (hB : B ≤ r * (2 * m - r)) (hη : η < m - r)
    (hnearError : |near - ‖b - a‖| ≤ η) (hfarError : |far - ‖b + a‖| ≤ η) :
    near < far := by
  linarith [nearest_root_gap_of_budget hnear hr0 hrm hm hD hB,
    (abs_le.mp hnearError).2, (abs_le.mp hfarError).1]

/-- Root residuals enter additively when the stored states are only approximate preimages. -/
theorem parent_square_difference_residual_bound (a b p q c d : ℂ) :
    ‖b ^ 2 - a ^ 2‖ ≤
      ‖b ^ 2 + d - q‖ + ‖a ^ 2 + c - p‖ + ‖q - p‖ + ‖d - c‖ := by
  have hid : b ^ 2 - a ^ 2 =
      ((b ^ 2 + d - q) - (a ^ 2 + c - p)) + ((q - p) - (d - c)) := by ring
  linarith [congrArg norm hid,
    norm_add_le ((b ^ 2 + d - q) - (a ^ 2 + c - p)) ((q - p) - (d - c)),
    norm_sub_le (b ^ 2 + d - q) (a ^ 2 + c - p), norm_sub_le (q - p) (d - c)]

/-- A nonzero approximate root with a certified residual is close to an exact root. -/
theorem exact_root_near_approximate {b q : ℂ} {η : ℝ}
    (hb : b ≠ 0) (hresidual : ‖b ^ 2 - q‖ ≤ η) :
    ∃ β : ℂ, β ^ 2 = q ∧ ‖β - b‖ ≤ η / ‖b‖ := by
  obtain ⟨β, hβ, hnear⟩ := nearest_root_exists b q
  have hD : ‖β ^ 2 - b ^ 2‖ ≤ η := by
    simpa only [hβ, norm_sub_rev q (b ^ 2)] using hresidual
  exact ⟨β, hβ, (nearest_root_displacement hb hnear).trans
    (div_le_div_of_nonneg_right hD (norm_nonneg b))⟩

/-- A root-coordinate error smaller than half the sign gap preserves the chosen branch. -/
theorem nearest_sign_of_coordinate_error {a b β : ℂ} {e : ℝ}
    (herror : ‖β - b‖ ≤ e) (hgap : 2 * e < ‖b + a‖ - ‖b - a‖) :
    ‖β - a‖ < ‖β + a‖ := by
  have hplus : ‖b + a‖ ≤ ‖β - b‖ + ‖β + a‖ := by
    simpa only [dist_eq_norm, sub_neg_eq_add, norm_sub_rev b β] using
      dist_triangle b β (-a)
  have hminus : ‖β - a‖ ≤ ‖β - b‖ + ‖b - a‖ := by
    simpa only [dist_eq_norm] using dist_triangle β b a
  linarith

/-- A residual and a separated sign gap certify a nearby exact root on the chosen branch. -/
theorem approximate_root_branch_certificate {a b q : ℂ} {η : ℝ}
    (hb : b ≠ 0) (hresidual : ‖b ^ 2 - q‖ ≤ η)
    (hgap : 2 * (η / ‖b‖) < ‖b + a‖ - ‖b - a‖) :
    ∃ β : ℂ, β ^ 2 = q ∧ ‖β - b‖ ≤ η / ‖b‖ ∧ ‖β - a‖ < ‖β + a‖ := by
  obtain ⟨β, hβ, herror⟩ := exact_root_near_approximate hb hresidual
  exact ⟨β, hβ, herror, nearest_sign_of_coordinate_error herror hgap⟩

end FractalSync.InverseBranchTracking
