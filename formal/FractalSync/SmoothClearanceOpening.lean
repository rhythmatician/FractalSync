import FractalSync.ClearanceDeformation
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# Smooth clearance opening with a quantified motion budget

The positive-part shift needed by a rigid opening has a derivative kink at
contact. Replacing it by `(gap + sqrt (gap² + epsilon²)) / 2` preserves the
clearance inequality. Its additional displacement and its first two actual
derivatives are bounded explicitly. These are exact-real local contracts for
a fixed translation axis, not a complete collision-avoidance planner.
-/

namespace FractalSync.RecursiveArchitecture

/-- A smooth conservative upper approximation to the positive part. -/
noncomputable def smoothOpening (epsilon gap : ℝ) : ℝ :=
  (gap + Real.sqrt (gap ^ 2 + epsilon ^ 2)) / 2

/-- Actual first derivative of `smoothOpening` with respect to the gap. -/
noncomputable def smoothOpeningSlope (epsilon gap : ℝ) : ℝ :=
  (1 + gap / Real.sqrt (gap ^ 2 + epsilon ^ 2)) / 2

/-- Actual second derivative of `smoothOpening` with respect to the gap. -/
noncomputable def smoothOpeningCurvature (epsilon gap : ℝ) : ℝ :=
  epsilon ^ 2 / (2 * Real.sqrt (gap ^ 2 + epsilon ^ 2) ^ 3)

theorem hasDerivAt_smoothOpening (epsilon x : ℝ) (he : 0 < epsilon) :
    HasDerivAt (smoothOpening epsilon) (smoothOpeningSlope epsilon x) x := by
  have hpos : 0 < x ^ 2 + epsilon ^ 2 :=
    add_pos_of_nonneg_of_pos (sq_nonneg x) (sq_pos_of_pos he)
  convert ((hasDerivAt_id x).add
    ((((hasDerivAt_id x).pow 2).add_const (epsilon ^ 2)).sqrt hpos.ne')).div_const 2 using 1
  simp [smoothOpeningSlope, mul_div_mul_left]

theorem hasDerivAt_smoothOpeningSlope (epsilon x : ℝ) (he : 0 < epsilon) :
    HasDerivAt (smoothOpeningSlope epsilon) (smoothOpeningCurvature epsilon x) x := by
  have hpos : 0 < x ^ 2 + epsilon ^ 2 :=
    add_pos_of_nonneg_of_pos (sq_nonneg x) (sq_pos_of_pos he)
  convert (((hasDerivAt_id x).div
    ((((hasDerivAt_id x).pow 2).add_const (epsilon ^ 2)).sqrt hpos.ne')
    (Real.sqrt_pos.mpr hpos).ne').const_add 1).div_const 2 using 1
  simp only [smoothOpeningCurvature, id_eq, Pi.pow_apply, Nat.cast_ofNat,
    Nat.add_one_sub_one, pow_one, mul_one, one_mul]
  field_simp [(Real.sqrt_pos.mpr hpos).ne']
  nlinarith [Real.sq_sqrt hpos.le]

/-- Smoothing is conservative for clearance, including either sign of gap. -/
theorem smoothOpening_covers (epsilon gap : ℝ) :
    max 0 gap ≤ smoothOpening epsilon gap := by
  have hs : |gap| ≤ Real.sqrt (gap ^ 2 + epsilon ^ 2) :=
    Real.abs_le_sqrt (le_add_of_nonneg_right (sq_nonneg epsilon))
  change max 0 gap ≤ (gap + Real.sqrt (gap ^ 2 + epsilon ^ 2)) / 2
  apply max_le
  all_goals linarith [neg_le_abs gap, le_abs_self gap]

/-- Conservative smoothing costs at most half its width in extra translation. -/
theorem smoothOpening_overhead (epsilon gap : ℝ) (he : 0 ≤ epsilon) :
    smoothOpening epsilon gap ≤ max 0 gap + epsilon / 2 := by
  have hroot : Real.sqrt (gap ^ 2 + epsilon ^ 2) ≤
      2 * max 0 gap - gap + epsilon := by
    apply Real.sqrt_le_iff.mpr
    constructor
    all_goals nlinarith [le_max_left (0 : ℝ) gap, le_max_right (0 : ℝ) gap,
      mul_nonneg (le_max_left (0 : ℝ) gap) (sub_nonneg.mpr (le_max_right (0 : ℝ) gap)),
      mul_nonneg he (le_max_left (0 : ℝ) gap),
      mul_nonneg he (sub_nonneg.mpr (le_max_right (0 : ℝ) gap))]
  change (gap + Real.sqrt (gap ^ 2 + epsilon ^ 2)) / 2 ≤ max 0 gap + epsilon / 2
  linarith

/-- The opening command cannot amplify an instantaneous gap velocity. -/
theorem smoothOpeningSlope_bounds (epsilon gap : ℝ) (he : 0 < epsilon) :
    0 ≤ smoothOpeningSlope epsilon gap ∧ smoothOpeningSlope epsilon gap ≤ 1 := by
  have hroot : 0 < Real.sqrt (gap ^ 2 + epsilon ^ 2) :=
    Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (sq_nonneg gap) (sq_pos_of_pos he))
  have hratio : |gap / Real.sqrt (gap ^ 2 + epsilon ^ 2)| ≤ 1 := by
    rw [abs_div, abs_of_pos hroot, div_le_one hroot]
    exact Real.abs_le_sqrt (le_add_of_nonneg_right (sq_nonneg epsilon))
  constructor
  all_goals dsimp only [smoothOpeningSlope]
  all_goals linarith [(abs_le.mp hratio).1, (abs_le.mp hratio).2]

/-- The curvature gain is at most `1 / (2 epsilon)`. Its dependence on the
smoothing width is explicit, so acceleration budgets cannot hide the kink. -/
theorem smoothOpeningCurvature_bounds (epsilon gap : ℝ) (he : 0 < epsilon) :
    0 ≤ smoothOpeningCurvature epsilon gap ∧
      smoothOpeningCurvature epsilon gap ≤ 1 / (2 * epsilon) := by
  have hs : epsilon ≤ Real.sqrt (gap ^ 2 + epsilon ^ 2) :=
    Real.le_sqrt_of_sq_le (le_add_of_nonneg_left (sq_nonneg gap))
  have hpos : 0 < Real.sqrt (gap ^ 2 + epsilon ^ 2) := he.trans_le hs
  constructor
  case right =>
    rw [smoothOpeningCurvature, div_le_div_iff₀
      (mul_pos zero_lt_two (pow_pos hpos 3)) (mul_pos zero_lt_two he)]
    nlinarith [pow_le_pow_left₀ he.le hs 3]
  case left =>
    exact div_nonneg (sq_nonneg epsilon) (mul_nonneg zero_le_two (pow_nonneg hpos.le 3))

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Actual derivative of a rigid opening along a fixed unit or nonunit axis. -/
theorem hasDerivAt_smoothOpeningPath (epsilon : ℝ) (he : 0 < epsilon)
    (q u : E) (gap : ℝ → ℝ) (t rate : ℝ) (hg : HasDerivAt gap rate t) :
    HasDerivAt (fun s => q + smoothOpening epsilon (gap s) • u)
      ((smoothOpeningSlope epsilon (gap t) * rate) • u) t := by
  exact (((hasDerivAt_smoothOpening epsilon (gap t) he).comp t hg).smul_const u).const_add q

/-- A unit-axis opening never moves faster than the scalar gap command. -/
theorem smoothOpening_velocity_bound (epsilon gap rate : ℝ) (he : 0 < epsilon)
    (u : E) (hu : ‖u‖ = 1) :
    ‖(smoothOpeningSlope epsilon gap * rate) • u‖ ≤ |rate| := by
  simpa only [norm_smul, Real.norm_eq_abs, abs_mul,
    abs_of_nonneg (smoothOpeningSlope_bounds epsilon gap he).1, hu, mul_one, one_mul]
    using mul_le_mul_of_nonneg_right (smoothOpeningSlope_bounds epsilon gap he).2 (abs_nonneg rate)

/-- Actual derivative of the opening velocity field. Together with the
previous chain rule this is the second time derivative when `rate` is the
gap derivative throughout the interval. -/
theorem hasDerivAt_smoothOpeningVelocity (epsilon : ℝ) (he : 0 < epsilon)
    (u : E) (gap rate : ℝ → ℝ) (t accel : ℝ)
    (hg : HasDerivAt gap (rate t) t) (hr : HasDerivAt rate accel t) :
    HasDerivAt (fun s => (smoothOpeningSlope epsilon (gap s) * rate s) • u)
      ((smoothOpeningCurvature epsilon (gap t) * (rate t) ^ 2 +
        smoothOpeningSlope epsilon (gap t) * accel) • u) t := by
  convert ((((hasDerivAt_smoothOpeningSlope epsilon (gap t) he).comp t hg).mul hr).smul_const u)
    using 1
  simp only [pow_two, mul_assoc, Function.comp_apply]

/-- A bounded gap velocity and acceleration give the explicit bound
`|accel| + rate²/(2 epsilon)` for the opening's acceleration. -/
theorem smoothOpening_acceleration_bound (epsilon gap rate accel : ℝ)
    (he : 0 < epsilon) (u : E) (hu : ‖u‖ = 1) :
    ‖(smoothOpeningCurvature epsilon gap * rate ^ 2 +
      smoothOpeningSlope epsilon gap * accel) • u‖ ≤ |accel| + rate ^ 2 / (2 * epsilon) := by
  rw [norm_smul, Real.norm_eq_abs, hu, mul_one]
  have htriangle := abs_add_le (smoothOpeningCurvature epsilon gap * rate ^ 2)
    (smoothOpeningSlope epsilon gap * accel)
  simp only [abs_mul, abs_of_nonneg (smoothOpeningCurvature_bounds epsilon gap he).1,
    abs_of_nonneg (sq_nonneg rate), abs_of_nonneg (smoothOpeningSlope_bounds epsilon gap he).1]
    at htriangle
  have hcurv : smoothOpeningCurvature epsilon gap * rate ^ 2 ≤ rate ^ 2 / (2 * epsilon) := by
    simpa only [div_eq_mul_inv, one_mul, mul_comm] using
      mul_le_mul_of_nonneg_right (smoothOpeningCurvature_bounds epsilon gap he).2 (sq_nonneg rate)
  linarith [mul_le_mul_of_nonneg_right (smoothOpeningSlope_bounds epsilon gap he).2 (abs_nonneg accel)]

/-- The smooth command opens the actual translated subtree enclosure, not
just a scalar surrogate. The axis is fixed and the old center is radial. -/
theorem smooth_opening_clearance (epsilon : ℝ) (q x u : E) (d r R margin : ℝ)
    (hd : 0 ≤ d) (hu : ‖u‖ = 1) (hx : dist x (q + d • u) ≤ r) :
    R + margin ≤ dist (x + smoothOpening epsilon (r + R + margin - d) • u) q := by
  have hs : 0 ≤ smoothOpening epsilon (r + R + margin - d) :=
    (le_max_left _ _).trans (smoothOpening_covers epsilon (r + R + margin - d))
  refine enclosed_point_clearance
    (q + d • u + smoothOpening epsilon (r + R + margin - d) • u) _ q r R margin ?_ ?_
  case refine_2 =>
    rw [add_assoc q, ← add_smul, dist_eq_norm, add_sub_cancel_left, norm_smul,
      Real.norm_eq_abs, abs_of_nonneg (add_nonneg hd hs), hu, mul_one]
    linarith [(le_max_right (0 : ℝ) (r + R + margin - d)).trans
      (smoothOpening_covers epsilon (r + R + margin - d))]
  case refine_1 => simpa only [dist_add_right] using hx

/-- A scalar reserve of half the smoothing width suffices for the actual
rigid-translation budget. An insufficient budget must be handled separately. -/
theorem smoothOpening_budget (epsilon gap budget : ℝ) (he : 0 ≤ epsilon)
    (u : E) (hu : ‖u‖ = 1) (hb : max 0 gap + epsilon / 2 ≤ budget) :
    ‖smoothOpening epsilon gap • u‖ ≤ budget := by
  simpa only [norm_smul, Real.norm_eq_abs, hu, mul_one,
    abs_of_nonneg ((le_max_left _ _).trans (smoothOpening_covers epsilon gap))]
    using (smoothOpening_overhead epsilon gap he).trans hb

/-- The actual derivative function has the certified acceleration when the
gap's supplied rate is its actual derivative at every time. -/
theorem hasDerivAt_deriv_smoothOpeningPath (epsilon : ℝ) (he : 0 < epsilon)
    (q u : E) (gap rate : ℝ → ℝ) (t accel : ℝ)
    (hg : ∀ s, HasDerivAt gap (rate s) s) (hr : HasDerivAt rate accel t) :
    HasDerivAt (deriv (fun s => q + smoothOpening epsilon (gap s) • u))
      ((smoothOpeningCurvature epsilon (gap t) * (rate t) ^ 2 +
        smoothOpeningSlope epsilon (gap t) * accel) • u) t := by
  have heq : deriv (fun s => q + smoothOpening epsilon (gap s) • u) =
      fun s => (smoothOpeningSlope epsilon (gap s) * rate s) • u :=
    funext fun s => (hasDerivAt_smoothOpeningPath epsilon he q u gap s (rate s) (hg s)).deriv
  exact heq.symm ▸ hasDerivAt_smoothOpeningVelocity epsilon he u gap rate t accel (hg t) hr

end FractalSync.RecursiveArchitecture
