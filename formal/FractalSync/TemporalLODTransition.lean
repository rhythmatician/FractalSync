import FractalSync.TemporalLOD
import FractalSync.TemporalLODHysteresis
import Mathlib.Topology.Piecewise
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.ContDiff.Operations

/-!
# An explicit finite-duration geometric LOD transition

The schedule holds at zero, follows a quintic smoothstep, then holds at one.
Its carried first and second derivatives are proved at the joins as well as
inside the transition. Rescaling time exposes explicit duration-dependent
velocity and acceleration budgets. These statements concern corresponding
geometric points and do not certify raster or occlusion continuity.
-/

namespace FractalSync.TemporalLODTransition

open FractalSync.RecursiveArchitecture FractalSync.TemporalLOD
open Set
open scoped NNReal

variable {E : Type*}

/-- Join two time functions at a shared endpoint. -/
noncomputable def join (a : ℝ) (f g : ℝ → E) (t : ℝ) : E :=
  if t ≤ a then f t else g t

/-- Endpoint agreement makes the right piece valid on its closed half-line. -/
theorem join_eq_of_ge (a : ℝ) (f g : ℝ → E) (hfg : f a = g a) {t : ℝ}
    (ht : a ≤ t) : join a f g t = g t := by
  unfold join
  exact ite_eq_right_iff.mpr (fun h => (congrArg f (le_antisymm h ht)).trans
    (hfg.trans (congrArg g (le_antisymm h ht).symm)))

variable [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Matching values and first derivatives glue to a genuine derivative at the join. -/
theorem hasDerivAt_join_at {a : ℝ} {f g : ℝ → E} {v : E}
    (hf : HasDerivAt f v a) (hg : HasDerivAt g v a) (hfg : f a = g a) :
    HasDerivAt (join a f g) v a := by
  have hleft : HasDerivWithinAt (join a f g) v (Iic a) a :=
    hf.hasDerivWithinAt.congr (fun _ ht => if_pos ht) (if_pos le_rfl)
  have hright : HasDerivWithinAt (join a f g) v (Ici a) a :=
    hg.hasDerivWithinAt.congr (fun _ ht => join_eq_of_ge a f g hfg ht)
      (join_eq_of_ge a f g hfg le_rfl)
  simpa only [Iic_union_Ici, hasDerivWithinAt_univ] using hleft.union hright

/-- A matched pair of derivative functions is the actual derivative of a joined curve. -/
theorem hasDerivAt_join {a : ℝ} {f g vf vg : ℝ → E}
    (hf : ∀ t, HasDerivAt f (vf t) t) (hg : ∀ t, HasDerivAt g (vg t) t)
    (hfg : f a = g a) (hv : vf a = vg a) (t : ℝ) :
    HasDerivAt (join a f g) (join a vf vg t) t := by
  rcases lt_trichotomy t a with hlt | rfl | hgt
  case inr.inl =>
    rw [show join t vf vg t = vf t from if_pos le_rfl]
    exact hasDerivAt_join_at (hf t) (hv.symm ▸ hg t) hfg
  case inl =>
    rw [show join a vf vg t = vf t from if_pos hlt.le]
    exact (hf t).congr_of_eventuallyEq ((eventually_lt_nhds hlt).mono
      (fun _ ht => if_pos ht.le))
  case inr.inr =>
    rw [show join a vf vg t = vg t from if_neg (not_le.mpr hgt)]
    exact (hg t).congr_of_eventuallyEq ((eventually_gt_nhds hgt).mono
      (fun _ ht => if_neg (not_le.mpr ht)))

/-- Join two actual motion curves whose position, velocity and acceleration match. -/
noncomputable def joinMotion (a : ℝ) (x y : MotionCurve E)
    (hp : x.position a = y.position a) (hv : x.velocity a = y.velocity a)
    (ha : x.acceleration a = y.acceleration a) : MotionCurve E where
  position := join a x.position y.position
  velocity := join a x.velocity y.velocity
  acceleration := join a x.acceleration y.acceleration
  hasVelocity := hasDerivAt_join x.hasVelocity y.hasVelocity hp hv
  hasAcceleration := hasDerivAt_join x.hasAcceleration y.hasAcceleration hv ha

/-- The usual quintic smoothstep polynomial and its actual first two derivatives. -/
noncomputable def quinticMotion : MotionCurve ℝ where
  position t := 6 * t ^ 5 - 15 * t ^ 4 + 10 * t ^ 3
  velocity t := 30 * t ^ 4 - 60 * t ^ 3 + 30 * t ^ 2
  acceleration t := 120 * t ^ 3 - 180 * t ^ 2 + 60 * t
  hasVelocity t := by
    convert ((((hasDerivAt_id t).pow 5).const_mul 6).sub
      (((hasDerivAt_id t).pow 4).const_mul 15)).add
      (((hasDerivAt_id t).pow 3).const_mul 10) using 1
    simp only [id_eq]
    ring
  hasAcceleration t := by
    convert ((((hasDerivAt_id t).pow 4).const_mul 30).sub
      (((hasDerivAt_id t).pow 3).const_mul 60)).add
      (((hasDerivAt_id t).pow 2).const_mul 30) using 1
    simp only [id_eq]
    ring

/-- Stop the polynomial exactly at one, matching its first two derivatives. -/
private noncomputable def stoppedQuintic : MotionCurve ℝ :=
  joinMotion 1 quinticMotion (constantMotion 1)
    (by norm_num [quinticMotion, constantMotion])
    (by norm_num [quinticMotion, constantMotion])
    (by norm_num [quinticMotion, constantMotion])

/-- A globally twice differentiable finite-duration schedule: constant zero before
zero, quintic smoothstep between zero and one, constant one thereafter. -/
noncomputable def unitTransition : MotionCurve ℝ :=
  joinMotion 0 (constantMotion 0) stoppedQuintic
    (by norm_num [stoppedQuintic, joinMotion, join, quinticMotion, constantMotion])
    (by norm_num [stoppedQuintic, joinMotion, join, quinticMotion, constantMotion])
    (by norm_num [stoppedQuintic, joinMotion, join, quinticMotion, constantMotion])

/-- The polynomial velocity is a square times a nonnegative constant. -/
theorem quintic_velocity_factor (t : ℝ) :
    quinticMotion.velocity t = 30 * (t * (1 - t)) ^ 2 := by
  simp only [quinticMotion]
  ring

/-- The quintic transition has the sharp unit-duration speed bound `15/8`. -/
theorem quintic_velocity_bounds {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    0 ≤ quinticMotion.velocity t ∧ quinticMotion.velocity t ≤ 15 / 8 := by
  rw [quintic_velocity_factor]
  have hq0 : 0 ≤ t * (1 - t) := mul_nonneg ht0 (sub_nonneg.mpr ht1)
  have hq1 : t * (1 - t) ≤ 1 / 4 := by nlinarith [sq_nonneg (t - 1 / 2)]
  constructor <;> nlinarith [sq_nonneg (t * (1 - t)), mul_self_le_mul_self hq0 hq1]

/-- A factorization useful for bounding transition acceleration. -/
theorem quintic_acceleration_factor (t : ℝ) :
    quinticMotion.acceleration t = 60 * (t * (1 - t)) * (1 - 2 * t) := by
  simp only [quinticMotion]
  ring

/-- A conservative unit-duration acceleration budget; sharpness is not asserted. -/
theorem quintic_acceleration_bound {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    |quinticMotion.acceleration t| ≤ 15 := by
  have hq0 : 0 ≤ t * (1 - t) := mul_nonneg ht0 (sub_nonneg.mpr ht1)
  have hq1 : t * (1 - t) ≤ 1 / 4 := by nlinarith [sq_nonneg (t - 1 / 2)]
  have hfactor : |1 - 2 * t| ≤ 1 := abs_le.mpr ⟨by linarith, by linarith⟩
  rw [quintic_acceleration_factor, abs_mul, abs_mul, abs_of_nonneg hq0]
  norm_num only
  nlinarith [mul_le_mul_of_nonneg_left hfactor hq0]

/-- The underlying quintic is monotone because its actual derivative is nonnegative. -/
theorem quintic_position_monotone : Monotone quinticMotion.position := by
  apply monotone_of_hasDerivAt_nonneg quinticMotion.hasVelocity
  intro t
  rw [quintic_velocity_factor]
  positivity

/-- The polynomial stays between its endpoints on the unit transition interval. -/
theorem quintic_position_bounds {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    0 ≤ quinticMotion.position t ∧ quinticMotion.position t ≤ 1 := by
  convert And.intro (quintic_position_monotone ht0) (quintic_position_monotone ht1) using 1
  all_goals norm_num [quinticMotion]

/-- Global normalized position, speed and acceleration budgets, including both joins. -/
theorem unitTransition_bounds (t : ℝ) :
    0 ≤ unitTransition.position t ∧ unitTransition.position t ≤ 1 ∧
    0 ≤ unitTransition.velocity t ∧ unitTransition.velocity t ≤ 15 / 8 ∧
    |unitTransition.acceleration t| ≤ 15 := by
  by_cases ht0 : t ≤ 0
  · norm_num [unitTransition, joinMotion, join, ht0, constantMotion]
  · by_cases ht1 : t ≤ 1
    · simp only [unitTransition, joinMotion, join, ht0, if_false, stoppedQuintic, ht1, if_true]
      exact ⟨(quintic_position_bounds (not_le.mp ht0).le ht1).1,
        (quintic_position_bounds (not_le.mp ht0).le ht1).2,
        (quintic_velocity_bounds (not_le.mp ht0).le ht1).1,
        (quintic_velocity_bounds (not_le.mp ht0).le ht1).2,
        quintic_acceleration_bound (not_le.mp ht0).le ht1⟩
    · norm_num [unitTransition, joinMotion, join, stoppedQuintic, ht0, ht1, constantMotion]

/-- Translate and dilate a certified motion curve's clock, retaining both chain rules. -/
noncomputable def rescaleTime (start duration : ℝ) (x : MotionCurve E) : MotionCurve E where
  position t := x.position ((t - start) / duration)
  velocity t := (1 / duration) • x.velocity ((t - start) / duration)
  acceleration t := (1 / duration ^ 2) • x.acceleration ((t - start) / duration)
  hasVelocity t := (x.hasVelocity ((t - start) / duration)).scomp t
    (((hasDerivAt_id t).sub_const start).div_const duration)
  hasAcceleration t := by
    convert ((x.hasAcceleration ((t - start) / duration)).scomp t
      (((hasDerivAt_id t).sub_const start).div_const duration)).const_smul (1 / duration) using 1
    simp [smul_smul, pow_two]

/-- The transition starts at `start` and lasts `duration` when the duration is positive. -/
noncomputable def transition (start duration : ℝ) : MotionCurve ℝ :=
  rescaleTime start duration unitTransition

/-- Global schedule bounds expose the cost of reducing transition duration. -/
theorem transition_bounds (start duration t : ℝ) (hT : 0 < duration) :
    0 ≤ (transition start duration).position t ∧
    (transition start duration).position t ≤ 1 ∧
    |(transition start duration).velocity t| ≤ 15 / 8 / duration ∧
    |(transition start duration).acceleration t| ≤ 15 / duration ^ 2 := by
  have hb := unitTransition_bounds ((t - start) / duration)
  refine ⟨hb.1, hb.2.1, ?_, ?_⟩
  · simp only [transition, rescaleTime, smul_eq_mul, abs_mul,
      abs_of_nonneg (one_div_nonneg.mpr hT.le), abs_of_nonneg hb.2.2.1]
    simpa only [div_eq_mul_inv, one_mul, mul_one, mul_comm] using
      mul_le_mul_of_nonneg_left hb.2.2.2.1 (one_div_nonneg.mpr hT.le)
  · simp only [transition, rescaleTime, smul_eq_mul, abs_mul,
      abs_of_nonneg (one_div_nonneg.mpr (sq_nonneg duration))]
    simpa only [div_eq_mul_inv, one_mul, mul_one, mul_comm] using
      mul_le_mul_of_nonneg_left hb.2.2.2.2 (one_div_nonneg.mpr (sq_nonneg duration))

/-- Before the normalized transition, position and both derivatives are exactly zero. -/
theorem unitTransition_before {t : ℝ} (ht : t ≤ 0) :
    unitTransition.position t = 0 ∧ unitTransition.velocity t = 0 ∧
    unitTransition.acceleration t = 0 := by
  simp [unitTransition, joinMotion, join, ht, constantMotion]

/-- After the normalized transition, the weight is exactly one and both derivatives vanish. -/
theorem unitTransition_after {t : ℝ} (ht : 1 ≤ t) :
    unitTransition.position t = 1 ∧ unitTransition.velocity t = 0 ∧
    unitTransition.acceleration t = 0 := by
  have ht0 : ¬ t ≤ 0 := by linarith
  rcases eq_or_lt_of_le ht with rfl | hgt
  · norm_num [unitTransition, joinMotion, join, stoppedQuintic, quinticMotion, constantMotion]
  · simp [unitTransition, joinMotion, join, stoppedQuintic, constantMotion, ht0, not_le.mpr hgt]

/-- Before the requested start time, the real-time weight and its derivatives vanish. -/
theorem transition_before (start duration t : ℝ) (hT : 0 < duration) (ht : t ≤ start) :
    (transition start duration).position t = 0 ∧ (transition start duration).velocity t = 0 ∧
    (transition start duration).acceleration t = 0 := by
  have hb := unitTransition_before
    (div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr ht) hT.le)
  simp [transition, rescaleTime, hb.1, hb.2.1, hb.2.2]

/-- At and after the end time, the real-time weight is exactly one and its derivatives vanish. -/
theorem transition_after (start duration t : ℝ) (hT : 0 < duration)
    (ht : start + duration ≤ t) :
    (transition start duration).position t = 1 ∧ (transition start duration).velocity t = 0 ∧
    (transition start duration).acceleration t = 0 := by
  have hb := unitTransition_after ((le_div_iff₀ hT).2 (by linarith : 1 * duration ≤ t - start))
  simp [transition, rescaleTime, hb.1, hb.2.1, hb.2.2]

/-- The held blend agrees exactly with the coarse curve through acceleration before its start. -/
theorem blend_transition_before (start duration t : ℝ) (hT : 0 < duration)
    (ht : t ≤ start) (x y : MotionCurve E) :
    (blendMotion (transition start duration) x y).position t = x.position t ∧
    (blendMotion (transition start duration) x y).velocity t = x.velocity t ∧
    (blendMotion (transition start duration) x y).acceleration t = x.acceleration t := by
  have hb := transition_before start duration t hT ht
  simp [blendMotion, blendVelocity, blendAcceleration, blend, hb.1, hb.2.1, hb.2.2]

/-- The completed blend agrees exactly with the fine curve through acceleration. -/
theorem blend_transition_after (start duration t : ℝ) (hT : 0 < duration)
    (ht : start + duration ≤ t) (x y : MotionCurve E) :
    (blendMotion (transition start duration) x y).position t = y.position t ∧
    (blendMotion (transition start duration) x y).velocity t = y.velocity t ∧
    (blendMotion (transition start duration) x y).acceleration t = y.acceleration t := by
  have hb := transition_after start duration t hT ht
  simp [blendMotion, blendVelocity, blendAcceleration, blend, hb.1, hb.2.1, hb.2.2]

/-- The extra velocity error introduced by the finite-duration blend is at most
`15*d/(8*duration)`, where `d` bounds corresponding-point disagreement. -/
theorem transition_velocity_error (start duration t V d : ℝ) (hT : 0 < duration)
    (x y z : MotionCurve E) (hx : ‖x.velocity t - z.velocity t‖ ≤ V)
    (hy : ‖y.velocity t - z.velocity t‖ ≤ V)
    (hxy : ‖y.position t - x.position t‖ ≤ d) :
    ‖(blendMotion (transition start duration) x y).velocity t - z.velocity t‖ ≤
      V + (15 / 8 / duration) * d := by
  have hb := transition_bounds start duration t hT
  refine (blendVelocity_error_bound hb.1 hb.2.1
    (x.position t) (y.position t) (x.velocity t) (y.velocity t) (z.velocity t) hx hy hxy).trans ?_
  nlinarith [mul_le_mul_of_nonneg_right hb.2.2.1 ((norm_nonneg _).trans hxy)]

/-- Acceleration error has a velocity-mismatch term scaling as `1/duration`
and a position-mismatch term scaling as `1/duration^2`. -/
theorem transition_acceleration_error (start duration t A dv d : ℝ) (hT : 0 < duration)
    (x y z : MotionCurve E) (hx : ‖x.acceleration t - z.acceleration t‖ ≤ A)
    (hy : ‖y.acceleration t - z.acceleration t‖ ≤ A)
    (hv : ‖y.velocity t - x.velocity t‖ ≤ dv)
    (hxy : ‖y.position t - x.position t‖ ≤ d) :
    ‖(blendMotion (transition start duration) x y).acceleration t - z.acceleration t‖ ≤
      A + 2 * (15 / 8 / duration) * dv + (15 / duration ^ 2) * d := by
  have hb := transition_bounds start duration t hT
  refine (blendAcceleration_error_bound hb.1 hb.2.1
    (x.position t) (y.position t) (x.velocity t) (y.velocity t)
    (x.acceleration t) (y.acceleration t) (z.acceleration t) hx hy hv hxy).trans ?_
  nlinarith [mul_le_mul_of_nonneg_right hb.2.2.1 ((norm_nonneg _).trans hv),
    mul_le_mul_of_nonneg_right hb.2.2.2 ((norm_nonneg _).trans hxy)]

omit [NormedSpace ℝ E] in
/-- Matching endpoint values preserve continuity when two time functions are joined. -/
theorem continuous_join (a : ℝ) (f g : ℝ → E) (hf : Continuous f) (hg : Continuous g)
    (hfg : f a = g a) : Continuous (join a f g) := by
  refine hf.if ?_ hg
  simpa only [show {x : ℝ | x ≤ a} = Iic a from rfl, frontier_Iic, mem_singleton_iff,
    forall_eq] using hfg

/-- The actual second derivative is continuous, including both transition joins. -/
theorem continuous_unitTransition_acceleration : Continuous unitTransition.acceleration := by
  change Continuous (join 0 (fun _ => 0) (join 1 quinticMotion.acceleration (fun _ => 0)))
  refine continuous_join 0 _ _ continuous_const ?_ ?_
  · exact continuous_join 1 _ _
      (show Continuous (fun t : ℝ => 120 * t ^ 3 - 180 * t ^ 2 + 60 * t) from by fun_prop)
      continuous_const (by norm_num [quinticMotion])
  · norm_num [join, quinticMotion]

/-- An actual second-derivative witness with continuous acceleration gives a `C²` curve. -/
theorem contDiff_motion_two (x : MotionCurve E) (ha : Continuous x.acceleration) :
    ContDiff ℝ 2 x.position := by
  have hv : deriv x.position = x.velocity := funext (fun t => (x.hasVelocity t).deriv)
  have hac : deriv x.velocity = x.acceleration := funext (fun t => (x.hasAcceleration t).deriv)
  rw [show (2 : WithTop ℕ∞) = 1 + 1 from rfl, contDiff_succ_iff_deriv, hv,
    contDiff_one_iff_deriv, hac]
  refine ⟨fun t => (x.hasVelocity t).differentiableAt, ?_,
    fun t => (x.hasAcceleration t).differentiableAt, ha⟩
  simp

/-- The complete held schedule is `C²`, rather than only smooth in its interior. -/
theorem contDiff_unitTransition : ContDiff ℝ 2 unitTransition.position :=
  contDiff_motion_two unitTransition continuous_unitTransition_acceleration

/-- Time translation and dilation preserve continuity of the actual acceleration. -/
theorem continuous_transition_acceleration (start duration : ℝ) :
    Continuous (transition start duration).acceleration :=
  (continuous_unitTransition_acceleration.comp
    ((continuous_id.sub continuous_const).div_const duration)).const_smul (1 / duration ^ 2)

/-- The finite-duration schedule is `C²` at its requested start and finish as well. -/
theorem contDiff_transition (start duration : ℝ) :
    ContDiff ℝ 2 (transition start duration).position :=
  contDiff_motion_two (transition start duration) (continuous_transition_acceleration start duration)

/-- The normalized speed bound is attained at the transition midpoint. -/
theorem unitTransition_speed_bound_attained : unitTransition.velocity (1 / 2) = 15 / 8 := by
  norm_num [unitTransition, stoppedQuintic, joinMotion, join, quinticMotion, constantMotion]

/-- Blending two `C²` motion curves with the held schedule is itself `C²` globally. -/
theorem contDiff_transition_blend (start duration : ℝ) (x y : MotionCurve E)
    (hx : Continuous x.acceleration) (hy : Continuous y.acceleration) :
    ContDiff ℝ 2 (blendMotion (transition start duration) x y).position := by
  exact ((contDiff_const.sub (contDiff_transition start duration)).smul
    (contDiff_motion_two x hx)).add ((contDiff_transition start duration).smul
      (contDiff_motion_two y hy))

/-- Choosing a duration within the noise-adjusted hysteresis dwell budget prevents
an actual reverse switch from interrupting a still-running transition. -/
theorem transition_finishes_before_reverse {signal measured : ℝ → ℝ} {L : ℝ≥0}
    (hL : LipschitzWith L signal) (hLp : 0 < (L : ℝ)) {s t duration noise low high : ℝ}
    (hst : s ≤ t) (hbudget : (L : ℝ) * duration ≤ high - low - 2 * noise)
    (hs : |measured s - signal s| ≤ noise) (ht : |measured t - signal t| ≤ noise)
    (q : FractalSync.TemporalLODHysteresis.Detail)
    (hfirst : FractalSync.TemporalLODHysteresis.step low high (measured s) q ≠ q)
    (hsecond : FractalSync.TemporalLODHysteresis.step low high (measured t)
      (FractalSync.TemporalLODHysteresis.step low high (measured s) q) ≠
      FractalSync.TemporalLODHysteresis.step low high (measured s) q) :
    s + duration ≤ t := by
  have hd := FractalSync.TemporalLODHysteresis.successive_switches_dwell
    hL hLp hst hs ht q hfirst hsecond
  have hduration : duration ≤ (high - low - 2 * noise) / (L : ℝ) :=
    (le_div_iff₀ hLp).2 (by simpa only [mul_comm] using hbudget)
  linarith

/-- Exact compatibility between an allowed transition-induced speed `J` and a
noise-adjusted hysteresis gap. This is feasibility for the proved sufficient
budgets, not a necessary condition for every possible interpolation scheme. -/
theorem transition_duration_feasible_iff {d J L gap : ℝ}
    (hd : 0 < d) (hJ : 0 < J) (hL : 0 < L) :
    (∃ T : ℝ, 0 < T ∧ (15 / 8 / T) * d ≤ J ∧ L * T ≤ gap) ↔
      (15 / 8) * d * L ≤ J * gap := by
  constructor
  case mpr =>
    intro h
    refine ⟨(15 / 8 * d) / J, by positivity, ?_, ?_⟩
    · field_simp
      rfl
    · rw [← mul_div_assoc]
      exact (div_le_iff₀ hJ).2 (by nlinarith)
  case mp =>
    rintro ⟨T, hT, hspeed, hgap⟩
    have hv : 15 / 8 * d ≤ J * T := (div_le_iff₀ hT).1
      (by simpa only [div_mul_eq_mul_div] using hspeed)
    nlinarith [mul_le_mul_of_nonneg_right hv hL.le, mul_le_mul_of_nonneg_left hgap hJ.le]

end FractalSync.TemporalLODTransition
