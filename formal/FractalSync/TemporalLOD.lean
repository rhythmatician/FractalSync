import FractalSync.RecursiveMotionBounds
import FractalSync.RecursiveFlightProjection
import Mathlib.Tactic.Module
import Mathlib.Tactic.Positivity

/-!
# Matched geometric LOD transitions with actual motion bounds

A level transition interpolates corresponding points, not unrelated meshes.
Theorems below bound geometric and velocity errors and identify the additional
motion introduced by a changing interpolation weight. They do not establish
continuity of visibility, rasterized colors, shadows or material attributes.
-/

namespace FractalSync.TemporalLOD

open FractalSync.RecursiveArchitecture

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Affine interpolation of two corresponding geometric points. -/
noncomputable def blend (a : ℝ) (x y : E) : E := (1 - a) • x + a • y

/-- The changing weight contributes an actual geometric velocity. -/
noncomputable def blendVelocity (a da : ℝ) (x y vx vy : E) : E :=
  blend a vx vy + da • (y - x)

/-- The second derivative contains both a weight acceleration and two mixed terms. -/
noncomputable def blendAcceleration (a da dda : ℝ) (x y vx vy ax ay : E) : E :=
  blend a ax ay + (2 * da) • (vy - vx) + dda • (y - x)

/-- The velocity expression is the actual derivative of the geometric blend. -/
theorem hasDerivAt_blend {a : ℝ → ℝ} {x y : ℝ → E} {t da : ℝ} {vx vy : E}
    (ha : HasDerivAt a da t) (hx : HasDerivAt x vx t) (hy : HasDerivAt y vy t) :
    HasDerivAt (fun u => blend (a u) (x u) (y u))
      (blendVelocity (a t) da (x t) (y t) vx vy) t := by
  convert (((hasDerivAt_const t (1 : ℝ)).sub ha).smul hx).add (ha.smul hy) using 1
  simp only [blendVelocity, blend, Pi.sub_apply]
  module

/-- The acceleration formula is the actual derivative of the carried velocity. -/
theorem hasDerivAt_blendVelocity {a da : ℝ → ℝ} {x y vx vy : ℝ → E}
    {t dda : ℝ} {ax ay : E} (ha : HasDerivAt a (da t) t)
    (hda : HasDerivAt da dda t) (hx : HasDerivAt x (vx t) t)
    (hy : HasDerivAt y (vy t) t) (hvx : HasDerivAt vx ax t)
    (hvy : HasDerivAt vy ay t) :
    HasDerivAt (fun u => blendVelocity (a u) (da u) (x u) (y u) (vx u) (vy u))
      (blendAcceleration (a t) (da t) dda (x t) (y t) (vx t) (vy t) ax ay) t := by
  convert (hasDerivAt_blend ha hvx hvy).add (hda.smul (hy.sub hx)) using 1
  simp only [blendAcceleration, blendVelocity, blend, Pi.sub_apply]
  module

/-- A globally differentiable weight and two certified curves give certified
motion at every transition time, including endpoints. -/
noncomputable def blendMotion (a : MotionCurve ℝ) (x y : MotionCurve E) : MotionCurve E where
  position t := blend (a.position t) (x.position t) (y.position t)
  velocity t := blendVelocity (a.position t) (a.velocity t)
    (x.position t) (y.position t) (x.velocity t) (y.velocity t)
  acceleration t := blendAcceleration (a.position t) (a.velocity t) (a.acceleration t)
    (x.position t) (y.position t) (x.velocity t) (y.velocity t)
    (x.acceleration t) (y.acceleration t)
  hasVelocity t := hasDerivAt_blend (a.hasVelocity t) (x.hasVelocity t) (y.hasVelocity t)
  hasAcceleration t := hasDerivAt_blendVelocity (a.hasVelocity t) (a.hasAcceleration t)
    (x.hasVelocity t) (y.hasVelocity t) (x.hasAcceleration t) (y.hasAcceleration t)

/-- Subtracting a common reference commutes with affine blending. -/
theorem blend_sub (a : ℝ) (x y z : E) : blend a x y - z = blend a (x - z) (y - z) := by
  unfold blend
  module

/-- Convex interpolation retains a convex combination of the endpoint errors. -/
theorem norm_blend_le {a : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (x y : E) :
    ‖blend a x y‖ ≤ (1 - a) * ‖x‖ + a * ‖y‖ := by
  simpa only [blend, norm_smul, Real.norm_eq_abs, abs_of_nonneg ha0,
    abs_of_nonneg (sub_nonneg.mpr ha1)] using norm_add_le ((1-a) • x) (a • y)

/-- Common point correspondence is the evidence needed for geometric crossfade fidelity. -/
theorem blend_error_bound {a ec ef : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1)
    (x y z : E) (hx : ‖x - z‖ ≤ ec) (hy : ‖y - z‖ ≤ ef) :
    ‖blend a x y - z‖ ≤ (1 - a) * ec + a * ef := by
  rw [blend_sub]
  exact (norm_blend_le ha0 ha1 _ _).trans (add_le_add
    (mul_le_mul_of_nonneg_left hx (sub_nonneg.mpr ha1))
    (mul_le_mul_of_nonneg_left hy ha0))

/-- A common tolerance is preserved throughout a matched geometric transition. -/
theorem blend_error_le {a e : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1)
    (x y z : E) (hx : ‖x - z‖ ≤ e) (hy : ‖y - z‖ ≤ e) :
    ‖blend a x y - z‖ ≤ e := by
  nlinarith [blend_error_bound ha0 ha1 x y z hx hy]

/-- A changing blend weight contributes at most `|da|` times the point mismatch. -/
theorem blendVelocity_error_bound {a da vc vf d : ℝ}
    (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (x y vx vy v : E)
    (hx : ‖vx - v‖ ≤ vc) (hy : ‖vy - v‖ ≤ vf) (hxy : ‖y - x‖ ≤ d) :
    ‖blendVelocity a da x y vx vy - v‖ ≤
      (1 - a) * vc + a * vf + |da| * d := by
  rw [blendVelocity, add_sub_right_comm]
  refine (norm_add_le _ _).trans (add_le_add (blend_error_bound ha0 ha1 vx vy v hx hy) ?_)
  simpa only [norm_smul, Real.norm_eq_abs] using mul_le_mul_of_nonneg_left hxy (abs_nonneg da)

/-- Acceleration is controlled by endpoint acceleration errors, velocity mismatch
and point mismatch. A short transition can therefore have a large motion cost. -/
theorem blendAcceleration_error_bound {a da dda ac af dv d : ℝ}
    (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (x y vx vy ax ay v : E)
    (hx : ‖ax - v‖ ≤ ac) (hy : ‖ay - v‖ ≤ af)
    (hv : ‖vy - vx‖ ≤ dv) (hxy : ‖y - x‖ ≤ d) :
    ‖blendAcceleration a da dda x y vx vy ax ay - v‖ ≤
      (1 - a) * ac + a * af + 2 * |da| * dv + |dda| * d := by
  rw [blendAcceleration, add_sub_right_comm, add_sub_right_comm]
  refine (norm_add_le _ _).trans (add_le_add ((norm_add_le _ _).trans
    (add_le_add (blend_error_bound ha0 ha1 ax ay v hx hy) ?_)) ?_)
  · simpa only [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg (show (0 : ℝ) ≤ 2 by norm_num)] using
      mul_le_mul_of_nonneg_left hv (mul_nonneg (show (0 : ℝ) ≤ 2 by norm_num) (abs_nonneg da))
  · simpa only [norm_smul, Real.norm_eq_abs] using mul_le_mul_of_nonneg_left hxy (abs_nonneg dda)

/-- Linear camera coordinates commute with geometric blending. -/
theorem map_blend {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    (P : E →L[ℝ] F) (a : ℝ) (x y : E) : P (blend a x y) = blend a (P x) (P y) := by
  simp only [blend, map_add, map_smul]

/-- Positive near-plane certificates survive convex geometric interpolation. -/
theorem blend_depth_lower (Z : E →L[ℝ] ℝ) {a delta : ℝ}
    (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (x y : E)
    (hx : delta ≤ Z x) (hy : delta ≤ Z y) : delta ≤ Z (blend a x y) := by
  simp only [blend, map_add, map_smul, smul_eq_mul]
  nlinarith [mul_nonneg (sub_nonneg.mpr ha1) (sub_nonneg.mpr hx),
    mul_nonneg ha0 (sub_nonneg.mpr hy)]

/-- The actual perspective projection of a matched blend stays within the
endpoint geometric error budget, with its near-plane domain proved from endpoints. -/
theorem projected_blend_error {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    (H : E →L[ℝ] F) (Z : E →L[ℝ] ℝ) (hH : ‖H‖ ≤ 1) (hZ : ‖Z‖ ≤ 1)
    (f : ℝ) {a delta M ec ef : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1)
    (hd : 0 < delta) (x y z : E) (hx : delta ≤ Z x) (hy : delta ≤ Z y)
    (hz : delta ≤ Z z) (hM : ‖H z‖ ≤ M) (hec : ‖x - z‖ ≤ ec) (hef : ‖y - z‖ ≤ ef) :
    ‖FractalSync.RecursiveFlight.pinhole f (H (blend a x y)) (Z (blend a x y)) -
      FractalSync.RecursiveFlight.pinhole f (H z) (Z z)‖ ≤
      (|f| / delta + |f| * M / delta ^ 2) * ((1 - a) * ec + a * ef) := by
  exact FractalSync.RecursiveFlight.pinhole_error_of_world_error H Z hH hZ f
    (blend a x y) z hd (blend_depth_lower Z ha0 ha1 x y hx hy) hz hM
    (blend_error_bound ha0 ha1 x y z hec hef)

/-- A certified blend has an actual projected velocity at every positive-depth
transition time. This includes the weight-rate contribution, not just endpoint velocities. -/
theorem hasDerivAt_projected_blend {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    (H : E →L[ℝ] F) (Z : E →L[ℝ] ℝ) (f : ℝ)
    (a : MotionCurve ℝ) (x y : MotionCurve E) (t : ℝ)
    (hz : Z ((blendMotion a x y).position t) ≠ 0) :
    HasDerivAt (fun u => FractalSync.RecursiveFlight.pinhole f
      (H ((blendMotion a x y).position u)) (Z ((blendMotion a x y).position u)))
      (FractalSync.RecursiveFlight.pinholeVelocity f
        (H ((blendMotion a x y).position t)) (Z ((blendMotion a x y).position t))
        (H ((blendMotion a x y).velocity t)) (Z ((blendMotion a x y).velocity t))) t := by
  exact FractalSync.RecursiveFlight.hasDerivAt_pinhole f
    (H.hasFDerivAt.comp_hasDerivAt t ((blendMotion a x y).hasVelocity t))
    (Z.hasFDerivAt.comp_hasDerivAt t ((blendMotion a x y).hasVelocity t)) hz

end FractalSync.TemporalLOD
