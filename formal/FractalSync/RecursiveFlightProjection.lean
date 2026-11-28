import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Module
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
# Perspective and similarity contracts for prospective recursive 3D flight

Issue #283 research only. A pinhole point has transverse coordinates in an
arbitrary real normed space and a separate depth; choose a two-dimensional
Euclidean transverse space for the ordinary three-dimensional camera.

These are exact real geometric statements. They neither identify a perceptual
metric nor certify visibility, occlusion, floating-point rendering or frame time.
-/

namespace FractalSync.RecursiveFlight

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Pinhole projection with fixed focal length, defined algebraically at all depths.
Physical uses below explicitly require a positive near plane. -/
noncomputable def pinhole (f : ℝ) (u : E) (z : ℝ) : E := (f / z) • u

/-- A near-plane and transverse-size bound give a quantitative screen-space
error certificate. Both points must remain on the visible side of the near plane. -/
theorem pinhole_error_bound (f : ℝ) (u v : E) {z w delta M : ℝ}
    (hd : 0 < delta) (hz : delta ≤ z) (hw : delta ≤ w) (hv : ‖v‖ ≤ M) :
    ‖pinhole f u z - pinhole f v w‖ ≤
      |f| * (‖u - v‖ / delta + M * |z - w| / delta ^ 2) := by
  have hz0 : 0 < z := hd.trans_le hz
  have hw0 : 0 < w := hd.trans_le hw
  have hsplit : pinhole f u z - pinhole f v w =
      (f / z) • (u - v) + (f / z - f / w) • v := by
    unfold pinhole
    module
  have hcoef : |f / z| ≤ |f| / delta := by
    simpa only [abs_div, abs_of_pos hz0] using
      div_le_div_of_nonneg_left (abs_nonneg f) hd hz
  have hdiff : f / z - f / w = f * (w - z) / (z * w) := by
    field_simp
  have hprod : delta ^ 2 ≤ z * w := by
    simpa only [pow_two] using mul_le_mul hz hw hd.le hz0.le
  have hdiffbound : |f / z - f / w| ≤ |f| * |z - w| / delta ^ 2 := by
    simpa only [hdiff, abs_div, abs_mul, abs_of_pos hz0, abs_of_pos hw0,
      abs_sub_comm] using div_le_div_of_nonneg_left
        (mul_nonneg (abs_nonneg f) (abs_nonneg (w - z))) (sq_pos_of_pos hd) hprod
  have hnorm : ‖pinhole f u z - pinhole f v w‖ ≤
      |f / z| * ‖u - v‖ + |f / z - f / w| * ‖v‖ := by
    simpa only [hsplit, norm_smul, Real.norm_eq_abs] using
      norm_add_le ((f / z) • (u - v)) ((f / z - f / w) • v)
  have hbound := hnorm.trans (add_le_add
    (mul_le_mul_of_nonneg_right hcoef (norm_nonneg (u - v)))
    (mul_le_mul hdiffbound hv (norm_nonneg v)
      (div_nonneg (mul_nonneg (abs_nonneg f) (abs_nonneg (z - w))) (sq_nonneg delta))))
  convert hbound using 1
  ring

/-- A common geometric error budget gives an explicit pixel-space multiplier.
This is suitable for substituting a certified recursive tail bound for `eta`. -/
theorem pinhole_error_of_geometric_error (f : ℝ) (u v : E) {z w delta M eta : ℝ}
    (hd : 0 < delta) (hz : delta ≤ z) (hw : delta ≤ w) (hv : ‖v‖ ≤ M)
    (huv : ‖u - v‖ ≤ eta) (hzw : |z - w| ≤ eta) :
    ‖pinhole f u z - pinhole f v w‖ ≤
      (|f| / delta + |f| * M / delta ^ 2) * eta := by
  have hM : 0 ≤ M := (norm_nonneg v).trans hv
  have hbound := (pinhole_error_bound f u v hd hz hw hv).trans
    (mul_le_mul_of_nonneg_left (add_le_add
      (div_le_div_of_nonneg_right huv hd.le)
      (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hzw hM)
        (sq_nonneg delta))) (abs_nonneg f))
  convert hbound using 1
  ring

/-- Positive depth without a uniform near plane admits arbitrarily large
projection amplification, even with zero depth error. -/
theorem no_uniform_pinhole_bound (L : ℝ) (hL : 0 ≤ L) :
    ∃ z : ℝ, 0 < z ∧
      L * |(1 : ℝ) - 0| < |pinhole 1 (1 : ℝ) z - pinhole 1 0 z| := by
  refine ⟨1 / (L + 1), one_div_pos.mpr (add_pos_of_nonneg_of_pos hL zero_lt_one), ?_⟩
  simp [pinhole, one_div, abs_of_nonneg (add_nonneg hL zero_le_one)]

/-- Uniform rescaling of camera-relative transverse coordinates and depth leaves
pinhole projection unchanged. Positive scales are the physical specialization. -/
theorem pinhole_scale (f : ℝ) (u : E) (z : ℝ) {s : ℝ} (hs : s ≠ 0) :
    pinhole f (s • u) (s * z) = pinhole f u z := by
  simp only [pinhole, smul_smul, div_mul_eq_mul_div, mul_comm f s, mul_div_mul_left f z hs]

/-- Common world/camera translations cancel before perspective projection. -/
theorem relative_similarity (s : ℝ) (x c b : E) :
    (s • x + b) - (s • c + b) = s • (x - c) := by
  module

/-- A similarity rebase of both scene and camera preserves each projected point.
Coordinates here are already expressed in the common camera orientation. -/
theorem pinhole_camera_rebase (f : ℝ) (x c b : E) (z cz bz : ℝ)
    {s : ℝ} (hs : s ≠ 0) :
    pinhole f ((s • x + b) - (s • c + b))
      ((s * z + bz) - (s * cz + bz)) = pinhole f (x - c) (z - cz) := by
  simpa only [add_sub_add_right_eq_sub, ← mul_sub, ← smul_sub] using
    pinhole_scale f (x - c) (z - cz) hs

/-- The exact image velocity of a point with transverse velocity `du` and depth
velocity `dz`. This includes the perspective contribution from changing depth. -/
noncomputable def pinholeVelocity (f : ℝ) (u : E) (z : ℝ) (du : E) (dz : ℝ) : E :=
  (f / z) • du - (f * dz / z ^ 2) • u

/-- The velocity expression is the actual derivative of the pinhole image,
not an assumed image-motion proxy. -/
theorem hasDerivAt_pinhole (f : ℝ) {u : ℝ → E} {z : ℝ → ℝ} {du : E} {dz t : ℝ}
    (hu : HasDerivAt u du t) (hz : HasDerivAt z dz t) (hz0 : z t ≠ 0) :
    HasDerivAt (fun a => pinhole f (u a) (z a))
      (pinholeVelocity f (u t) (z t) du dz) t := by
  simpa [pinhole, pinholeVelocity, sub_eq_add_neg, neg_div, neg_smul] using
    (((hasDerivAt_const t f).fun_div hz hz0).fun_smul hu)

/-- Even a time-varying uniform scale cancels out of image velocity. The extra
radial term `ds * position` is essential; dropping it would not describe the
actual derivative of the rebased world. -/
theorem pinholeVelocity_moving_scale (f : ℝ) (u du : E) {z s : ℝ}
    (hz : z ≠ 0) (hs : s ≠ 0) (dz ds : ℝ) :
    pinholeVelocity f (s • u) (s * z) (s • du + ds • u) (ds * z + s * dz) =
      pinholeVelocity f u z du dz := by
  unfold pinholeVelocity
  match_scalars
  all_goals field_simp
  ring

/-- Actual differentiation of a moving rebase yields the original image
velocity, with no scale-rate term left over. Translation is already removed by
camera-relative coordinates. Rotation is not included in this theorem. -/
theorem hasDerivAt_pinhole_moving_scale (f : ℝ) {u : ℝ → E} {z s : ℝ → ℝ}
    {du : E} {dz ds t : ℝ} (hu : HasDerivAt u du t) (hz : HasDerivAt z dz t)
    (hs : HasDerivAt s ds t) (hz0 : z t ≠ 0) (hs0 : s t ≠ 0) :
    HasDerivAt (fun a => pinhole f (s a • u a) (s a * z a))
      (pinholeVelocity f (u t) (z t) du dz) t := by
  have h := hasDerivAt_pinhole f (hs.fun_smul hu) (hs.fun_mul hz) (mul_ne_zero hs0 hz0)
  simpa only [pinholeVelocity_moving_scale f (u t) du hz0 hs0 dz ds] using h

/-- The issue's translational flow proxy. Perceptual adequacy is not assumed. -/
noncomputable def flowProxy (v : E) (d : ℝ) : ℝ := ‖v‖ / d

/-- A positive similarity rescaling of transverse relative velocity and
clearance preserves the translational flow proxy. -/
theorem flowProxy_scale (v : E) (d : ℝ) {s : ℝ} (hs : 0 < s) :
    flowProxy (s • v) (s * d) = flowProxy v d := by
  simp only [flowProxy, norm_smul, Real.norm_eq_abs, abs_of_pos hs,
    mul_div_mul_left ‖v‖ d hs.ne']

/-- A transverse linear projection annihilating the viewing ray removes the
radial velocity created by a time-varying scale. This states the precise
condition needed to reuse the `v/d` proxy during a rebase. -/
theorem transverse_flowProxy_moving_scale {F : Type*} [NormedAddCommGroup F]
    [NormedSpace ℝ F] (P : E →L[ℝ] F) (x v : E) (d ds : ℝ)
    {s : ℝ} (hs : 0 < s) (hradial : P x = 0) :
    flowProxy (P (s • v + ds • x)) (s * d) = flowProxy (P v) d := by
  simpa only [map_add, map_smul, hradial, smul_zero, add_zero] using
    flowProxy_scale (P v) d hs

/-- The candidate scale-relative squared speed, with the physical regularizer
explicit. This is an algebraic metric density, not a perceptual theorem. -/
noncomputable def flightSpeedSq (v : E) (D epsilon : ℝ) : ℝ :=
  ‖v‖ ^ 2 / (D ^ 2 + epsilon ^ 2)

/-- Exact similarity covariance requires the regularizer to scale with the
world. Holding it fixed changes the candidate geometry. -/
theorem flightSpeedSq_scale (v : E) (D epsilon : ℝ) {s : ℝ} (hs : s ≠ 0) :
    flightSpeedSq (s • v) (s * D) (s * epsilon) = flightSpeedSq v D epsilon := by
  simp only [flightSpeedSq, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, ← mul_add,
    mul_div_mul_left (‖v‖ ^ 2) (D ^ 2 + epsilon ^ 2) (pow_ne_zero 2 hs)]

/-- Exact defect when world and velocity are rescaled but epsilon is held fixed.
It vanishes only in degenerate cases, so fixed epsilon cannot be ignored in a
similarity-rebasing contract. -/
theorem flightSpeedSq_fixed_epsilon_defect (v : E) (D s : ℝ) {epsilon : ℝ}
    (he : epsilon ≠ 0) :
    flightSpeedSq (s • v) (s * D) epsilon - flightSpeedSq v D epsilon =
      ‖v‖ ^ 2 * epsilon ^ 2 * (s ^ 2 - 1) /
        (((s * D) ^ 2 + epsilon ^ 2) * (D ^ 2 + epsilon ^ 2)) := by
  have hden : D ^ 2 + epsilon ^ 2 ≠ 0 :=
    (add_pos_of_nonneg_of_pos (sq_nonneg D) (sq_pos_of_ne_zero he)).ne'
  have hdenS : (s * D) ^ 2 + epsilon ^ 2 ≠ 0 :=
    (add_pos_of_nonneg_of_pos (sq_nonneg (s * D)) (sq_pos_of_ne_zero he)).ne'
  simp only [flightSpeedSq, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs] at *
  field_simp
  ring

/-- With nonzero motion and regularizer, fixed-epsilon scale covariance occurs
exactly for squared scale one. For a positive similarity this means scale one. -/
theorem flightSpeedSq_fixed_epsilon_eq_iff (v : E) (D s : ℝ) {epsilon : ℝ}
    (hv : v ≠ 0) (he : epsilon ≠ 0) :
    flightSpeedSq (s • v) (s * D) epsilon = flightSpeedSq v D epsilon ↔ s ^ 2 = 1 := by
  have hden : ((s * D) ^ 2 + epsilon ^ 2) * (D ^ 2 + epsilon ^ 2) ≠ 0 :=
    mul_ne_zero
      (add_pos_of_nonneg_of_pos (sq_nonneg (s * D)) (sq_pos_of_ne_zero he)).ne'
      (add_pos_of_nonneg_of_pos (sq_nonneg D) (sq_pos_of_ne_zero he)).ne'
  rw [← sub_eq_zero, flightSpeedSq_fixed_epsilon_defect v D s he]
  simp [div_eq_zero_iff, hden, mul_eq_zero, hv, he, sub_eq_zero]

/-- An object-space norm error transfers to the screen through transverse and
depth camera maps of operator norm at most one. This permits an orthonormal 3D
camera to consume a recursive truncation certificate directly. -/
theorem pinhole_error_of_world_error {W : Type*} [NormedAddCommGroup W]
    [NormedSpace ℝ W] (H : W →L[ℝ] E) (Z : W →L[ℝ] ℝ)
    (hH : ‖H‖ ≤ 1) (hZ : ‖Z‖ ≤ 1) (f : ℝ) (x y : W)
    {delta M eta : ℝ} (hd : 0 < delta) (hx : delta ≤ Z x) (hy : delta ≤ Z y)
    (hM : ‖H y‖ ≤ M) (he : ‖x - y‖ ≤ eta) :
    ‖pinhole f (H x) (Z x) - pinhole f (H y) (Z y)‖ ≤
      (|f| / delta + |f| * M / delta ^ 2) * eta := by
  have hxy : ‖H x - H y‖ ≤ eta := by
    calc
      _ = ‖H (x - y)‖ := (congrArg norm (map_sub H x y)).symm
      _ ≤ ‖H‖ * ‖x - y‖ := H.le_opNorm (x - y)
      _ ≤ 1 * ‖x - y‖ := mul_le_mul_of_nonneg_right hH (norm_nonneg (x - y))
      _ ≤ eta := (one_mul _).trans_le he
  have hdepth : |Z x - Z y| ≤ eta := by
    calc
      _ = ‖Z (x - y)‖ := (Real.norm_eq_abs (Z x - Z y)).symm.trans
        (congrArg norm (map_sub Z x y)).symm
      _ ≤ ‖Z‖ * ‖x - y‖ := Z.le_opNorm (x - y)
      _ ≤ 1 * ‖x - y‖ := mul_le_mul_of_nonneg_right hZ (norm_nonneg (x - y))
      _ ≤ eta := (one_mul _).trans_le he
  exact pinhole_error_of_geometric_error f (H x) (H y) hd hx hy hM hxy hdepth

end FractalSync.RecursiveFlight
