import FractalSync.RecursiveVisibility

/-!
# Centered projected-radius certificates

Issue #283. A subtree's own center is a better reference than a common global
transverse bound. The resulting rational bound can be inverted into a direct
object-space radius test for a requested screen-space tolerance.
-/

namespace FractalSync.RecursiveVisibility

open Set Metric FractalSync.RecursiveArchitecture FractalSync.RecursiveFlight
open scoped NNReal

variable {World Screen I : Type*}
  [NormedAddCommGroup World] [NormedSpace ℝ World]
  [NormedAddCommGroup Screen] [NormedSpace ℝ Screen]

/-- A one-sided near plane retains the reference point's actual positive depth
in the denominator. This is sharper than replacing both depths by the near plane. -/
theorem pinhole_center_error (f : ℝ) (u v : Screen) (z w delta eta : ℝ)
    (hd : 0 < delta) (hz : delta ≤ z) (hw : 0 < w)
    (huv : ‖u - v‖ ≤ eta) (hzw : |z - w| ≤ eta) :
    ‖pinhole f u z - pinhole f v w‖ ≤
      (|f| / delta + |f| * ‖v‖ / (delta * w)) * eta := by
  have hsplit : pinhole f u z - pinhole f v w =
      (f / z) • (u - v) + (f / z - f / w) • v := by
    simp only [pinhole, smul_sub, sub_smul, sub_add_sub_cancel]
  have hcoef : |f / z| ≤ |f| / delta := by
    simpa only [abs_div, abs_of_pos (hd.trans_le hz)] using
      div_le_div_of_nonneg_left (abs_nonneg f) hd hz
  have hdiff : f / z - f / w = f * (w - z) / (z * w) := by
    field_simp [(hd.trans_le hz).ne', hw.ne']
  have hdiffbound : |f / z - f / w| ≤ |f| * eta / (delta * w) := by
    simpa only [hdiff, abs_div, abs_mul, abs_of_pos (hd.trans_le hz),
      abs_of_pos hw, abs_sub_comm] using
      div_le_div₀ (mul_nonneg (abs_nonneg f) ((norm_nonneg _).trans huv))
        (mul_le_mul_of_nonneg_left hzw (abs_nonneg f)) (mul_pos hd hw)
        (mul_le_mul_of_nonneg_right hz hw.le)
  have hnorm : ‖pinhole f u z - pinhole f v w‖ ≤
      |f / z| * ‖u - v‖ + |f / z - f / w| * ‖v‖ := by
    simpa only [hsplit, norm_smul, Real.norm_eq_abs] using
      norm_add_le ((f / z) • (u - v)) ((f / z - f / w) • v)
  have hbound := hnorm.trans (add_le_add
    (mul_le_mul hcoef huv (norm_nonneg _) (div_nonneg (abs_nonneg f) hd.le))
    (mul_le_mul_of_nonneg_right hdiffbound (norm_nonneg v)))
  convert hbound using 1
  ring

/-- Conservative projected radius around an enclosure's projected center.
`z` is center depth, `m` its transverse norm, and `r` the world-space radius. -/
noncomputable def projectedRadiusBound (f z m r : ℝ) : ℝ :=
  (|f| / (z - r) + |f| * m / ((z - r) * z)) * r

/-- Every point of an enclosing ball projects near the projected center.
Only the center and radius are queried; the positive-depth condition is explicit. -/
theorem projected_ball_radius
    (H : World →L[ℝ] Screen) (Z : World →L[ℝ] ℝ)
    (hH : ‖H‖ ≤ 1) (hZ : ‖Z‖ ≤ 1) (f : ℝ) (c x : World) (r : ℝ)
    (hx : dist x c ≤ r) (hnear : r < Z c) :
    dist (cameraProjection H Z f x) (cameraProjection H Z f c) ≤
      projectedRadiusBound f (Z c) ‖H c‖ r := by
  have hr : 0 ≤ r := dist_nonneg.trans hx
  have hxy : ‖H x - H c‖ ≤ r := by
    simpa only [dist_eq_norm] using (H.dist_le_opNorm x c).trans
      (((mul_le_mul_of_nonneg_right hH dist_nonneg).trans_eq (one_mul _)).trans hx)
  have hzc : |Z x - Z c| ≤ r :=
    (linear_abs_sub_le_radius Z x c r hx).trans
      ((mul_le_mul_of_nonneg_right hZ hr).trans_eq (one_mul _))
  simpa only [cameraProjection, projectedRadiusBound, dist_eq_norm] using
    pinhole_center_error f (H x) (H c) (Z x) (Z c) (Z c - r) r
      (sub_pos.mpr hnear) (ball_camera_domain H Z hH hZ c x r hx).1
      (hr.trans_lt hnear) hxy hzc

/-- The centered bound has a single rational denominator. -/
theorem projectedRadiusBound_eq_fraction (f z m r : ℝ)
    (hz : z ≠ 0) (hd : z - r ≠ 0) :
    projectedRadiusBound f z m r = |f| * r * (z + m) / (z * (z - r)) := by
  unfold projectedRadiusBound
  field_simp

/-- A screen-space tolerance is equivalent to a direct radius threshold for
this conservative bound. This is an algebraic certificate, not a converse about
actual visible error: actual geometry may project much more tightly. -/
theorem projectedRadiusBound_le_iff_radius_le
    (f z m r epsilon : ℝ) (hf : 0 < f) (hm : 0 ≤ m) (hr : 0 ≤ r)
    (he : 0 ≤ epsilon) (hnear : r < z) :
    projectedRadiusBound f z m r ≤ epsilon ↔
      r ≤ epsilon * z ^ 2 / (f * (z + m) + epsilon * z) := by
  have hz : 0 < z := hr.trans_lt hnear
  have hden : 0 < f * (z + m) + epsilon * z :=
    add_pos_of_pos_of_nonneg (mul_pos hf (add_pos_of_pos_of_nonneg hz hm))
      (mul_nonneg he hz.le)
  rw [projectedRadiusBound_eq_fraction f z m r hz.ne' (sub_pos.mpr hnear).ne',
    abs_of_pos hf, div_le_iff₀ (mul_pos hz (sub_pos.mpr hnear)), le_div_iff₀ hden]
  exact ⟨fun h => by nlinarith, fun h => by nlinarith⟩

/-- The radius threshold automatically lies strictly in front of the center
depth. Passing this test therefore also certifies the required near-plane gap. -/
theorem tolerance_radius_lt_depth
    (f z m epsilon : ℝ) (hf : 0 < f) (hz : 0 < z) (hm : 0 ≤ m) (he : 0 ≤ epsilon) :
    epsilon * z ^ 2 / (f * (z + m) + epsilon * z) < z := by
  have hbase : 0 < f * (z + m) := mul_pos hf (add_pos_of_pos_of_nonneg hz hm)
  rw [div_lt_iff₀ (add_pos_of_pos_of_nonneg hbase (mul_nonneg he hz.le))]
  nlinarith [mul_pos hz hbase]

/-- A directly testable ball radius certifies each projected point's tolerance.
The radius test itself supplies the near-plane condition. -/
theorem projected_ball_tolerance
    (H : World →L[ℝ] Screen) (Z : World →L[ℝ] ℝ)
    (hH : ‖H‖ ≤ 1) (hZ : ‖Z‖ ≤ 1) (f : ℝ) (c x : World) (r epsilon : ℝ)
    (hf : 0 < f) (hz : 0 < Z c) (he : 0 ≤ epsilon) (hx : dist x c ≤ r)
    (hsize : r ≤ epsilon * (Z c) ^ 2 /
      (f * (Z c + ‖H c‖) + epsilon * Z c)) :
    dist (cameraProjection H Z f x) (cameraProjection H Z f c) ≤ epsilon := by
  have hnear : r < Z c := hsize.trans_lt
    (tolerance_radius_lt_depth f (Z c) ‖H c‖ epsilon hf hz (norm_nonneg _) he)
  exact (projected_ball_radius H Z hH hZ f c x r hx hnear).trans
    ((projectedRadiusBound_le_iff_radius_le f (Z c) ‖H c‖ r epsilon hf
      (norm_nonneg _) (dist_nonneg.trans hx) he hnear).mpr hsize)

/-- A nonempty enclosed point set has a two-sided projected Hausdorff
certificate against its center proxy. Nonemptiness is used for the reverse match. -/
theorem projected_ball_hausdorff_tolerance
    (H : World →L[ℝ] Screen) (Z : World →L[ℝ] ℝ)
    (hH : ‖H‖ ≤ 1) (hZ : ‖Z‖ ≤ 1) (f : ℝ) (c : World) (A : Set World)
    (r epsilon : ℝ) (hf : 0 < f) (hz : 0 < Z c) (he : 0 ≤ epsilon)
    (hA : A.Nonempty) (henclose : A ⊆ closedBall c r)
    (hsize : r ≤ epsilon * (Z c) ^ 2 /
      (f * (Z c + ‖H c‖) + epsilon * Z c)) :
    hausdorffDist (cameraProjection H Z f '' A) {cameraProjection H Z f c} ≤ epsilon := by
  have hpoint : ∀ x ∈ A,
      dist (cameraProjection H Z f x) (cameraProjection H Z f c) ≤ epsilon :=
    fun x hx => projected_ball_tolerance H Z hH hZ f c x r epsilon hf hz he (henclose hx) hsize
  refine hausdorffDist_le_of_mem_dist he ?_ ?_
  case refine_2 =>
    rintro _ rfl
    exact ⟨cameraProjection H Z f hA.choose, ⟨hA.choose, hA.choose_spec, rfl⟩,
      (dist_comm _ _).trans_le (hpoint hA.choose hA.choose_spec)⟩
  case refine_1 =>
    rintro _ ⟨x, hx, rfl⟩
    exact ⟨cameraProjection H Z f c, rfl, hpoint x hx⟩

/-- A single scalar test gives a two-sided screen-space certificate for an
actual infinite recursive subtree against its prefix-center proxy. Completeness
constructs an actual tail point, so the reverse matching is not assumed. -/
theorem projected_recursive_subtree_tolerance [CompleteSpace World]
    (T : I → World → World) (s : ℝ≥0) (B : ℝ) (seed : World)
    (hT : ∀ i, LipschitzWith s (T i)) (hs : s < 1)
    (hB : ∀ i, dist seed (T i seed) ≤ B) (n : ℕ) (a : ℕ → I)
    (H : World →L[ℝ] Screen) (Z : World →L[ℝ] ℝ)
    (hH : ‖H‖ ≤ 1) (hZ : ‖Z‖ ≤ 1) (f epsilon : ℝ)
    (hf : 0 < f) (he : 0 ≤ epsilon) (hz : 0 < Z (addressPrefix T n a seed))
    (hsize : (s : ℝ) ^ n * (B / (1 - s)) ≤
      epsilon * (Z (addressPrefix T n a seed)) ^ 2 /
        (f * (Z (addressPrefix T n a seed) + ‖H (addressPrefix T n a seed)‖) +
          epsilon * Z (addressPrefix T n a seed))) :
    hausdorffDist
      (cameraProjection H Z f '' (addressPrefix T n a '' recursiveLimitSet T seed))
      {cameraProjection H Z f (addressPrefix T n a seed)} ≤ epsilon := by
  obtain ⟨y, hlim, _⟩ := exists_address_limit T s B seed hT hs hB a
  exact projected_ball_hausdorff_tolerance H Z hH hZ f (addressPrefix T n a seed)
    (addressPrefix T n a '' recursiveLimitSet T seed) ((s : ℝ) ^ n * (B / (1 - s)))
    epsilon hf hz he ⟨addressPrefix T n a y, ⟨y, ⟨a, hlim⟩, rfl⟩⟩
    (prefix_recursiveLimitSet_subset_closedBall T s B seed hT hs hB n a) hsize

end FractalSync.RecursiveVisibility
