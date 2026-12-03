import FractalSync.RecursiveClearance
import FractalSync.RecursiveRendering

/-!
# Hierarchical visibility and local projected certificates

Issue #283. The tests below consume actual generator-derived enclosures. A
separating view half-space excludes every descendant, and a center/radius
certificate supplies the common camera domain needed by projected error bounds.
These are exact-real point-set statements, not occlusion, shading, or GPU claims.
-/

namespace FractalSync.RecursiveVisibility

open Set Metric FractalSync.RecursiveArchitecture FractalSync.RecursiveFlight
open scoped NNReal

variable {World Screen I Plane : Type*}
  [NormedAddCommGroup World] [NormedSpace ℝ World]
  [NormedAddCommGroup Screen] [NormedSpace ℝ Screen]

/-- Every point of a certified ball has a bounded linear-coordinate error. -/
theorem linear_abs_sub_le_radius (L : World →L[ℝ] ℝ) (x c : World) (r : ℝ)
    (hx : dist x c ≤ r) : |L x - L c| ≤ ‖L‖ * r := by
  simpa only [Real.dist_eq] using
    (L.dist_le_opNorm x c).trans (mul_le_mul_of_nonneg_left hx (norm_nonneg L))

/-- One affine half-space test bounds all points in a ball. -/
theorem linear_le_center_radius (L : World →L[ℝ] ℝ) (x c : World) (r : ℝ)
    (hx : dist x c ≤ r) : L x ≤ L c + ‖L‖ * r := by
  linarith [(abs_le.mp (linear_abs_sub_le_radius L x c r hx)).2]

/-- A view volume is an intersection of closed inward-facing half-spaces.
The plane index can be the finite set of ordinary frustum planes. -/
def viewVolume (planes : Plane → World →L[ℝ] ℝ) (threshold : Plane → ℝ) : Set World :=
  {x | ∀ j, threshold j ≤ planes j x}

/-- A single separating plane certifies that the entire enclosing ball is
outside the view. Strict separation also excludes grazing the closed plane. -/
theorem closedBall_disjoint_viewVolume
    (planes : Plane → World →L[ℝ] ℝ) (threshold : Plane → ℝ)
    (c : World) (r : ℝ) (j : Plane)
    (hsep : planes j c + ‖planes j‖ * r < threshold j) :
    Disjoint (closedBall c r) (viewVolume planes threshold) := by
  exact Set.disjoint_left.mpr fun x hx hview =>
    (not_le_of_gt ((linear_le_center_radius (planes j) x c r hx).trans_lt hsep)) (hview j)

/-- Generator center tests plus one view-plane test exclude the closure of
all recursive seed images. Descendants need not be generated or inspected. -/
theorem recursive_closure_disjoint_viewVolume
    (T : I → World → World) (s : I → ℝ≥0) (c : World) (r : ℝ)
    (seed : Set World) (hseed : seed ⊆ closedBall c r)
    (hT : ∀ i, LipschitzWith (s i) (T i))
    (hbudget : ∀ i, (s i : ℝ) * r + dist (T i c) c ≤ r)
    (planes : Plane → World →L[ℝ] ℝ) (threshold : Plane → ℝ) (j : Plane)
    (hsep : planes j c + ‖planes j‖ * r < threshold j) :
    Disjoint (closure (⋃ word : List I,
      (fun x => word.foldr (fun i y => T i y) x) '' seed)) (viewVolume planes threshold) := by
  exact (closedBall_disjoint_viewVolume planes threshold c r j hsep).mono_left
    (recursive_closure_enclosure T s c r seed hseed hT hbudget)

omit [NormedSpace ℝ World] in
/-- A recursive prefix inherits a scaled ball. The estimate needs only the
Lipschitz bounds; strict contraction is needed only when taking infinite tails. -/
theorem addressPrefix_mapsTo_closedBall
    (T : I → World → World) (s : ℝ≥0) (hT : ∀ i, LipschitzWith s (T i))
    (n : ℕ) (a : ℕ → I) (c : World) (r : ℝ) :
    MapsTo (addressPrefix T n a) (closedBall c r)
      (closedBall (addressPrefix T n a c) ((s : ℝ) ^ n * r)) := by
  simpa only [MapsTo, mem_closedBall, NNReal.coe_pow] using
    (fun x (hx : dist x c ≤ r) => (addressPrefix_lipschitz T s hT n a).dist_le_mul_of_le hx)

omit [NormedSpace ℝ World] in
/-- Each infinite subtree has its own shrinking enclosure, with radius derived
from generator displacement and contraction rather than supplied for every node. -/
theorem prefix_recursiveLimitSet_subset_closedBall
    (T : I → World → World) (s : ℝ≥0) (B : ℝ) (seed : World)
    (hT : ∀ i, LipschitzWith s (T i)) (hs : s < 1)
    (hB : ∀ i, dist seed (T i seed) ≤ B) (n : ℕ) (a : ℕ → I) :
    addressPrefix T n a '' recursiveLimitSet T seed ⊆
      closedBall (addressPrefix T n a seed) ((s : ℝ) ^ n * (B / (1 - s))) := by
  exact image_subset_iff.mpr fun x hx =>
    addressPrefix_mapsTo_closedBall T s hT n a seed (B / (1 - s))
      (recursiveLimitSet_subset_closedBall T s B seed hT hs hB hx)

/-- A local plane test can cull an infinite subtree using only its prefix
center and its inherited geometric radius. -/
theorem prefix_recursiveLimitSet_disjoint_viewVolume
    (T : I → World → World) (s : ℝ≥0) (B : ℝ) (seed : World)
    (hT : ∀ i, LipschitzWith s (T i)) (hs : s < 1)
    (hB : ∀ i, dist seed (T i seed) ≤ B) (n : ℕ) (a : ℕ → I)
    (planes : Plane → World →L[ℝ] ℝ) (threshold : Plane → ℝ) (j : Plane)
    (hsep : planes j (addressPrefix T n a seed) +
      ‖planes j‖ * ((s : ℝ) ^ n * (B / (1 - s))) < threshold j) :
    Disjoint (addressPrefix T n a '' recursiveLimitSet T seed)
      (viewVolume planes threshold) := by
  exact (closedBall_disjoint_viewVolume planes threshold (addressPrefix T n a seed)
    ((s : ℝ) ^ n * (B / (1 - s))) j hsep).mono_left
      (prefix_recursiveLimitSet_subset_closedBall T s B seed hT hs hB n a)

/-- A center/radius enclosure supplies a uniform positive near plane and
transverse bound without enumerating the geometry inside the ball. -/
theorem ball_camera_domain
    (H : World →L[ℝ] Screen) (Z : World →L[ℝ] ℝ)
    (hH : ‖H‖ ≤ 1) (hZ : ‖Z‖ ≤ 1) (c x : World) (r : ℝ)
    (hx : dist x c ≤ r) :
    Z c - r ≤ Z x ∧ ‖H x‖ ≤ ‖H c‖ + r := by
  have hz := linear_abs_sub_le_radius Z x c r hx
  have hr : 0 ≤ r := dist_nonneg.trans hx
  have hxy : dist (H x) (H c) ≤ r :=
    (H.dist_le_opNorm x c).trans
      (((mul_le_mul_of_nonneg_right hH dist_nonneg).trans_eq (one_mul _)).trans hx)
  refine ⟨?_, norm_le_norm_add_const_of_dist_le hxy⟩
  linarith [(abs_le.mp hz).1, mul_le_mul_of_nonneg_right hZ hr]

/-- Camera-domain hypotheses for a projected Hausdorff certificate are reduced
to one enclosing ball. `Z c > r` is essential and is checked at the center. -/
theorem projected_error_of_ball_matching
    (H : World →L[ℝ] Screen) (Z : World →L[ℝ] ℝ)
    (hH : ‖H‖ ≤ 1) (hZ : ‖Z‖ ≤ 1) (f : ℝ) (A C : Set World)
    (c : World) (r eta : ℝ) (hr : 0 ≤ r) (he : 0 ≤ eta)
    (hnear : r < Z c) (henclose : A ∪ C ⊆ closedBall c r)
    (hAC : ∀ x ∈ A, ∃ y ∈ C, dist x y ≤ eta)
    (hCA : ∀ y ∈ C, ∃ x ∈ A, dist y x ≤ eta) :
    hausdorffDist (cameraProjection H Z f '' A) (cameraProjection H Z f '' C) ≤
      (|f| / (Z c - r) + |f| * (‖H c‖ + r) / (Z c - r) ^ 2) * eta := by
  exact projected_hausdorff_of_matching H Z hH hZ f A C (Z c - r) (‖H c‖ + r)
    eta (sub_pos.mpr hnear) (add_nonneg (norm_nonneg _) hr) he
    (fun x hx => (ball_camera_domain H Z hH hZ c x r (henclose hx)).1)
    (fun x hx => (ball_camera_domain H Z hH hZ c x r (henclose hx)).2) hAC hCA

/-- Plane-normal and geometry motion contribute separately to a changing
half-space coordinate. This includes changing camera orientation. -/
theorem linear_apply_perturbation (L M : World →L[ℝ] ℝ) (x y : World) :
    |L x - M y| ≤ ‖L‖ * dist x y + ‖L - M‖ * ‖y‖ := by
  have hm : dist (L y) (M y) ≤ ‖L - M‖ * ‖y‖ := by
    simpa only [dist_eq_norm, ContinuousLinearMap.sub_apply] using (L - M).le_opNorm y
  exact (dist_triangle (L x) (L y) (M y)).trans
    (add_le_add (L.dist_le_opNorm x y) hm)

end FractalSync.RecursiveVisibility
