import FractalSync.PseudoKleinianGeometry
import FractalSync.PseudoKleinianChart
import Mathlib.Tactic.Module
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
# The actual marked rotation plane

The reflection formulas below hold in any real inner-product space, including
three-dimensional Euclidean space. The ordered orthonormal pair `(e, f)` fixes
the plane orientation. The normal is a nonzero multiple of `r • e + f`.
These are restrictions of the actual orthogonal reflections and the actual
branch derivative, rather than postulated matrices.
-/

namespace FractalSync.PseudoKleinianPlane

noncomputable section

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

theorem planeNormal_ne_zero (e f : E) (r : ℝ)
    (hf : inner ℝ f f = 1) (hef : inner ℝ e f = 0) : r • e + f ≠ 0 := by
  intro h
  simpa [inner_add_left, inner_smul_left, hf, hef] using
    congrArg (fun z : E => inner ℝ z f) h

theorem normSq_plane (e f : E) (r : ℝ)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1)
    (hef : inner ℝ e f = 0) : ‖r • e + f‖ ^ 2 = 1 + r ^ 2 := by
  rw [← real_inner_self_eq_norm_sq]
  simp only [inner_add_left, inner_add_right, inner_smul_left, inner_smul_right,
    conj_trivial, he, hf, hef, (real_inner_comm e f).trans hef,
    mul_zero, add_zero, zero_add, mul_one]
  ring

theorem axis_reflection (e f : E) (a b : ℝ) (hef : inner ℝ e f = 0) :
    (ℝ ∙ e)ᗮ.reflection (a • e + b • f) = (-a) • e + b • f := by
  simp only [map_add, map_smul, Submodule.reflection_orthogonalComplement_singleton_eq_neg,
    Submodule.reflection_mem_subspace_eq_self
      (Submodule.mem_orthogonal_singleton_iff_inner_right.mpr hef), smul_neg, neg_smul]

theorem forward_reflections (e f : E) (r v a b : ℝ)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1)
    (hef : inner ℝ e f = 0) (hv : v ≠ 0) :
    (ℝ ∙ (v • (r • e + f)))ᗮ.reflection
      ((ℝ ∙ e)ᗮ.reflection (a • e + b • f)) =
    (((r ^ 2 - 1) * a - 2 * r * b) / (1 + r ^ 2)) • e +
      ((2 * r * a + (r ^ 2 - 1) * b) / (1 + r ^ 2)) • f := by
  simp only [Submodule.span_singleton_smul_eq (isUnit_iff_ne_zero.mpr hv)]
  have hfe : inner ℝ f e = 0 := by simpa only [real_inner_comm] using hef
  rw [Submodule.reflection_orthogonal_apply, Submodule.reflection_singleton_apply]
  have hrf : (ℝ ∙ e)ᗮ.reflection f = f :=
    Submodule.reflection_mem_subspace_eq_self
      (Submodule.mem_orthogonal_singleton_iff_inner_right.mpr hef)
  simp only [map_add, map_smul, Submodule.reflection_orthogonalComplement_singleton_eq_neg,
    hrf, inner_add_left, inner_add_right, inner_smul_left, inner_smul_right,
    inner_neg_right, he, hf, hef, hfe]
  simp only [RCLike.ofReal_real_eq_id, id_eq, conj_trivial,
    normSq_plane e f r he hf hef, mul_one, mul_zero, add_zero, zero_add]
  match_scalars
  all_goals field_simp
  all_goals ring

/-- The actual branch derivative on the oriented plane has the forward return
matrix, multiplied by its conformal expansion. -/
theorem fderiv_branchMap_plane (e f : E) (r v R a b : ℝ) (t C x : E)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1)
    (hef : inner ℝ e f = 0) (hv : v ≠ 0)
    (hy : (ℝ ∙ e)ᗮ.reflection x + t = v • (r • e + f)) :
    fderiv ℝ (PseudoKleinianGeometry.branchMap (ℝ ∙ e)ᗮ.reflection t C R) x
      (a • e + b • f) =
    (R / ‖v • (r • e + f)‖) ^ 2 •
      ((((r ^ 2 - 1) * a - 2 * r * b) / (1 + r ^ 2)) • e +
        ((2 * r * a + (r ^ 2 - 1) * b) / (1 + r ^ 2)) • f) := by
  rw [(PseudoKleinianGeometry.hasFDerivAt_branchMap (ℝ ∙ e)ᗮ.reflection t C R
    (by simpa only [hy, smul_ne_zero_iff] using
      And.intro hv (planeNormal_ne_zero e f r hf hef))).fderiv]
  simpa only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.smul_apply, hy] using
    congrArg ((R / ‖v • (r • e + f)‖) ^ 2 • ·)
      (forward_reflections e f r v a b he hf hef hv)

theorem inverse_reflections (e f : E) (r v a b : ℝ)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1)
    (hef : inner ℝ e f = 0) (hv : v ≠ 0) :
    (ℝ ∙ e)ᗮ.reflection
      ((ℝ ∙ (v • (r • e + f)))ᗮ.reflection (a • e + b • f)) =
    (((r ^ 2 - 1) * a + 2 * r * b) / (1 + r ^ 2)) • e +
      ((-2 * r * a + (r ^ 2 - 1) * b) / (1 + r ^ 2)) • f := by
  have h := forward_reflections e f r v (-a) b he hf hef hv
  rw [axis_reflection e f (-a) b hef, neg_neg] at h
  rw [h, axis_reflection e f _ _ hef]
  module

/-- The true inverse-order reflections rotate the oriented plane by the chart's
continuous signed inverse angle. -/
theorem inverse_reflections_angle (e f : E) (r v a b : ℝ)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1)
    (hef : inner ℝ e f = 0) (hv : v ≠ 0) :
    (ℝ ∙ e)ᗮ.reflection
      ((ℝ ∙ (v • (r • e + f)))ᗮ.reflection (a • e + b • f)) =
    (Real.cos (PseudoKleinianChart.inverseAngle r) * a -
        Real.sin (PseudoKleinianChart.inverseAngle r) * b) • e +
      (Real.sin (PseudoKleinianChart.inverseAngle r) * a +
        Real.cos (PseudoKleinianChart.inverseAngle r) * b) • f := by
  rw [inverse_reflections e f r v a b he hf hef hv,
    PseudoKleinianChart.cos_inverseAngle, PseudoKleinianChart.sin_inverseAngle]
  module

/-- Both orders fix every vector orthogonal to the marked plane. In three
Euclidean dimensions this is the rotation-axis direction. -/
theorem reflections_fix_normal (e f w : E) (r v : ℝ)
    (hew : inner ℝ e w = 0) (hfw : inner ℝ f w = 0) :
    (ℝ ∙ (v • (r • e + f)))ᗮ.reflection ((ℝ ∙ e)ᗮ.reflection w) = w ∧
      (ℝ ∙ e)ᗮ.reflection ((ℝ ∙ (v • (r • e + f)))ᗮ.reflection w) = w := by
  have hyw : inner ℝ (v • (r • e + f)) w = 0 := by
    simp [inner_smul_left, inner_add_left, hew, hfw]
  simp only [Submodule.reflection_mem_subspace_eq_self
    (Submodule.mem_orthogonal_singleton_iff_inner_right.mpr hew),
    Submodule.reflection_mem_subspace_eq_self
      (Submodule.mem_orthogonal_singleton_iff_inner_right.mpr hyw), and_self]

/-- The actual forward spatial derivative rotates by the negative of the
signed inverse angle in the oriented plane. -/
theorem fderiv_branchMap_angle (e f : E) (r v R a b : ℝ) (t C x : E)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1)
    (hef : inner ℝ e f = 0) (hv : v ≠ 0)
    (hy : (ℝ ∙ e)ᗮ.reflection x + t = v • (r • e + f)) :
    fderiv ℝ (PseudoKleinianGeometry.branchMap (ℝ ∙ e)ᗮ.reflection t C R) x
      (a • e + b • f) =
    (R / ‖v • (r • e + f)‖) ^ 2 •
      ((Real.cos (-PseudoKleinianChart.inverseAngle r) * a -
          Real.sin (-PseudoKleinianChart.inverseAngle r) * b) • e +
        (Real.sin (-PseudoKleinianChart.inverseAngle r) * a +
          Real.cos (-PseudoKleinianChart.inverseAngle r) * b) • f) := by
  rw [fderiv_branchMap_plane e f r v R a b t C x he hf hef hv hy,
    Real.cos_neg, Real.sin_neg, PseudoKleinianChart.cos_inverseAngle,
    PseudoKleinianChart.sin_inverseAngle]
  module

/-- The actual inverse spatial derivative has the chart's signed rotation,
not merely a matrix assigned that name. -/
theorem fderiv_inverseBranch_angle (e f : E) (r v R a b : ℝ) (t C z : E)
    (he : inner ℝ e e = 1) (hf : inner ℝ f f = 1)
    (hef : inner ℝ e f = 0) (hv : v ≠ 0)
    (hz : z - C = v • (r • e + f)) :
    fderiv ℝ (PseudoKleinianGeometry.inverseBranch (ℝ ∙ e)ᗮ.reflection t C R) z
      (a • e + b • f) =
    (R / ‖v • (r • e + f)‖) ^ 2 •
      ((Real.cos (PseudoKleinianChart.inverseAngle r) * a -
          Real.sin (PseudoKleinianChart.inverseAngle r) * b) • e +
        (Real.sin (PseudoKleinianChart.inverseAngle r) * a +
          Real.cos (PseudoKleinianChart.inverseAngle r) * b) • f) := by
  rw [(PseudoKleinianGeometry.hasFDerivAt_inverseBranch (ℝ ∙ e)ᗮ.reflection t C R
    (by simpa only [hz, smul_ne_zero_iff] using
      And.intro hv (planeNormal_ne_zero e f r hf hef))).fderiv]
  simpa only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.smul_apply, hz,
    Submodule.reflection_symm, map_smul] using
    congrArg ((R / ‖v • (r • e + f)‖) ^ 2 • ·)
      (inverse_reflections_angle e f r v a b he hf hef hv)


end

end FractalSync.PseudoKleinianPlane
