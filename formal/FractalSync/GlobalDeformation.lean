import Mathlib.Analysis.Normed.Group.Uniform
import Mathlib.Topology.MetricSpace.Contracting
import Mathlib.Topology.Connected.PathConnected
import Mathlib.Tactic.Linarith

/-!
# Globally coherent deformation without tearing or intersection

For a displacement field with Lipschitz constant `L < 1`, the map
`x ↦ x + u(x)` is a bi-Lipschitz homeomorphism of a complete normed additive
space. Its inverse is a contraction fixed point. Corresponding points retain
at least the fraction `1 - L` of their separation. Consequently this mechanism
can widen existing passages but cannot change free-space path connectedness.
-/

namespace FractalSync.RecursiveArchitecture

open Set
open scoped NNReal

variable {E : Type*} [NormedAddCommGroup E]

/-- An ambient deformation applied coherently to all geometry. -/
def globalDeformation (u : E → E) (x : E) : E := x + u x

/-- One inverse iteration for the equation `x + u(x) = y`. -/
def deformationInverseStep (u : E → E) (y x : E) : E := y - u x

theorem deformationInverseStep_contracting (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) (y : E) :
    ContractingWith K (deformationInverseStep u y) := by
  refine ⟨hK, LipschitzWith.of_dist_le_mul fun x z => ?_⟩
  simpa only [deformationInverseStep, dist_sub_left] using hu.dist_le_mul x z

/-- The inverse is the unique fixed point of `x ↦ y - u(x)`. -/
noncomputable def deformationInverse [CompleteSpace E] (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) (y : E) : E :=
  ContractingWith.fixedPoint (deformationInverseStep u y)
    (deformationInverseStep_contracting u K hK hu y)

theorem deformationInverse_right [CompleteSpace E] (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) (y : E) :
    globalDeformation u (deformationInverse u K hK hu y) = y := by
  exact (sub_eq_iff_eq_add.mp
    (deformationInverseStep_contracting u K hK hu y).fixedPoint_isFixedPt).symm

theorem globalDeformation_lipschitz (u : E → E) (K : ℝ≥0) (hu : LipschitzWith K u) :
    LipschitzWith (1 + K) (globalDeformation u) := by
  exact LipschitzWith.id.add hu

theorem globalDeformation_antilipschitz (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) :
    AntilipschitzWith (1 - K)⁻¹ (globalDeformation u) := by
  simpa only [inv_one] using AntilipschitzWith.id.add_lipschitzWith hu
    (show K < (1 : ℝ≥0)⁻¹ from by simpa only [inv_one] using hK)

/-- A coherent small-Lipschitz displacement is an ambient homeomorphism.
Surjectivity uses completeness and the contraction inverse, not an assumption
that the deformation is onto. -/
noncomputable def deformationHomeomorph [CompleteSpace E] (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) : E ≃ₜ E where
  toFun := globalDeformation u
  invFun := deformationInverse u K hK hu
  left_inv x := (globalDeformation_antilipschitz u K hK hu).injective
    (deformationInverse_right u K hK hu (globalDeformation u x))
  right_inv := deformationInverse_right u K hK hu
  continuous_toFun := (globalDeformation_lipschitz u K hu).continuous
  continuous_invFun := ((globalDeformation_antilipschitz u K hK hu).to_rightInverse
    (deformationInverse_right u K hK hu)).continuous

@[simp] theorem deformationHomeomorph_apply [CompleteSpace E] (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) (x : E) :
    deformationHomeomorph u K hK hu x = globalDeformation u x := rfl

/-- The sharp global lower distortion factor is `1 - K`. -/
theorem globalDeformation_dist_lower (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) (x y : E) :
    (1 - (K : ℝ)) * dist x y ≤ dist (globalDeformation u x) (globalDeformation u y) := by
  simpa only [inv_inv, NNReal.coe_sub hK.le, NNReal.coe_one] using
    (globalDeformation_antilipschitz u K hK hu).mul_le_dist x y

/-- The upper distortion factor is `1 + K`. -/
theorem globalDeformation_dist_upper (u : E → E) (K : ℝ≥0)
    (hu : LipschitzWith K u) (x y : E) :
    dist (globalDeformation u x) (globalDeformation u y) ≤ (1 + (K : ℝ)) * dist x y := by
  simpa only [NNReal.coe_add, NNReal.coe_one] using
    (globalDeformation_lipschitz u K hu).dist_le_mul x y

/-- Clearance transfers to the coherently deformed camera and solid. This
does not assume that the undeformed camera remains fixed by the displacement. -/
theorem globalDeformation_clearance (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) (solid : Set E) (q : E) (R : ℝ)
    (hclear : ∀ x ∈ solid, R ≤ dist x q) :
    ∀ y ∈ globalDeformation u '' solid,
      (1 - (K : ℝ)) * R ≤ dist y (globalDeformation u q) := by
  rintro y ⟨x, hx, rfl⟩
  exact (mul_le_mul_of_nonneg_left (hclear x hx)
    (sub_nonneg.mpr (NNReal.coe_le_coe.mpr hK.le))).trans
      (globalDeformation_dist_lower u K hK hu x q)

/-- If the displacement vanishes at the camera, the same lower bound holds
relative to its original position. -/
theorem globalDeformation_clearance_fixed_camera (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) (solid : Set E) (q : E) (R : ℝ)
    (hq : u q = 0) (hclear : ∀ x ∈ solid, R ≤ dist x q) :
    ∀ y ∈ globalDeformation u '' solid, (1 - (K : ℝ)) * R ≤ dist y q := by
  simpa only [globalDeformation, hq, add_zero] using
    globalDeformation_clearance u K hK hu solid q R hclear

/-- Applying one coherent displacement field to all subtrees preserves
nonintersection. Independent subtree translations have no such guarantee. -/
theorem globalDeformation_disjoint_iff (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) (S T : Set E) :
    Disjoint (globalDeformation u '' S) (globalDeformation u '' T) ↔ Disjoint S T := by
  exact Set.disjoint_image_iff (globalDeformation_antilipschitz u K hK hu).injective

/-- The free space is exactly the image of the old complement. -/
theorem globalDeformation_freeSpace_image [CompleteSpace E] (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) (solid : Set E) :
    globalDeformation u '' solidᶜ = (globalDeformation u '' solid)ᶜ := by
  exact (deformationHomeomorph u K hK hu).image_compl solid

/-- A topology-preserving deformation cannot create or destroy a route
between corresponding free-space points. Passage widening and topology
change are therefore mathematically different design operations. -/
theorem globalDeformation_route_iff [CompleteSpace E] (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) (solid : Set E) (x y : E)
    (hx : x ∉ solid) (hy : y ∉ solid) :
    JoinedIn (globalDeformation u '' solid)ᶜ (globalDeformation u x) (globalDeformation u y) ↔
      JoinedIn solidᶜ x y := by
  simpa only [Homeomorph.image_compl] using
    (deformationHomeomorph u K hK hu).isInducing.joinedIn_image
      (show x ∈ solidᶜ from hx) (show y ∈ solidᶜ from hy)

theorem globalDeformation_pathConnected_iff [CompleteSpace E] (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) (solid : Set E) :
    IsPathConnected (globalDeformation u '' solid)ᶜ ↔ IsPathConnected solidᶜ := by
  simpa only [Homeomorph.image_compl] using
    (deformationHomeomorph u K hK hu).isPathConnected_image (s := solidᶜ)

/-- An explicit finite-iteration error certificate for inverse queries. -/
theorem deformationInverse_iteration_error [CompleteSpace E] (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) (y initial : E) (n : ℕ) :
    dist ((deformationInverseStep u y)^[n] initial) (deformationInverse u K hK hu y) ≤
      dist initial (y - u initial) * (K : ℝ) ^ n / (1 - (K : ℝ)) := by
  exact (deformationInverseStep_contracting u K hK hu y).apriori_dist_iterate_fixedPoint_le initial n

/-- Express a generator in coherently deformed coordinates. -/
def homeomorphConjugate (phi : E ≃ₜ E) (T : E → E) (x : E) : E :=
  phi (T (phi.symm x))

/-- Flexible ambient deformation has a controlled effect on generator
contractivity in the ordinary norm. -/
theorem deformationConjugate_lipschitz [CompleteSpace E] (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) (T : E → E) (s : ℝ≥0)
    (hT : LipschitzWith s T) :
    LipschitzWith ((1 + K) * (s * (1 - K)⁻¹))
      (homeomorphConjugate (deformationHomeomorph u K hK hu) T) := by
  exact (globalDeformation_lipschitz u K hu).comp
    (hT.comp ((globalDeformation_antilipschitz u K hK hu).to_rightInverse
      (deformationInverse_right u K hK hu)))

/-- A sufficient ordinary-norm contraction condition after flexible
deformation is `s * (1 + K) < 1 - K`. -/
theorem deformationConjugate_contracting [CompleteSpace E] (u : E → E) (K : ℝ≥0)
    (hK : K < 1) (hu : LipschitzWith K u) (T : E → E) (s : ℝ≥0)
    (hT : LipschitzWith s T) (hsmall : s * (1 + K) < 1 - K) :
    ContractingWith ((1 + K) * (s * (1 - K)⁻¹))
      (homeomorphConjugate (deformationHomeomorph u K hK hu) T) := by
  refine ⟨?_, deformationConjugate_lipschitz u K hK hu T s hT⟩
  simpa only [div_eq_mul_inv, mul_comm, mul_left_comm, mul_assoc] using
    (div_lt_one (tsub_pos_iff_lt.mpr hK)).mpr hsmall

/-- Conjugating every generator deforms the entire recursive architecture
coherently, at every finite depth. -/
theorem foldr_homeomorphConjugate {I : Type*} (phi : E ≃ₜ E) (T : I → E → E)
    (word : List I) (x : E) :
    word.foldr (fun i y => homeomorphConjugate phi (T i) y) (phi x) =
      phi (word.foldr (fun i y => T i y) x) := by
  induction word with
  | nil => rfl
  | cons i word ih =>
    simp only [List.foldr_cons, ih]
    simp only [homeomorphConjugate, Homeomorph.symm_apply_apply]

end FractalSync.RecursiveArchitecture
