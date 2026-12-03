import FractalSync.RecursiveFlightProjection
import Mathlib.Analysis.Normed.Operator.LinearIsometry

/-!
# Similarity frame changes and observation continuity

Issue #283 research only. A root change transforms the world, camera and camera
coordinate maps together. These exact identities cover rotations as well as
translation and scaling. They do not preserve omitted neighboring geometry,
quantization error, clipping policy or a finite renderer's selected assets.
-/

namespace FractalSync.RecursiveFlight

variable {World Screen : Type*}
  [NormedAddCommGroup World] [NormedSpace ℝ World]
  [NormedAddCommGroup Screen] [NormedSpace ℝ Screen]

/-- A world-frame similarity, allowed to include reflection. Physical positive
scales are a specialization of the algebraic nonzero-scale projection result. -/
noncomputable def rebasePoint (s : ℝ) (Q : World ≃ₗᵢ[ℝ] World)
    (b x : World) : World := s • Q x + b

/-- Inverse world-frame coordinates when the scale is nonzero. -/
noncomputable def rebaseInverse (s : ℝ) (Q : World ≃ₗᵢ[ℝ] World)
    (b y : World) : World := Q.symm (s⁻¹ • (y - b))

/-- A common scene/camera rebase removes the translation from relative position. -/
theorem rebase_relative (s : ℝ) (Q : World ≃ₗᵢ[ℝ] World) (b x q : World) :
    rebasePoint s Q b x - rebasePoint s Q b q = s • Q (x - q) := by
  simp only [rebasePoint, add_sub_add_right_eq_sub, ← smul_sub, ← map_sub]

/-- Nonzero-scale rebasing is genuinely invertible on the whole world. -/
theorem rebase_inverse {s : ℝ} (hs : s ≠ 0) (Q : World ≃ₗᵢ[ℝ] World)
    (b x y : World) :
    rebaseInverse s Q b (rebasePoint s Q b x) = x ∧
      rebasePoint s Q b (rebaseInverse s Q b y) = y := by
  constructor <;> simp [rebasePoint, rebaseInverse, smul_smul, hs]

/-- Every pairwise distance scales uniformly, including camera clearance. -/
theorem rebase_dist (s : ℝ) (Q : World ≃ₗᵢ[ℝ] World) (b x y : World) :
    dist (rebasePoint s Q b x) (rebasePoint s Q b y) = |s| * dist x y := by
  simp only [dist_eq_norm, rebase_relative, norm_smul, Real.norm_eq_abs,
    LinearIsometryEquiv.norm_map]

/-- Camera coordinate maps must follow the world rotation. -/
noncomputable def rebaseCameraMap (H : World →L[ℝ] Screen)
    (Q : World ≃ₗᵢ[ℝ] World) : World →L[ℝ] Screen :=
  H.comp Q.symm.toLinearIsometry.toContinuousLinearMap

/-- Rotated camera axes recover the same relative coordinates up to scale. -/
theorem rebase_camera_coordinate (H : World →L[ℝ] Screen) (s : ℝ)
    (Q : World ≃ₗᵢ[ℝ] World) (b x q : World) :
    rebaseCameraMap H Q (rebasePoint s Q b x - rebasePoint s Q b q) =
      s • H (x - q) := by
  simp [rebaseCameraMap, rebase_relative]

/-- Observation in a camera frame uses relative position and fixed focal length. -/
noncomputable def frameProjection (H : World →L[ℝ] Screen)
    (Z : World →L[ℝ] ℝ) (f : ℝ) (x q : World) : Screen :=
  pinhole f (H (x - q)) (Z (x - q))

/-- A corresponding full similarity of geometry, camera and camera axes leaves
the exact projected point unchanged. Positive scale also preserves depth sign. -/
theorem frameProjection_rebase (H : World →L[ℝ] Screen) (Z : World →L[ℝ] ℝ)
    (f : ℝ) {s : ℝ} (hs : s ≠ 0) (Q : World ≃ₗᵢ[ℝ] World) (b x q : World) :
    frameProjection (rebaseCameraMap H Q) (rebaseCameraMap Z Q) f
      (rebasePoint s Q b x) (rebasePoint s Q b q) = frameProjection H Z f x q := by
  simp only [frameProjection, rebase_camera_coordinate, smul_eq_mul]
  exact pinhole_scale f (H (x - q)) (Z (x - q)) hs

/-- Even a discontinuous choice of root frame introduces no point-observation
jump when the complete scene/camera correspondence is retained. Continuity of
the underlying observation is the premise; visibility and asset selection are
outside this identity. -/
theorem continuous_rebased_projection {Time : Type*} [TopologicalSpace Time]
    (H : Time → World →L[ℝ] Screen) (Z : Time → World →L[ℝ] ℝ)
    (f s : Time → ℝ) (Q : Time → World ≃ₗᵢ[ℝ] World) (b x q : Time → World)
    (hs : ∀ t, s t ≠ 0)
    (hc : Continuous (fun t => frameProjection (H t) (Z t) (f t) (x t) (q t))) :
    Continuous (fun t => frameProjection (rebaseCameraMap (H t) (Q t))
      (rebaseCameraMap (Z t) (Q t)) (f t)
      (rebasePoint (s t) (Q t) (b t) (x t)) (rebasePoint (s t) (Q t) (b t) (q t))) := by
  exact hc.congr (fun t => (frameProjection_rebase (H t) (Z t) (f t) (hs t)
    (Q t) (b t) (x t) (q t)).symm)

/-- The actual optical derivative is also preserved, even if the coordinate
frame selection itself jumps, because the resulting observation is identical. -/
theorem hasDerivAt_rebased_projection
    (H : ℝ → World →L[ℝ] Screen) (Z : ℝ → World →L[ℝ] ℝ)
    (f s : ℝ → ℝ) (Q : ℝ → World ≃ₗᵢ[ℝ] World) (b x q : ℝ → World)
    (hs : ∀ u, s u ≠ 0) (t : ℝ) (velocity : Screen)
    (hd : HasDerivAt (fun u => frameProjection (H u) (Z u) (f u) (x u) (q u)) velocity t) :
    HasDerivAt (fun u => frameProjection (rebaseCameraMap (H u) (Q u))
      (rebaseCameraMap (Z u) (Q u)) (f u)
      (rebasePoint (s u) (Q u) (b u) (x u)) (rebasePoint (s u) (Q u) (b u) (q u)))
      velocity t := by
  convert hd using 1
  exact funext (fun u => frameProjection_rebase (H u) (Z u) (f u) (hs u)
    (Q u) (b u) (x u) (q u))

end FractalSync.RecursiveFlight
