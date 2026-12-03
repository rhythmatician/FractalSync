import FractalSync.RecursiveMotionBounds
import FractalSync.RecursiveClearance
import Mathlib.Analysis.Calculus.MeanValue

/-!
# From actual recursive velocities to continuous-time clearance

Mean-value estimates turn the derivative bounds into displacement bounds.
The interval certificates below therefore cover the times between samples,
including simultaneous camera motion and nonrigid recursive deformation.
-/

namespace FractalSync.RecursiveArchitecture

open Set

variable {E I J : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- An actual velocity bound on a convex time interval controls displacement. -/
theorem motionCurve_displacement (curve : MotionCurve E) (S : Set ℝ)
    (hS : Convex ℝ S) (V : ℝ) (hv : ∀ t ∈ S, ‖curve.velocity t‖ ≤ V)
    (s t : ℝ) (hs : s ∈ S) (ht : t ∈ S) :
    dist (curve.position s) (curve.position t) ≤ V * dist s t := by
  simpa only [dist_eq_norm] using hS.norm_image_sub_le_of_norm_hasDerivWithin_le
    (fun r _ => (curve.hasVelocity r).hasDerivWithinAt) hv ht hs

/-- One sampled enclosure certifies an entire moving family between samples,
provided actual point and camera velocities satisfy uniform interval bounds. -/
theorem moving_family_sample_clearance (family : J → MotionCurve E) (camera : MotionCurve E)
    (S : Set ℝ) (hS : Convex ℝ S) (V Q : ℝ) (hV : 0 ≤ V) (hQ : 0 ≤ Q)
    (hv : ∀ i, ∀ t ∈ S, ‖(family i).velocity t‖ ≤ V)
    (hq : ∀ t ∈ S, ‖camera.velocity t‖ ≤ Q)
    (sample t radius cameraRadius margin timeRadius : ℝ) (c : E)
    (hsample : sample ∈ S) (ht : t ∈ S) (hnear : dist sample t ≤ timeRadius)
    (henclosure : ∀ i, dist ((family i).position sample) c ≤ radius)
    (hsep : radius + cameraRadius + margin + (V + Q) * timeRadius ≤
      dist c (camera.position sample)) :
    ∀ i, cameraRadius + margin ≤ dist ((family i).position t) (camera.position t) := by
  intro i
  have hmoving : dist ((family i).position sample) ((family i).position t) ≤ V * timeRadius :=
    (motionCurve_displacement (family i) S hS V (hv i) sample t hsample ht).trans
      (mul_le_mul_of_nonneg_left hnear hV)
  have hcamera : dist (camera.position sample) (camera.position t) ≤ Q * timeRadius :=
    (motionCurve_displacement camera S hS Q hq sample t hsample ht).trans
      (mul_le_mul_of_nonneg_left hnear hQ)
  linarith [henclosure i,
    dist_triangle_left c (camera.position sample) ((family i).position sample),
    dist_triangle4_right ((family i).position sample) (camera.position sample)
      ((family i).position t) (camera.position t)]

/-- At a sample time, center/operator-norm inequalities certify all affine
descendants without testing each word. -/
theorem recursiveMotion_sample_enclosure (A : I → MotionCurve (E →L[ℝ] E))
    (b : I → MotionCurve E) (x c : E) (sample radius : ℝ)
    (hx : dist x c ≤ radius)
    (hcenter : ∀ i, ‖(A i).position sample‖ * radius +
      dist ((A i).position sample c + (b i).position sample) c ≤ radius) :
    ∀ word : List I,
      dist ((recursiveMotion A b word (constantMotion x)).position sample) c ≤ radius := by
  have hLip : ∀ i, LipschitzWith ‖(A i).position sample‖₊
      (fun y => (A i).position sample y + (b i).position sample) :=
    fun i => LipschitzWith.of_dist_le_mul fun y z => by
      simpa only [dist_add_right] using ((A i).position sample).lipschitz.dist_le_mul y z
  intro word
  simpa only [recursiveMotion_position, constantMotion, Metric.mem_closedBall] using
    recursive_closedBall_enclosure (fun i y => (A i).position sample y + (b i).position sample)
      (fun i => ‖(A i).position sample‖₊) c radius hLip hcenter word x hx

/-- End-to-end certificate: finite generator bounds and one sampled root
enclosure imply clearance at every nearby time for every finite recursive address.
`R` bounds generator-local positions; `radius` is the sampled spatial enclosure.
The velocity allowance is derived from actual affine time derivatives. -/
theorem recursiveMotion_sample_clearance (A : I → MotionCurve (E →L[ℝ] E))
    (b : I → MotionCurve E) (x : E) (camera : MotionCurve E) (S : Set ℝ) (hS : Convex ℝ S)
    (s L M B D F R Q : ℝ) (hs : s < 1)
    (hL : 0 ≤ L) (hM : 0 ≤ M) (hD : 0 ≤ D) (hF : 0 ≤ F) (hQ : 0 ≤ Q)
    (hA : ∀ t ∈ S, ∀ i, ‖(A i).position t‖ ≤ s ∧ ‖(A i).velocity t‖ ≤ L ∧
      ‖(A i).acceleration t‖ ≤ M)
    (hb : ∀ t ∈ S, ∀ i, ‖(b i).position t‖ ≤ B ∧ ‖(b i).velocity t‖ ≤ D ∧
      ‖(b i).acceleration t‖ ≤ F)
    (hR : s * R + B ≤ R) (hx : ‖x‖ ≤ R)
    (hq : ∀ t ∈ S, ‖camera.velocity t‖ ≤ Q)
    (sample t radius cameraRadius margin timeRadius : ℝ) (c : E)
    (hsample : sample ∈ S) (ht : t ∈ S) (hnear : dist sample t ≤ timeRadius)
    (hxball : dist x c ≤ radius)
    (hcenter : ∀ i, ‖(A i).position sample‖ * radius +
      dist ((A i).position sample c + (b i).position sample) c ≤ radius)
    (hsep : radius + cameraRadius + margin +
      (recursiveVelocityBudget s L R D + Q) * timeRadius ≤ dist c (camera.position sample)) :
    ∀ word : List I, cameraRadius + margin ≤
      dist ((recursiveMotion A b word (constantMotion x)).position t) (camera.position t) := by
  have hV : 0 ≤ recursiveVelocityBudget s L R D :=
    div_nonneg (add_nonneg (mul_nonneg hL ((norm_nonneg x).trans hx)) hD) (sub_pos.mpr hs).le
  refine moving_family_sample_clearance (fun word => recursiveMotion A b word (constantMotion x))
    camera S hS (recursiveVelocityBudget s L R D) Q hV hQ ?_ hq
    sample t radius cameraRadius margin timeRadius c hsample ht hnear
    (recursiveMotion_sample_enclosure A b x c sample radius hxball hcenter) hsep
  exact fun word r hr =>
    (recursiveMotion_static_seed_bounds A b x r s L M B D F R hs hL hM hD hF
      (hA r hr) (hb r hr) hR hx word).2.1

end FractalSync.RecursiveArchitecture
