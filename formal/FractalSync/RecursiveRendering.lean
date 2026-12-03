import FractalSync.RecursiveContraction
import FractalSync.RecursiveFlightProjection

/-!
# From recursive geometry to a projected set error

Issue #283. These results compose actual address-generated geometry with a
fixed camera. They require a common positive near plane and a uniform transverse
bound for both sets. Clipping, occlusion and pixel-color fidelity are separate.
-/

namespace FractalSync.RecursiveFlight

open Set Filter FractalSync.RecursiveArchitecture
open scoped Topology NNReal

variable {World Screen I : Type*}
  [NormedAddCommGroup World] [NormedSpace ℝ World]
  [NormedAddCommGroup Screen] [NormedSpace ℝ Screen]

/-- Camera coordinates are contractive linear maps in the error theorem. -/
noncomputable def cameraProjection (H : World →L[ℝ] Screen) (Z : World →L[ℝ] ℝ)
    (f : ℝ) (x : World) : Screen := pinhole f (H x) (Z x)

/-- Two-sided geometric matches transfer to a Hausdorff bound on the projected
point sets. The common-domain premises prevent a hidden near-plane crossing. -/
theorem projected_hausdorff_of_matching
    (H : World →L[ℝ] Screen) (Z : World →L[ℝ] ℝ)
    (hH : ‖H‖ ≤ 1) (hZ : ‖Z‖ ≤ 1) (f : ℝ) (A C : Set World)
    (delta M eta : ℝ) (hd : 0 < delta) (hM : 0 ≤ M) (he : 0 ≤ eta)
    (hdepth : ∀ x ∈ A ∪ C, delta ≤ Z x)
    (htransverse : ∀ x ∈ A ∪ C, ‖H x‖ ≤ M)
    (hAC : ∀ x ∈ A, ∃ y ∈ C, dist x y ≤ eta)
    (hCA : ∀ y ∈ C, ∃ x ∈ A, dist y x ≤ eta) :
    Metric.hausdorffDist (cameraProjection H Z f '' A) (cameraProjection H Z f '' C) ≤
      (|f| / delta + |f| * M / delta ^ 2) * eta := by
  apply Metric.hausdorffDist_le_of_mem_dist (by positivity)
  case H1 =>
    rintro _ ⟨x, hx, rfl⟩
    obtain ⟨y, hy, hxy⟩ := hAC x hx
    refine ⟨cameraProjection H Z f y, ⟨y, hy, rfl⟩, ?_⟩
    simpa only [cameraProjection, dist_eq_norm] using
      pinhole_error_of_world_error H Z hH hZ f x y hd
        (hdepth x (Or.inl hx)) (hdepth y (Or.inr hy)) (htransverse y (Or.inr hy))
        (by simpa only [dist_eq_norm] using hxy)
  case H2 =>
    rintro _ ⟨y, hy, rfl⟩
    obtain ⟨x, hx, hyx⟩ := hCA y hy
    refine ⟨cameraProjection H Z f x, ⟨x, hx, rfl⟩, ?_⟩
    simpa only [cameraProjection, dist_eq_norm] using
      pinhole_error_of_world_error H Z hH hZ f y x hd
        (hdepth y (Or.inr hy)) (hdepth x (Or.inl hx)) (htransverse x (Or.inl hx))
        (by simpa only [dist_eq_norm] using hyx)

/-- Actual recursive set truncation now has a projected set certificate. Both
the infinite and finite geometry must satisfy the stated common camera bounds. -/
theorem projected_recursiveApproximation_error [CompleteSpace World]
    (T : I → World → World) (s : ℝ≥0) (B : ℝ) (seed : World)
    (hT : ∀ i, LipschitzWith s (T i)) (hs : s < 1) (hB0 : 0 ≤ B)
    (hB : ∀ i, dist seed (T i seed) ≤ B) (n : ℕ)
    (H : World →L[ℝ] Screen) (Z : World →L[ℝ] ℝ)
    (hH : ‖H‖ ≤ 1) (hZ : ‖Z‖ ≤ 1) (f delta M : ℝ)
    (hd : 0 < delta) (hM : 0 ≤ M)
    (hdepth : ∀ x ∈ recursiveLimitSet T seed ∪ recursiveApproximation T seed n, delta ≤ Z x)
    (htransverse : ∀ x ∈ recursiveLimitSet T seed ∪ recursiveApproximation T seed n, ‖H x‖ ≤ M) :
    Metric.hausdorffDist (cameraProjection H Z f '' recursiveLimitSet T seed)
      (cameraProjection H Z f '' recursiveApproximation T seed n) ≤
      (|f| / delta + |f| * M / delta ^ 2) * (B * (s : ℝ) ^ n / (1 - s)) := by
  have hm := recursiveApproximation_matches T s B seed hT hs hB n
  exact projected_hausdorff_of_matching H Z hH hZ f _ _ delta M _ hd hM
    (div_nonneg (mul_nonneg hB0 (pow_nonneg s.2 n))
      (sub_pos.mpr (show (s : ℝ) < 1 from hs)).le) hdepth htransverse hm.1 hm.2

/-- With camera-domain bounds uniform over refinement, the projected finite
geometry converges to the projected infinite geometry in Hausdorff distance. -/
theorem tendsto_projected_recursiveApproximation_zero [CompleteSpace World]
    (T : I → World → World) (s : ℝ≥0) (B : ℝ) (seed : World)
    (hT : ∀ i, LipschitzWith s (T i)) (hs : s < 1) (hB0 : 0 ≤ B)
    (hB : ∀ i, dist seed (T i seed) ≤ B)
    (H : World →L[ℝ] Screen) (Z : World →L[ℝ] ℝ)
    (hH : ‖H‖ ≤ 1) (hZ : ‖Z‖ ≤ 1) (f delta M : ℝ)
    (hd : 0 < delta) (hM : 0 ≤ M)
    (hdepth : ∀ n x, x ∈ recursiveLimitSet T seed ∪ recursiveApproximation T seed n → delta ≤ Z x)
    (htransverse : ∀ n x, x ∈ recursiveLimitSet T seed ∪ recursiveApproximation T seed n → ‖H x‖ ≤ M) :
    Tendsto (fun n => Metric.hausdorffDist
      (cameraProjection H Z f '' recursiveLimitSet T seed)
      (cameraProjection H Z f '' recursiveApproximation T seed n)) atTop (𝓝 0) := by
  refine squeeze_zero (fun _ => Metric.hausdorffDist_nonneg)
    (fun n => projected_recursiveApproximation_error T s B seed hT hs hB0 hB n
      H Z hH hZ f delta M hd hM (hdepth n) (htransverse n)) ?_
  simpa only [mul_zero, zero_div] using
    (((tendsto_pow_atTop_nhds_zero_of_lt_one s.2 (show (s : ℝ) < 1 from hs)).const_mul B).div_const
      (1 - (s : ℝ))).const_mul (|f| / delta + |f| * M / delta ^ 2)

end FractalSync.RecursiveFlight
