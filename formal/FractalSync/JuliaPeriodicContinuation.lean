import FractalSync.JuliaEyeDynamics
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.ContDiff

/-!
# Continuing a marked periodic point of a changing quadratic Julia map

The landmark in this file is a marked zero of `f_c^[n](z) - z`, not an
image-derived aperture centroid. Simplicity of that zero is the condition
`spatialSensitivity n c z ≠ 1`. It gives a locally unique analytic branch.
The complex derivative of the branch is exactly
`parameterSensitivity n c z / (1 - spatialSensitivity n c z)`.
The same argument continues a noncritical preimage of an analytic moving
landmark, with derivative `(target' - parameterSensitivity) / spatialSensitivity`.
Strict differentiability supplies a finite local Lipschitz bound, and a
real-time parameter curve has the corresponding exact instantaneous speed.

No theorem identifies an arbitrary visible spiral with one of these roots,
asserts that an unmarked root keeps its label along a parameter loop, or
certifies floating-point root finding.
-/

noncomputable section

namespace FractalSync.JuliaPeriodicContinuation

open Filter Topology
open scoped ContDiff NNReal
open FractalSync.PeriodTwoAttachment (quadratic)
open ContinuousLinearMap (fst snd)

/-- The actual quadratic forward orbit, including its initial point. -/
def orbit : ℕ → ℂ → ℂ → ℂ
  | 0, _, z => z
  | n + 1, c, z => quadratic c (orbit n c z)

/-- The recursive orbit is the standard function iterate. -/
theorem orbit_eq_iterate (n : ℕ) (c z : ℂ) : orbit n c z = (quadratic c)^[n] z := by
  induction n with
  | zero => rfl
  | succ n ih => simpa only [orbit, Function.iterate_succ_apply'] using congrArg (quadratic c) ih

/-- Derivative of the finite iterate with respect to its initial point. -/
def spatialSensitivity : ℕ → ℂ → ℂ → ℂ
  | 0, _, _ => 1
  | n + 1, c, z => 2 * orbit n c z * spatialSensitivity n c z

/-- Derivative of the finite iterate with respect to the parameter, holding
the initial point fixed. -/
def parameterSensitivity : ℕ → ℂ → ℂ → ℂ
  | 0, _, _ => 0
  | n + 1, c, z => 2 * orbit n c z * parameterSensitivity n c z + 1

/-- The multiplier is the product of the one-step spatial derivatives along
the marked orbit. -/
theorem spatialSensitivity_eq_product (n : ℕ) (c z : ℂ) :
    spatialSensitivity n c z = ∏ k ∈ Finset.range n, 2 * orbit k c z := by
  induction n with
  | zero => simp [spatialSensitivity]
  | succ n ih => simp [spatialSensitivity, Finset.prod_range_succ, ih, mul_comm]

/-- The spatial derivative vanishes exactly when the marked orbit passes
through the critical point `0` before its final step. -/
theorem spatialSensitivity_eq_zero_iff (n : ℕ) (c z : ℂ) :
    spatialSensitivity n c z = 0 ↔ ∃ k < n, orbit k c z = 0 := by
  rw [spatialSensitivity_eq_product]
  simp [Finset.prod_eq_zero_iff]

/-- The joint differential acts on parameter displacement first and landmark
displacement second. -/
def orbitDifferential (n : ℕ) (c z : ℂ) : (ℂ × ℂ) →L[ℂ] ℂ :=
  parameterSensitivity n c z • fst ℂ ℂ ℂ + spatialSensitivity n c z • snd ℂ ℂ ℂ

/-- The sensitivity recurrences are the actual joint differential of the
quadratic iterate. -/
theorem hasFDerivAt_orbit (n : ℕ) (c z : ℂ) :
    HasFDerivAt (fun v : ℂ × ℂ => orbit n v.1 v.2)
      (orbitDifferential n c z) (c, z) := by
  induction n with
  | zero =>
    apply (hasFDerivAt_snd : HasFDerivAt (@Prod.snd ℂ ℂ) (snd ℂ ℂ ℂ) (c, z)).congr_fderiv
    apply ContinuousLinearMap.ext
    simp [orbitDifferential, parameterSensitivity, spatialSensitivity]
  | succ n ih =>
    have h := (ih.pow 2).add hasFDerivAt_fst
    apply h.congr_fderiv
    apply ContinuousLinearMap.ext
    intro v
    simp [orbitDifferential, parameterSensitivity, spatialSensitivity, nsmul_eq_mul,
      add_mul, mul_assoc, add_right_comm]

/-- Finite quadratic iterates are analytic jointly in parameter and point. -/
theorem contDiff_orbit (n : ℕ) :
    ContDiff ℂ ω (fun v : ℂ × ℂ => orbit n v.1 v.2) := by
  induction n with
  | zero => exact contDiff_snd
  | succ n ih => exact (ih.pow 2).add contDiff_fst

private theorem hasFDerivAt_periodicResidual (n : ℕ) (c z : ℂ) :
    HasFDerivAt (fun v : ℂ × ℂ => orbit n v.1 v.2 - v.2)
      (parameterSensitivity n c z • fst ℂ ℂ ℂ +
        (spatialSensitivity n c z - 1) • snd ℂ ℂ ℂ) (c, z) := by
  apply ((hasFDerivAt_orbit n c z).sub hasFDerivAt_snd).congr_fderiv
  apply ContinuousLinearMap.ext
  simp [orbitDifferential, sub_mul, add_sub_assoc]

private def triangular (b a : ℂ) : (ℂ × ℂ) →L[ℂ] (ℂ × ℂ) :=
  (fst ℂ ℂ ℂ).prod (b • fst ℂ ℂ ℂ + a • snd ℂ ℂ ℂ)

private theorem triangular_ker (b a : ℂ) (ha : a ≠ 0) :
    LinearMap.ker (triangular b a) = ⊥ := by
  rw [LinearMapClass.ker_eq_bot]
  intro x y hxy
  have hx : x.1 = y.1 := by simpa [triangular] using congrArg Prod.fst hxy
  apply Prod.ext hx
  apply mul_left_cancel₀ ha
  simpa [triangular, hx] using congrArg Prod.snd hxy

private theorem triangular_range (b a : ℂ) (ha : a ≠ 0) :
    LinearMap.range (triangular b a) = ⊤ := by
  rw [LinearMap.range_eq_top]
  intro y
  refine ⟨(y.1, (y.2 - b * y.1) / a), ?_⟩
  simp [triangular, mul_div_cancel₀ _ ha]

/-- The analytic implicit-function theorem in the scalar complex form needed
for marked roots. It includes uniqueness among nearby roots. -/
private theorem exists_local_zero {f : ℂ × ℂ → ℂ} {c z a b : ℂ}
    (hf : ContDiffAt ℂ ω f (c, z))
    (hderiv : HasFDerivAt f (b • fst ℂ ℂ ℂ + a • snd ℂ ℂ ℂ) (c, z))
    (hzero : f (c, z) = 0) (ha : a ≠ 0) :
    ∃ p : ℂ → ℂ, p c = z ∧ ContDiffAt ℂ ω p c ∧
      (∀ᶠ u in 𝓝 c, f (u, p u) = 0) ∧
      (∀ᶠ v in 𝓝 (c, z), f v = 0 → p v.1 = v.2) := by
  let e := ContinuousLinearEquiv.ofBijective (triangular b a)
    (triangular_ker b a ha) (triangular_range b a ha)
  let F : ℂ × ℂ → ℂ × ℂ := fun v => (v.1, f v)
  have hF : ContDiffAt ℂ ω F (c, z) := contDiffAt_fst.prodMk hf
  have hFderiv : HasFDerivAt F (e : (ℂ × ℂ) →L[ℂ] ℂ × ℂ) (c, z) := by
    simpa only [e, ContinuousLinearEquiv.coe_ofBijective, triangular] using
      (hasFDerivAt_fst.prodMk hderiv)
  let g := hF.localInverse hFderiv (by simp)
  have hFzero : F (c, z) = (c, 0) := by simp only [F, hzero]
  have hgc : g (c, 0) = (c, z) := by
    simpa only [hFzero] using hF.localInverse_apply_image hFderiv (by simp)
  have hg : ContDiffAt ℂ ω g (c, 0) := by
    simpa only [hFzero] using hF.to_localInverse hFderiv (by simp)
  have hright : ∀ᶠ y in 𝓝 (c, (0 : ℂ)), F (g y) = y := by
    simpa only [hFzero] using
      (hF.hasStrictFDerivAt' hFderiv (by simp)).eventually_right_inverse
  let p : ℂ → ℂ := fun u => (g (u, 0)).2
  refine ⟨p, congrArg Prod.snd hgc,
    (hg.comp c (contDiffAt_id.prodMk contDiffAt_const)).snd, ?_, ?_⟩
  · have hm : Tendsto (fun u : ℂ => (u, (0 : ℂ))) (𝓝 c) (𝓝 (c, 0)) :=
      tendsto_id.prodMk_nhds tendsto_const_nhds
    filter_upwards [hm.eventually hright] with u hu
    have hpair : (u, p u) = g (u, 0) :=
      Prod.ext (congrArg Prod.fst hu).symm rfl
    exact (congrArg f hpair).trans (congrArg Prod.snd hu)
  · filter_upwards [(hF.hasStrictFDerivAt' hFderiv (by simp)).eventually_left_inverse]
      with v hv
    intro hvzero
    simpa only [p, g, ContDiffAt.localInverse, F, hvzero] using congrArg Prod.snd hv

/-- Every simple marked periodic root has a locally unique analytic continuation.
The equation is period dividing `n`; minimal period and Julia-set membership
are not asserted by this theorem. -/
theorem exists_periodic_branch (n : ℕ) (c z : ℂ)
    (hz : orbit n c z = z) (hsimple : spatialSensitivity n c z ≠ 1) :
    ∃ p : ℂ → ℂ, p c = z ∧ ContDiffAt ℂ ω p c ∧
      (∀ᶠ u in 𝓝 c, orbit n u (p u) = p u) ∧
      (∀ᶠ v in 𝓝 (c, z), orbit n v.1 v.2 = v.2 → p v.1 = v.2) := by
  simpa only [sub_eq_zero] using
    (exists_local_zero ((contDiff_orbit n).contDiffAt.sub contDiffAt_snd)
      (hasFDerivAt_periodicResidual n c z) (sub_eq_zero.mpr hz) (sub_ne_zero.mpr hsimple))

/-- Chain rule with both the parameter and the initial landmark moving. -/
theorem hasDerivAt_orbit_branch (n : ℕ) {p : ℂ → ℂ} {c d : ℂ}
    (hp : HasDerivAt p d c) :
    HasDerivAt (fun u => orbit n u (p u))
      (parameterSensitivity n c (p c) + spatialSensitivity n c (p c) * d) c := by
  simpa [Function.comp_def, orbitDifferential] using
    (hasFDerivAt_orbit n c (p c)).comp_hasDerivAt c ((hasDerivAt_id c).prodMk hp)

/-- Exact parameter sensitivity of a simple periodic landmark. The denominator
is the complex gap from multiplier `1`, not the gap of its modulus from `1`. -/
theorem periodic_branch_derivative (n : ℕ) {p : ℂ → ℂ} {c d : ℂ}
    (hp : HasDerivAt p d c)
    (hperiod : ∀ᶠ u in 𝓝 c, orbit n u (p u) = p u)
    (hsimple : spatialSensitivity n c (p c) ≠ 1) :
    d = parameterSensitivity n c (p c) / (1 - spatialSensitivity n c (p c)) := by
  have hlinear := ((hasDerivAt_orbit_branch n hp).congr_of_eventuallyEq
    (Filter.EventuallyEq.symm hperiod)).unique hp
  apply (eq_div_iff (sub_ne_zero.mpr hsimple.symm)).2
  linear_combination -hlinear

/-- Analytic continuation gives strict differentiability with the computed
susceptibility, which in turn controls finite nearby displacements. -/
theorem periodic_branch_hasStrictDerivAt (n : ℕ) {p : ℂ → ℂ} {c : ℂ}
    (hp : ContDiffAt ℂ ω p c)
    (hperiod : ∀ᶠ u in 𝓝 c, orbit n u (p u) = p u)
    (hsimple : spatialSensitivity n c (p c) ≠ 1) :
    HasStrictDerivAt p
      (parameterSensitivity n c (p c) / (1 - spatialSensitivity n c (p c))) c := by
  have hs := (hp.hasStrictFDerivAt (by simp)).hasStrictDerivAt
  exact hs.congr_deriv (periodic_branch_derivative n hs.hasDerivAt hperiod hsimple)

/-- A real-time parameter curve moves the continued landmark by the complex
susceptibility times the parameter velocity. -/
theorem periodic_branch_time_derivative (n : ℕ) {p : ℂ → ℂ} {parameter : ℝ → ℂ}
    {t : ℝ} {velocity : ℂ} (hparameter : HasDerivAt parameter velocity t)
    (hp : ContDiffAt ℂ ω p (parameter t))
    (hperiod : ∀ᶠ u in 𝓝 (parameter t), orbit n u (p u) = p u)
    (hsimple : spatialSensitivity n (parameter t) (p (parameter t)) ≠ 1) :
    HasDerivAt (fun s => p (parameter s))
      (velocity * (parameterSensitivity n (parameter t) (p (parameter t)) /
        (1 - spatialSensitivity n (parameter t) (p (parameter t))))) t := by
  simpa only [Function.comp_def, smul_eq_mul] using
    (periodic_branch_hasStrictDerivAt n hp hperiod hsimple).hasDerivAt.scomp t hparameter

/-- The exact instantaneous landmark speed is independent of the direction of
parameter motion, once its magnitude and the complex susceptibility are fixed. -/
theorem periodic_branch_time_speed (n : ℕ) {p : ℂ → ℂ} {parameter : ℝ → ℂ}
    {t : ℝ} {velocity : ℂ} (hparameter : HasDerivAt parameter velocity t)
    (hp : ContDiffAt ℂ ω p (parameter t))
    (hperiod : ∀ᶠ u in 𝓝 (parameter t), orbit n u (p u) = p u)
    (hsimple : spatialSensitivity n (parameter t) (p (parameter t)) ≠ 1) :
    ‖deriv (fun s => p (parameter s)) t‖ =
      ‖velocity‖ * (‖parameterSensitivity n (parameter t) (p (parameter t))‖ /
        ‖1 - spatialSensitivity n (parameter t) (p (parameter t))‖) := by
  rw [(periodic_branch_time_derivative n hparameter hp hperiod hsimple).deriv,
    norm_mul, norm_div]

/-- Any strict upper bound on the susceptibility is a finite-displacement
Lipschitz constant on some parameter neighborhood. The radius is existential. -/
theorem periodic_branch_locally_lipschitz (n : ℕ) {p : ℂ → ℂ} {c : ℂ}
    (hp : ContDiffAt ℂ ω p c)
    (hperiod : ∀ᶠ u in 𝓝 c, orbit n u (p u) = p u)
    (hsimple : spatialSensitivity n c (p c) ≠ 1) (K : ℝ≥0)
    (hK : ‖parameterSensitivity n c (p c) / (1 - spatialSensitivity n c (p c))‖ < K) :
    ∃ s ∈ 𝓝 c, LipschitzOnWith K p s := by
  apply (periodic_branch_hasStrictDerivAt n hp hperiod hsimple).hasStrictFDerivAt.exists_lipschitzOnWith_of_nnnorm_lt K
  change ‖ContinuousLinearMap.smulRight (1 : ℂ →L[ℂ] ℂ) _‖ < (K : ℝ)
  simpa [ContinuousLinearMap.norm_smulRight_apply] using hK

private theorem hasFDerivAt_targetResidual (n : ℕ) {p : ℂ → ℂ} {c z d : ℂ}
    (hp : HasDerivAt p d c) :
    HasFDerivAt (fun v : ℂ × ℂ => orbit n v.1 v.2 - p v.1)
      ((parameterSensitivity n c z - d) • fst ℂ ℂ ℂ +
        spatialSensitivity n c z • snd ℂ ℂ ℂ) (c, z) := by
  apply ((hasFDerivAt_orbit n c z).sub
    (hp.comp_hasFDerivAt (c, z) hasFDerivAt_fst)).congr_fderiv
  apply ContinuousLinearMap.ext
  simp [orbitDifferential, sub_mul, sub_add_eq_add_sub]

/-- A noncritical preimage of an analytic moving landmark also has a locally
unique analytic continuation. This covers marked inverse addresses. -/
theorem exists_preimage_branch (n : ℕ) (c z : ℂ) {target : ℂ → ℂ}
    (htarget : ContDiffAt ℂ ω target c)
    (hz : orbit n c z = target c) (hregular : spatialSensitivity n c z ≠ 0) :
    ∃ p : ℂ → ℂ, p c = z ∧ ContDiffAt ℂ ω p c ∧
      (∀ᶠ u in 𝓝 c, orbit n u (p u) = target u) ∧
      (∀ᶠ v in 𝓝 (c, z), orbit n v.1 v.2 = target v.1 → p v.1 = v.2) := by
  simpa only [sub_eq_zero] using
    (exists_local_zero
      ((contDiff_orbit n).contDiffAt.sub (htarget.comp (c, z) contDiffAt_fst))
      (hasFDerivAt_targetResidual n (htarget.differentiableAt (by simp)).hasDerivAt)
      (sub_eq_zero.mpr hz) hregular)

/-- Exact sensitivity of a marked inverse address. Critical orbit points, where
the spatial derivative vanishes, obstruct this simple-root continuation. -/
theorem preimage_branch_derivative (n : ℕ) {p target : ℂ → ℂ} {c d targetDeriv : ℂ}
    (hp : HasDerivAt p d c) (htarget : HasDerivAt target targetDeriv c)
    (hpreimage : ∀ᶠ u in 𝓝 c, orbit n u (p u) = target u)
    (hregular : spatialSensitivity n c (p c) ≠ 0) :
    d = (targetDeriv - parameterSensitivity n c (p c)) / spatialSensitivity n c (p c) := by
  have hlinear := ((hasDerivAt_orbit_branch n hp).congr_of_eventuallyEq
    (Filter.EventuallyEq.symm hpreimage)).unique htarget
  apply (eq_div_iff hregular).2
  linear_combination hlinear

end FractalSync.JuliaPeriodicContinuation
