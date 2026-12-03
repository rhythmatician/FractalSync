import FractalSync.GlobalDeformation
import Mathlib.Analysis.Normed.Module.Basic

/-!
# Local rigid yielding with a coherent transition region

The field `u(x) = chi(x) • shift` translates a selected plateau rigidly and
fixes the zero set of its scalar cutoff. In a complete normed space, the bound
`Lip(chi) * ‖shift‖ < 1` makes this a global homeomorphism, so the transition
region cannot tear or intersect.
An explicit radial plateau cutoff is supplied below. This construction cannot
move a fixed camera from inside a solid to outside it.
-/

namespace FractalSync.RecursiveArchitecture

open Set
open scoped NNReal

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Localize a rigid shift using a scalar cutoff. -/
def cutoffDisplacement (chi : E → ℝ) (shift : E) (x : E) : E := chi x • shift

theorem cutoffDisplacement_lipschitz (chi : E → ℝ) (C : ℝ≥0)
    (hchi : LipschitzWith C chi) (shift : E) :
    LipschitzWith (C * ‖shift‖₊) (cutoffDisplacement chi shift) := by
  refine LipschitzWith.of_dist_le_mul fun x y => ?_
  simp only [cutoffDisplacement, dist_eq_norm, ← sub_smul, norm_smul, NNReal.coe_mul, coe_nnnorm]
  simpa only [dist_eq_norm, mul_assoc, mul_comm, mul_left_comm] using
    mul_le_mul_of_nonneg_right (hchi.dist_le_mul x y) (norm_nonneg shift)

/-- A localized rigid shift extends to a coherent ambient homeomorphism if
its cutoff gradient budget times displacement is strictly below one. -/
noncomputable def localizedDeformationHomeomorph [CompleteSpace E]
    (chi : E → ℝ) (C : ℝ≥0) (hchi : LipschitzWith C chi) (shift : E)
    (hsmall : C * ‖shift‖₊ < 1) : E ≃ₜ E :=
  deformationHomeomorph (cutoffDisplacement chi shift) (C * ‖shift‖₊) hsmall
    (cutoffDisplacement_lipschitz chi C hchi shift)

theorem cutoffDeformation_plateau (chi : E → ℝ) (shift x : E) (hx : chi x = 1) :
    globalDeformation (cutoffDisplacement chi shift) x = x + shift := by
  simp only [globalDeformation, cutoffDisplacement, hx, one_smul]

theorem cutoffDeformation_fixed (chi : E → ℝ) (shift x : E) (hx : chi x = 0) :
    globalDeformation (cutoffDisplacement chi shift) x = x := by
  simp only [globalDeformation, cutoffDisplacement, hx, zero_smul, add_zero]

/-- A camera fixed by an injective localized deformation retains its solid
membership. Thus this construction cannot rescue an initially embedded fixed
camera. -/
theorem cutoffDeformation_fixed_membership (chi : E → ℝ) (C : ℝ≥0)
    (hchi : LipschitzWith C chi) (shift : E) (hsmall : C * ‖shift‖₊ < 1)
    (solid : Set E) (q : E) (hq : chi q = 0) :
    q ∈ globalDeformation (cutoffDisplacement chi shift) '' solid ↔ q ∈ solid := by
  simpa only [cutoffDeformation_fixed chi shift q hq] using
    (globalDeformation_antilipschitz (cutoffDisplacement chi shift) (C * ‖shift‖₊)
      hsmall (cutoffDisplacement_lipschitz chi C hchi shift)).injective.mem_set_image
      (s := solid) (a := q)

/-- A radial unit plateau with transition width `1 / gain` when `gain > 0`.
This Lipschitz construction is continuous but need not be differentiable at
the two transition boundaries. -/
noncomputable def ballPlateauCutoff (c : E) (radius : ℝ) (gain : ℝ≥0) (x : E) : ℝ :=
  max 0 (min 1 (1 - (gain : ℝ) * (dist x c - radius)))

omit [NormedSpace ℝ E] in
theorem ballPlateauCutoff_lipschitz (c : E) (radius : ℝ) (gain : ℝ≥0) :
    LipschitzWith gain (ballPlateauCutoff c radius gain) := by
  have hraw : LipschitzWith gain (fun x : E => 1 - (gain : ℝ) * (dist x c - radius)) := by
    refine LipschitzWith.of_dist_le_mul fun x y => ?_
    simpa only [dist_sub_left, Real.dist_eq, ← mul_sub, sub_sub_sub_cancel_right,
      abs_mul, abs_of_nonneg gain.coe_nonneg] using
      mul_le_mul_of_nonneg_left (abs_dist_sub_le x y c) gain.coe_nonneg
  exact (hraw.const_min 1).const_max 0

omit [NormedSpace ℝ E] in
theorem ballPlateauCutoff_range (c x : E) (radius : ℝ) (gain : ℝ≥0) :
    0 ≤ ballPlateauCutoff c radius gain x ∧ ballPlateauCutoff c radius gain x ≤ 1 := by
  exact ⟨le_max_left _ _, max_le zero_le_one (min_le_left _ _)⟩

omit [NormedSpace ℝ E] in
theorem ballPlateauCutoff_one (c x : E) (radius : ℝ) (gain : ℝ≥0)
    (hx : dist x c ≤ radius) : ballPlateauCutoff c radius gain x = 1 := by
  have hraw : 1 ≤ 1 - (gain : ℝ) * (dist x c - radius) := by
    linarith [mul_nonpos_of_nonneg_of_nonpos gain.coe_nonneg (sub_nonpos.mpr hx)]
  simp only [ballPlateauCutoff, min_eq_left hraw, max_eq_right zero_le_one]

omit [NormedSpace ℝ E] in
theorem ballPlateauCutoff_zero (c x : E) (radius : ℝ) (gain : ℝ≥0)
    (hgain : 0 < gain) (hx : radius + 1 / (gain : ℝ) ≤ dist x c) :
    ballPlateauCutoff c radius gain x = 0 := by
  have hgap : 1 ≤ (gain : ℝ) * (dist x c - radius) := by
    have hdiv : 1 / (gain : ℝ) ≤ dist x c - radius := by linarith
    simpa only [mul_comm] using (div_le_iff₀ (NNReal.coe_pos.mpr hgain)).mp hdiv
  exact max_eq_left ((min_le_right _ _).trans (sub_nonpos.mpr hgap))

/-- The cutoff never enlarges the supplied displacement budget. -/
theorem ballPlateauDisplacement_bound (c shift x : E) (radius : ℝ) (gain : ℝ≥0) :
    ‖cutoffDisplacement (ballPlateauCutoff c radius gain) shift x‖ ≤ ‖shift‖ := by
  have hrange := ballPlateauCutoff_range c x radius gain
  simpa only [cutoffDisplacement, norm_smul, Real.norm_eq_abs, abs_of_nonneg hrange.1,
    one_mul] using mul_le_mul_of_nonneg_right hrange.2 (norm_nonneg shift)

/-- The explicit ball plateau produces an ambient homeomorphism. Its inner
ball translates rigidly, its exterior halo stays fixed, and every displacement
is bounded by the requested shift. The transition width is `1 / gain`; the
strict smallness condition requires the shift to be shorter than that width. -/
theorem exists_ballPlateauHomeomorph [CompleteSpace E]
    (c shift : E) (radius : ℝ) (gain : ℝ≥0) (hgain : 0 < gain)
    (hsmall : gain * ‖shift‖₊ < 1) :
    ∃ phi : E ≃ₜ E,
      (∀ x, phi x = x + ballPlateauCutoff c radius gain x • shift) ∧
      (∀ x, dist x c ≤ radius → phi x = x + shift) ∧
      (∀ x, radius + 1 / (gain : ℝ) ≤ dist x c → phi x = x) ∧
      (∀ x, dist (phi x) x ≤ ‖shift‖) := by
  let phi := localizedDeformationHomeomorph (ballPlateauCutoff c radius gain) gain
    (ballPlateauCutoff_lipschitz c radius gain) shift hsmall
  refine ⟨phi, fun x => rfl, ?_, ?_, ?_⟩
  · exact fun x hx => cutoffDeformation_plateau _ shift x
      (ballPlateauCutoff_one c x radius gain hx)
  · exact fun x hx => cutoffDeformation_fixed _ shift x
      (ballPlateauCutoff_zero c x radius gain hgain hx)
  · intro x
    change dist (x + cutoffDisplacement (ballPlateauCutoff c radius gain) shift x) x ≤
      ‖shift‖
    simpa only [dist_eq_norm, add_sub_cancel_left] using
      ballPlateauDisplacement_bound c shift x radius gain

end FractalSync.RecursiveArchitecture
