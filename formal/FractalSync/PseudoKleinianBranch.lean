import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Regular inverted fixed branches of the pseudo-Kleinian outer map

These are exact-real statements for the piecewise fold and inversion formula.
The renderer's numerical radius floor, bailout, finite terminal geometry and
offset shell are not part of this map. A branch root is not a visible-feature
certificate.
-/

namespace FractalSync.PseudoKleinianBranch

open Set

/-- Squared folded radius times the conformal scale on a fixed branch. -/
noncomputable def H (A B k : ℝ) : ℝ :=
  A * k / (k - 1) ^ 2 + B * k / (k + 1) ^ 2

/-- The scalar equation has a strictly negative derivative on every nondegenerate
branch, as established below. -/
theorem hasDerivAt_H (A B k : ℝ) (hk : 1 < k) :
    HasDerivAt (H A B)
      (-(A * (k + 1) / (k - 1) ^ 3) - B * (k - 1) / (k + 1) ^ 3) k := by
  have hm : k - 1 ≠ 0 := ne_of_gt (sub_pos.mpr hk)
  have hp : k + 1 ≠ 0 := ne_of_gt (by linarith)
  convert (((hasDerivAt_id k).const_mul A).div
    (((hasDerivAt_id k).sub_const 1).pow 2) (pow_ne_zero 2 hm)).add
    (((hasDerivAt_id k).const_mul B).div
      (((hasDerivAt_id k).add_const 1).pow 2) (pow_ne_zero 2 hp)) using 1
  simp only [id_eq, Pi.pow_apply, Nat.cast_ofNat, Nat.reduceSub, pow_one, mul_one]
  field_simp [hm, hp]
  ring

theorem H_strictAntiOn {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hAB : 0 < A + B) : StrictAntiOn (H A B) (Ioi 1) := by
  apply strictAntiOn_of_deriv_neg (convex_Ioi 1)
  · exact fun k hk => (hasDerivAt_H A B k hk).continuousAt.continuousWithinAt
  · intro k hk
    have hk1 : 1 < k := by simpa only [interior_Ioi, mem_Ioi] using hk
    rw [(hasDerivAt_H A B k hk1).deriv]
    have hm : 0 < k - 1 := sub_pos.mpr hk1
    have hp : 0 < k + 1 := by linarith
    rcases lt_or_eq_of_le hA with hAp | hAz
    · linarith [div_pos (mul_pos hAp hp) (pow_pos hm 3),
        div_nonneg (mul_nonneg hB hm.le) (pow_nonneg hp.le 3)]
    · have hBp : 0 < B := by linarith
      linarith [div_nonneg (mul_nonneg hA hp.le) (pow_nonneg hm.le 3),
        div_pos (mul_pos hBp hm) (pow_pos hp 3)]

theorem H_le_tail {A B k : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (hk : 2 ≤ k) :
    H A B k ≤ 4 * (A + B) / k := by
  have hk0 : 0 < k := by linarith
  have hm : 0 < k - 1 := by linarith
  have hp : 0 < k + 1 := by linarith
  have hminus : k / (k - 1) ^ 2 ≤ 4 / k := by
    apply (div_le_div_iff₀ (pow_pos hm 2) hk0).mpr
    nlinarith [sq_nonneg (k - 2)]
  have hplus : k / (k + 1) ^ 2 ≤ 4 / k := by
    apply (div_le_div_iff₀ (pow_pos hp 2) hk0).mpr
    nlinarith [sq_nonneg k]
  calc
    H A B k = A * (k / (k - 1) ^ 2) + B * (k / (k + 1) ^ 2) := by
      simp only [H, mul_div_assoc]
    _ ≤ A * (4 / k) + B * (4 / k) :=
      add_le_add (mul_le_mul_of_nonneg_left hminus hA)
        (mul_le_mul_of_nonneg_left hplus hB)
    _ = 4 * (A + B) / k := by ring

theorem exists_upper_bracket {A B K L : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hK : 0 < K) : ∃ R : ℝ, L < R ∧ 1 < R ∧ H A B R < K := by
  let R := |L| + 2 + 4 * (A + B) / K
  have hq : 0 ≤ 4 * (A + B) / K := by positivity
  have hR2 : 2 ≤ R := by dsimp [R]; linarith [abs_nonneg L]
  refine ⟨R, ?_, by linarith, lt_of_le_of_lt (H_le_tail hA hB hR2) ?_⟩
  · dsimp [R]
    linarith [le_abs_self L]
  · apply (div_lt_iff₀ (show 0 < R by linarith)).mpr
    have heq : 4 * (A + B) / K * K = 4 * (A + B) := div_mul_cancel₀ _ hK.ne'
    dsimp [R]
    nlinarith [mul_nonneg hK.le (abs_nonneg L)]

/-- The branch threshold is strict. At the boundary itself the candidate has
reached a fold seam or another excluded equality. -/
theorem existsUnique_scale_iff {A B K L : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hAB : 0 < A + B) (hK : 0 < K) (hL : 1 < L) :
    (∃! k : ℝ, L < k ∧ H A B k = K) ↔ K < H A B L := by
  constructor
  · rintro ⟨k, ⟨hLk, hk⟩, _⟩
    simpa only [hk] using (H_strictAntiOn hA hB hAB) hL (hL.trans hLk) hLk
  · intro hKL
    obtain ⟨R, hLR, _, hRK⟩ := exists_upper_bracket (L := L) hA hB hK
    have hc : ContinuousOn (H A B) (Icc L R) := fun k hk =>
      (hasDerivAt_H A B k (hL.trans_le hk.1)).continuousAt.continuousWithinAt
    obtain ⟨k, hk, heq⟩ := intermediate_value_Icc' hLR.le hc ⟨hRK.le, hKL.le⟩
    have hLk : L < k := lt_of_le_of_ne hk.1 (fun h => hKL.ne (h ▸ heq).symm)
    exact ⟨k, ⟨hLk, heq⟩, fun j hj =>
      (H_strictAntiOn hA hB hAB).injOn (hL.trans hj.1) (hL.trans hLk)
        (hj.2.trans heq.symm)⟩

/-- A positive inside-axis coefficient gives a unique inverted scale for every
positive inversion size, before the separate fold-admissibility test. -/
theorem existsUnique_scale_of_A_pos {A B K : ℝ} (hA : 0 < A) (hB : 0 ≤ B)
    (hK : 0 < K) : ∃! k : ℝ, 1 < k ∧ H A B k = K := by
  let L := 1 + A / K
  have hL : 1 < L := lt_add_of_pos_right 1 (div_pos hA hK)
  have heq : A * L / (L - 1) ^ 2 = K + K ^ 2 / A := by
    dsimp [L]
    field_simp [hA.ne', hK.ne']
    ring
  have hbracket : K < H A B L := by
    dsimp [H]
    linarith [div_pos (pow_pos hK 2) hA,
      div_nonneg (mul_nonneg hB (show 0 ≤ L by linarith)) (sq_nonneg (L + 1))]
  obtain ⟨k, hk, _⟩ := (existsUnique_scale_iff hA.le hB
    (add_pos_of_pos_of_nonneg hA hB) hK hL).mpr hbracket
  exact ⟨k, ⟨hL.trans hk.1, hk.2⟩, fun j hj =>
    (H_strictAntiOn hA.le hB (add_pos_of_pos_of_nonneg hA hB)).injOn hj.1
      (hL.trans hk.1) (hj.2.trans hk.2.symm)⟩

end FractalSync.PseudoKleinianBranch
