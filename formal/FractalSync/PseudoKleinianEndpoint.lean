import FractalSync.PseudoKleinianBranch

/-! The finite right endpoint of the inverted fixed-scale equation when the
inside-axis coefficient vanishes. These are exact-real branch equations;
shader guards and the rendered shell are outside the statement. -/

namespace FractalSync.PseudoKleinianBranch

open Set

theorem existsUnique_scale_zero_A_iff {B K : ℝ} (hB : 0 ≤ B) (hK : 0 < K) :
    (∃! k : ℝ, 1 < k ∧ H 0 B k = K) ↔ K < B / 4 := by
  constructor
  · rintro ⟨k, ⟨hk, heq⟩, _⟩
    rcases lt_or_eq_of_le hB with hBp | hBz
    · simp only [← heq, H, zero_mul, zero_div, zero_add]
      apply (div_lt_div_iff₀ (sq_pos_of_pos (by linarith : 0 < k + 1))
        (by norm_num : (0 : ℝ) < 4)).mpr
      nlinarith [mul_pos hBp (sq_pos_of_pos (sub_pos.mpr hk))]
    · simp only [← hBz, H, zero_mul, zero_div, zero_add] at heq
      exact (hK.ne' heq.symm).elim
  · intro hKB
    have h1 : H 0 B 1 = B / 4 := by norm_num [H]
    obtain ⟨R, hR, _, hRK⟩ := exists_upper_bracket (L := 1) (A := 0) le_rfl hB hK
    have hc : ContinuousOn (H 0 B) (Icc 1 R) := by
      unfold H
      simp only [zero_mul, zero_div, zero_add]
      apply (continuousOn_const.mul continuousOn_id).div
        ((continuousOn_id.add continuousOn_const).pow 2)
      exact fun x hx => pow_ne_zero 2 (ne_of_gt
        (lt_of_lt_of_le (by norm_num : (0 : ℝ) < 1 + 1) (add_le_add_right hx.1 1)))
    obtain ⟨k, hk, heq⟩ := intermediate_value_Icc' hR.le hc
      ⟨hRK.le, hKB.le.trans_eq h1.symm⟩
    have hk1 : 1 < k := lt_of_le_of_ne hk.1
      (fun h => hKB.ne ((h1.symm.trans (h.symm ▸ heq)).symm))
    exact ⟨k, ⟨hk1, heq⟩, fun j hj =>
      (H_strictAntiOn (A := 0) le_rfl hB (by linarith)).injOn hj.1 hk1
        (hj.2.trans heq.symm)⟩

theorem positive_sum_of_positive_size {A B K u : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hK : 0 < K) (hHu : H A B u = K) : 0 < A + B := by
  by_contra h
  have hA0 : A = 0 := by linarith
  have hB0 : B = 0 := by linarith
  simp only [H, hA0, hB0, zero_mul, zero_div, zero_add] at hHu
  exact hK.ne' hHu.symm

theorem scale_unique_of_positive_size {A B K u v : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hK : 0 < K) (hu : 1 < u) (hv : 1 < v) (hHu : H A B u = K)
    (hHv : H A B v = K) : u = v := by
  exact (H_strictAntiOn hA hB (positive_sum_of_positive_size hA hB hK hHu)).injOn
    hu hv (hHu.trans hHv.symm)

theorem existsUnique_scale_iff_nonneg {A B K L : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hK : 0 < K) (hL : 1 < L) :
    (∃! k : ℝ, L < k ∧ H A B k = K) ↔ K < H A B L := by
  constructor
  · intro h
    obtain ⟨u, hu, _⟩ := h
    simpa only [hu.2] using
      (H_strictAntiOn hA hB (positive_sum_of_positive_size hA hB hK hu.2))
        hL (hL.trans hu.1) hu.1
  · intro h
    exact (existsUnique_scale_iff hA hB
      (positive_sum_of_positive_size hA hB (hK.trans h) rfl) hK hL).mpr h

end FractalSync.PseudoKleinianBranch
