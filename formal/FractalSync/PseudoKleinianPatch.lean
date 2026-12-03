import FractalSync.PseudoKleinianGeometry
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Finite recursive patches of an inverse branch

Exact secant distances provide finite-neighborhood bounds, not only a derivative
at a marked point. The invariant-ball results concern the extended inverse-branch
formula. Applying them to a piecewise itinerary additionally requires the whole
ball to satisfy that itinerary's fold and inversion conditions. Renderer floors,
bailouts, finite terminal geometry, and shell offsets are outside these statements.
-/

namespace FractalSync.PseudoKleinianGeometry

open Filter
open scoped Topology

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Exact distortion of finite secants under the actual inverse-branch formula. -/
theorem inverseBranch_dist (Q : E ≃ₗᵢ[ℝ] E) (t C : E) (R : ℝ)
    {x y : E} (hx : x ≠ C) (hy : y ≠ C) :
    dist (inverseBranch Q t C R x) (inverseBranch Q t C R y) =
      R ^ 2 / (dist x C * dist y C) * dist x y := by
  simp only [inverseBranch, LinearIsometryEquiv.dist_map, dist_sub_right]
  rw [EuclideanGeometry.dist_inversion_inversion (sub_ne_zero.mpr hx) (sub_ne_zero.mpr hy)]
  simp only [dist_zero_right, ← dist_eq_norm, dist_sub_right]

omit [InnerProductSpace ℝ E] in
/-- A closed ball separated from the inversion center has a uniform distance margin. -/
theorem patch_center_lower {p C x : E} {r : ℝ} (hx : dist x p ≤ r) :
    dist p C - r ≤ dist x C := by
  linarith [dist_triangle_left p C x]

/-- Radial finite-patch estimate around an actual fixed point. -/
theorem inverseBranch_radial_bound (Q : E ≃ₗᵢ[ℝ] E) (t C : E) (R : ℝ)
    {p x : E} {r : ℝ} (hp : inverseBranch Q t C R p = p)
    (hr : 0 ≤ r) (hrd : r < dist p C) (hx : dist x p ≤ r) :
    dist (inverseBranch Q t C R x) p ≤
      (R ^ 2 / (dist p C * (dist p C - r))) * dist x p := by
  have hd : 0 < dist p C := hr.trans_lt hrd
  have hmargin : 0 < dist p C - r := sub_pos.mpr hrd
  have hlow : dist p C - r ≤ dist x C := patch_center_lower hx
  have hdist := inverseBranch_dist Q t C R (dist_pos.mp (hmargin.trans_le hlow)) (dist_pos.mp hd)
  rw [hp] at hdist
  rw [hdist]
  apply mul_le_mul_of_nonneg_right _ dist_nonneg
  apply div_le_div_of_nonneg_left (sq_nonneg R) (mul_pos hd hmargin)
  simpa only [mul_comm (dist p C)] using mul_le_mul_of_nonneg_left hlow hd.le

/-- A strict finite radial contraction preserves the entire closed ball. -/
theorem inverseBranch_invariant_ball (Q : E ≃ₗᵢ[ℝ] E) (t C : E) (R : ℝ)
    {p : E} {r : ℝ} (hp : inverseBranch Q t C R p = p)
    (hr : 0 ≤ r) (hrd : r < dist p C)
    (hcontract : R ^ 2 < dist p C * (dist p C - r)) :
    Set.MapsTo (inverseBranch Q t C R) (Metric.closedBall p r) (Metric.closedBall p r) := by
  intro x hx
  have hd : 0 < dist p C := hr.trans_lt hrd
  have hq : R ^ 2 / (dist p C * (dist p C - r)) < 1 :=
    (div_lt_one (mul_pos hd (sub_pos.mpr hrd))).mpr hcontract
  have hb := inverseBranch_radial_bound Q t C R hp hr hrd (Metric.mem_closedBall.mp hx)
  change dist (inverseBranch Q t C R x) p ≤ r
  linarith [mul_le_mul_of_nonneg_right hq.le (dist_nonneg (x := x) (y := p)),
    Metric.mem_closedBall.mp hx]

theorem inverseBranch_iterate_mem_closedBall (Q : E ≃ₗᵢ[ℝ] E) (t C : E) (R : ℝ)
    {p x : E} {r : ℝ} (hp : inverseBranch Q t C R p = p)
    (hr : 0 ≤ r) (hrd : r < dist p C)
    (hcontract : R ^ 2 < dist p C * (dist p C - r))
    (hx : x ∈ Metric.closedBall p r) (n : ℕ) :
    (inverseBranch Q t C R)^[n] x ∈ Metric.closedBall p r :=
  (inverseBranch_invariant_ball Q t C R hp hr hrd hcontract).iterate n hx

/-- Every finite inverse-return depth obeys the same geometric radius estimate. -/
theorem inverseBranch_iterate_dist_le (Q : E ≃ₗᵢ[ℝ] E) (t C : E) (R : ℝ)
    {p x : E} {r : ℝ} (hp : inverseBranch Q t C R p = p)
    (hr : 0 ≤ r) (hrd : r < dist p C)
    (hcontract : R ^ 2 < dist p C * (dist p C - r))
    (hx : x ∈ Metric.closedBall p r) (n : ℕ) :
    dist ((inverseBranch Q t C R)^[n] x) p ≤
      (R ^ 2 / (dist p C * (dist p C - r))) ^ n * dist x p := by
  let q := R ^ 2 / (dist p C * (dist p C - r))
  have hq : 0 ≤ q := div_nonneg (sq_nonneg R) (mul_nonneg dist_nonneg (sub_nonneg.mpr hrd.le))
  change dist ((inverseBranch Q t C R)^[n] x) p ≤ q ^ n * dist x p
  induction n with
  | zero => simp
  | succ n ih =>
    have hn := inverseBranch_iterate_mem_closedBall Q t C R hp hr hrd hcontract hx n
    rw [Function.iterate_succ_apply']
    calc
      dist (inverseBranch Q t C R ((inverseBranch Q t C R)^[n] x)) p ≤
          q * dist ((inverseBranch Q t C R)^[n] x) p :=
        inverseBranch_radial_bound Q t C R hp hr hrd (Metric.mem_closedBall.mp hn)
      _ ≤ q * (q ^ n * dist x p) := mul_le_mul_of_nonneg_left ih hq
      _ = q ^ (n + 1) * dist x p := by ring

/-- A point in the finite invariant patch converges to the supplied fixed point. -/
theorem inverseBranch_iterate_tendsto (Q : E ≃ₗᵢ[ℝ] E) (t C : E) (R : ℝ)
    {p x : E} {r : ℝ} (hp : inverseBranch Q t C R p = p)
    (hr : 0 ≤ r) (hrd : r < dist p C)
    (hcontract : R ^ 2 < dist p C * (dist p C - r))
    (hx : x ∈ Metric.closedBall p r) :
    Tendsto (fun n : ℕ => (inverseBranch Q t C R)^[n] x) atTop (𝓝 p) := by
  apply tendsto_iff_dist_tendsto_zero.mpr
  have hq0 : 0 ≤ R ^ 2 / (dist p C * (dist p C - r)) :=
    div_nonneg (sq_nonneg R) (mul_nonneg dist_nonneg (sub_nonneg.mpr hrd.le))
  have hq1 : R ^ 2 / (dist p C * (dist p C - r)) < 1 :=
    (div_lt_one (mul_pos (hr.trans_lt hrd) (sub_pos.mpr hrd))).mpr hcontract
  have hlimit := (tendsto_pow_atTop_nhds_zero_of_lt_one hq0 hq1).mul_const (dist x p)
  exact squeeze_zero (fun _ => dist_nonneg)
    (inverseBranch_iterate_dist_le Q t C R hp hr hrd hcontract hx)
    (by simpa only [zero_mul] using hlimit)

/-- Uniform finite secant bound for any two points in the separated ball.
No fixed-point assumption is needed for this pairwise estimate. -/
theorem inverseBranch_pairwise_bound (Q : E ≃ₗᵢ[ℝ] E) (t C : E) (R : ℝ)
    {p x y : E} {r : ℝ} (hrd : r < dist p C)
    (hx : dist x p ≤ r) (hy : dist y p ≤ r) :
    dist (inverseBranch Q t C R x) (inverseBranch Q t C R y) ≤
      (R ^ 2 / (dist p C - r) ^ 2) * dist x y := by
  have hmargin : 0 < dist p C - r := sub_pos.mpr hrd
  have hlowx : dist p C - r ≤ dist x C := patch_center_lower hx
  have hlowy : dist p C - r ≤ dist y C := patch_center_lower hy
  rw [inverseBranch_dist Q t C R (dist_pos.mp (hmargin.trans_le hlowx))
    (dist_pos.mp (hmargin.trans_le hlowy))]
  apply mul_le_mul_of_nonneg_right _ dist_nonneg
  apply div_le_div_of_nonneg_left (sq_nonneg R) (sq_pos_of_pos hmargin)
  simpa only [pow_two] using mul_le_mul hlowx hlowy hmargin.le (dist_nonneg (x := x) (y := C))

theorem inverseBranch_lipschitzOnWith (Q : E ≃ₗᵢ[ℝ] E) (t C : E) (R : ℝ)
    {p : E} {r : ℝ} (hrd : r < dist p C) :
    LipschitzOnWith
      (⟨R ^ 2 / (dist p C - r) ^ 2,
        div_nonneg (sq_nonneg R) (sq_nonneg (dist p C - r))⟩ : NNReal)
      (inverseBranch Q t C R) (Metric.closedBall p r) := by
  apply LipschitzOnWith.of_dist_le_mul
  exact fun x hx y hy => inverseBranch_pairwise_bound Q t C R hrd
    (Metric.mem_closedBall.mp hx) (Metric.mem_closedBall.mp hy)

/-- The stronger radius condition makes all distinct pairs strictly contract. -/
theorem inverseBranch_pairwise_strict (Q : E ≃ₗᵢ[ℝ] E) (t C : E) (R : ℝ)
    {p x y : E} {r : ℝ} (hrd : r < dist p C)
    (hcontract : R ^ 2 < (dist p C - r) ^ 2)
    (hx : dist x p ≤ r) (hy : dist y p ≤ r) (hxy : x ≠ y) :
    dist (inverseBranch Q t C R x) (inverseBranch Q t C R y) < dist x y := by
  have hL : R ^ 2 / (dist p C - r) ^ 2 < 1 :=
    (div_lt_one (sq_pos_of_pos (sub_pos.mpr hrd))).mpr hcontract
  calc
    dist (inverseBranch Q t C R x) (inverseBranch Q t C R y) ≤
        R ^ 2 / (dist p C - r) ^ 2 * dist x y := inverseBranch_pairwise_bound Q t C R hrd hx hy
    _ < 1 * dist x y := mul_lt_mul_of_pos_right hL (dist_pos.mpr hxy)
    _ = dist x y := one_mul _

end

end FractalSync.PseudoKleinianGeometry
