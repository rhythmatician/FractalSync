import FractalSync.PseudoKleinianFold
import FractalSync.PseudoKleinianPatch

/-!
# Explicit neighborhoods inside regular fold branches

The axis margins and the folded-radius margins certify a whole closed ball,
not only its center. Coordinate projections use unit vectors in a real
inner-product space. Instantiating them with the three coordinate axes gives
the literal strict fold tests in `PseudoKleinianFold`.

These exact-real margins do not certify floating-point evaluation, the shader
floor or bailout, or that a rendered wall is physically traversable.
-/

namespace FractalSync.PseudoKleinianDomain

open FractalSync.PseudoKleinianBranch
open FractalSync.PseudoKleinianGeometry

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Signed clearance to the nearest boundary of the selected open axis fold. -/
def axisMargin : AxisBranch → ℝ → ℝ → ℝ
  | .negative, a, u => -a - u
  | .middle, a, u => a - |u|
  | .positive, a, u => u - a

/-- A strict margin larger than the coordinate displacement preserves the fold. -/
theorem inAxisBranch_of_margin (b : AxisBranch) {a u v r : ℝ}
    (hdisplacement : |v - u| ≤ r) (hmargin : r < axisMargin b a u) :
    InAxisBranch b a v := by
  have hb := abs_le.mp hdisplacement
  cases b with
  | negative =>
      simp only [axisMargin, InAxisBranch] at *
      linarith
  | positive =>
      simp only [axisMargin, InAxisBranch] at *
      linarith
  | middle =>
      simp only [axisMargin, InAxisBranch] at *
      have hv : |v| ≤ |v - u| + |u| := by
        simpa only [sub_add_cancel] using abs_add_le (v - u) u
      linarith

/-- Unit axis projections cannot change by more than the ambient displacement. -/
theorem inBranch_of_mem_closedBall (axes : Fin 3 → E)
    (s : Fin 3 → AxisBranch) (width : Fin 3 → ℝ)
    {p x : E} {r : ℝ} (haxes : ∀ i, ‖axes i‖ = 1)
    (hmargin : ∀ i, r < axisMargin (s i) (width i) (inner ℝ (axes i) p))
    (hx : x ∈ Metric.closedBall p r) :
    InBranch s width (fun i => inner ℝ (axes i) x) := by
  have hdx : ‖x - p‖ ≤ r := by
    simpa only [Metric.mem_closedBall, dist_eq_norm] using hx
  intro i
  apply inAxisBranch_of_margin (s i) (hmargin := hmargin i)
  calc
    |inner ℝ (axes i) x - inner ℝ (axes i) p| = |inner ℝ (axes i) (x - p)| := by
      rw [inner_sub_right]
    _ ≤ ‖axes i‖ * ‖x - p‖ := abs_real_inner_le_norm _ _
    _ ≤ r := by simpa only [haxes i, one_mul] using hdx

/-- An orthogonal affine fold changes its radius by at most the displacement. -/
theorem folded_norm_bounds (Q : E ≃ₗᵢ[ℝ] E) (t : E) {p x : E} {r : ℝ}
    (hx : x ∈ Metric.closedBall p r) :
    ‖Q p + t‖ - r ≤ ‖Q x + t‖ ∧ ‖Q x + t‖ ≤ ‖Q p + t‖ + r := by
  have hdx : ‖x - p‖ ≤ r := by
    simpa only [Metric.mem_closedBall, dist_eq_norm] using hx
  have hdiff : ‖(Q x + t) - (Q p + t)‖ ≤ r := by
    simpa only [add_sub_add_right_eq_sub, ← map_sub, Q.norm_map] using hdx
  have hnorm := (abs_norm_sub_norm_le (Q x + t) (Q p + t)).trans hdiff
  rcases abs_le.mp hnorm with ⟨hlower, hupper⟩
  constructor <;> linarith

/-- Two strict radial margins keep every point off the center and inside inversion. -/
theorem regular_inversion_of_mem_closedBall (Q : E ≃ₗᵢ[ℝ] E) (t : E)
    {p x : E} {r R : ℝ} (haway : r < ‖Q p + t‖)
    (hinside : ‖Q p + t‖ + r < R) (hx : x ∈ Metric.closedBall p r) :
    Q x + t ≠ 0 ∧ 0 < ‖Q x + t‖ ^ 2 ∧ ‖Q x + t‖ ^ 2 < R ^ 2 := by
  obtain ⟨hlower, hupper⟩ := folded_norm_bounds Q t hx
  have hpositive : 0 < ‖Q x + t‖ := lt_of_lt_of_le (sub_pos.mpr haway) hlower
  have hsmall : ‖Q x + t‖ < R := lt_of_le_of_lt hupper hinside
  refine ⟨norm_ne_zero_iff.mp (ne_of_gt hpositive), sq_pos_of_pos hpositive, ?_⟩
  nlinarith

/-- The inverse-invariant ball and explicit margins preserve every strict fold
and active-inversion condition along every iterate of the actual inverse formula.
No statement about terminal walls or camera clearance is made. -/
theorem inverse_iterates_in_regular_domain (Q : E ≃ₗᵢ[ℝ] E) (t C : E) (R : ℝ)
    (axes : Fin 3 → E) (s : Fin 3 → AxisBranch) (width : Fin 3 → ℝ)
    {p x : E} {r : ℝ} (hp : inverseBranch Q t C R p = p)
    (hr : 0 ≤ r) (hrd : r < dist p C)
    (hcontract : R ^ 2 < dist p C * (dist p C - r))
    (haxes : ∀ i, ‖axes i‖ = 1)
    (hmargin : ∀ i, r < axisMargin (s i) (width i) (inner ℝ (axes i) p))
    (haway : r < ‖Q p + t‖) (hinside : ‖Q p + t‖ + r < R)
    (hx : x ∈ Metric.closedBall p r) :
    ∀ n, InBranch s width (fun i => inner ℝ (axes i) ((inverseBranch Q t C R)^[n] x)) ∧
      Q ((inverseBranch Q t C R)^[n] x) + t ≠ 0 ∧
      0 < ‖Q ((inverseBranch Q t C R)^[n] x) + t‖ ^ 2 ∧
      ‖Q ((inverseBranch Q t C R)^[n] x) + t‖ ^ 2 < R ^ 2 := by
  intro n
  have hmem := inverseBranch_iterate_mem_closedBall Q t C R hp hr hrd hcontract hx n
  exact ⟨inBranch_of_mem_closedBall axes s width haxes hmargin hmem,
    regular_inversion_of_mem_closedBall Q t haway hinside hmem⟩

end

end FractalSync.PseudoKleinianDomain
