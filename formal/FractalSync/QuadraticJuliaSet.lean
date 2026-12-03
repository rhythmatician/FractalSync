import Mathlib.Analysis.Complex.Basic
import Mathlib.Topology.MetricSpace.HausdorffDistance
import Mathlib.Tactic.Linarith

/-!
# Actual quadratic filled Julia sets and the real cusp radius

The filled set is defined by bounded forward orbits, and the Julia set is its
topological frontier. On the real cusp arc `c = r - r²`, `1/2 ≤ r ≤ 1`,
we establish the actual radial exclusion and the fixed boundary witness.
No holomorphic-motion or numerical-rendering theorem is assumed here.
-/

namespace FractalSync.QuadraticJuliaSet

open Set

/-- The quadratic dynamical map. -/
def quadratic (c z : ℂ) : ℂ := z ^ 2 + c

/-- Points with bounded forward orbit, using the actual complex polynomial. -/
def filledJulia (c : ℂ) : Set ℂ :=
  {z | BddAbove (Set.range (fun n : ℕ => ‖(quadratic c)^[n] z‖))}

/-- The Julia set, as the frontier of the bounded-orbit set. -/
def julia (c : ℂ) : Set ℂ := frontier (filledJulia c)

/-- Real cusp parameter, written using its larger real fixed point. -/
def realParameter (r : ℝ) : ℝ := r - r ^ 2

theorem norm_quadratic_le_radius (r : ℝ) (hr : 0 ≤ r) (hr1 : r ≤ 1)
    (z : ℂ) (hz : ‖z‖ ≤ r) :
    ‖quadratic (realParameter r : ℂ) z‖ ≤ r := by
  have hc : 0 ≤ r - r ^ 2 := by nlinarith
  have hb := norm_add_le (z ^ 2) ((realParameter r : ℝ) : ℂ)
  simp only [norm_pow, Complex.norm_real, Real.norm_eq_abs, realParameter,
    abs_of_nonneg hc] at hb
  change ‖z ^ 2 + ((r - r ^ 2 : ℝ) : ℂ)‖ ≤ r
  nlinarith [norm_nonneg z]

theorem norm_iterate_le_radius (r : ℝ) (hr : 0 ≤ r) (hr1 : r ≤ 1)
    (z : ℂ) (hz : ‖z‖ ≤ r) (n : ℕ) :
    ‖(quadratic (realParameter r : ℂ))^[n] z‖ ≤ r := by
  induction n with
  | zero => simpa using hz
  | succ n ih =>
    simpa only [Function.iterate_succ_apply'] using
      norm_quadratic_le_radius r hr hr1 _ ih

/-- The actual bounded-orbit set contains the closed invariant disk. -/
theorem mem_filledJulia_of_norm_le_radius (r : ℝ) (hr : 0 ≤ r) (hr1 : r ≤ 1)
    (z : ℂ) (hz : ‖z‖ ≤ r) : z ∈ filledJulia (realParameter r : ℂ) := by
  refine ⟨r, ?_⟩
  rintro _ ⟨n, rfl⟩
  exact norm_iterate_le_radius r hr hr1 z hz n

theorem ball_subset_interior_filledJulia (r : ℝ) (hr : 0 ≤ r) (hr1 : r ≤ 1) :
    Metric.ball (0 : ℂ) r ⊆ interior (filledJulia (realParameter r : ℂ)) := by
  apply interior_maximal _ Metric.isOpen_ball
  intro z hz
  exact mem_filledJulia_of_norm_le_radius r hr hr1 z
    (le_of_lt (by simpa using hz))

/-- A radial lower bound for the actual Julia set, without a motion premise. -/
theorem radius_le_norm_of_mem_julia (r : ℝ) (hr : 0 ≤ r) (hr1 : r ≤ 1)
    {z : ℂ} (hz : z ∈ julia (realParameter r : ℂ)) : r ≤ ‖z‖ := by
  by_contra h
  exact hz.2 (ball_subset_interior_filledJulia r hr hr1
    (by simpa using lt_of_not_ge h))

theorem quadratic_real (c x : ℝ) : quadratic (c : ℂ) (x : ℂ) = (x ^ 2 + c : ℝ) := by
  simp [quadratic]

theorem iterate_quadratic_real (c x : ℝ) (n : ℕ) :
    (quadratic (c : ℂ))^[n] (x : ℂ) = (((fun y : ℝ => y ^ 2 + c)^[n] x : ℝ) : ℂ) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [Function.iterate_succ_apply', ih, quadratic_real]

private theorem real_step_lower (r x y : ℝ) (hr : 1 / 2 ≤ r)
    (hx : r ≤ x) (hy : x ≤ y) :
    y + (x - r) ^ 2 ≤ y ^ 2 + realParameter r := by
  have hxy : 0 ≤ (y - x) * (y + x - 1) :=
    mul_nonneg (sub_nonneg.mpr hy) (by linarith)
  have hxr : 0 ≤ (2 * r - 1) * (x - r) :=
    mul_nonneg (by linarith) (sub_nonneg.mpr hx)
  dsimp [realParameter]
  nlinarith

/-- Real points beyond the larger fixed point have at least linear orbit growth. -/
theorem real_iterate_lower (r x : ℝ) (hr : 1 / 2 ≤ r) (hx : r ≤ x) (n : ℕ) :
    x + n * (x - r) ^ 2 ≤ (fun y : ℝ => y ^ 2 + realParameter r)^[n] x := by
  induction n with
  | zero => simp
  | succ n ih =>
    have hbase : x ≤ (fun y : ℝ => y ^ 2 + realParameter r)^[n] x :=
      le_trans (le_add_of_nonneg_right (mul_nonneg (Nat.cast_nonneg n) (sq_nonneg _))) ih
    have hstep := real_step_lower r x _ hr hx hbase
    simp only [Function.iterate_succ_apply', Nat.cast_add, Nat.cast_one]
    nlinarith

/-- Every real point strictly beyond the larger fixed point has an unbounded orbit. -/
theorem real_not_mem_filledJulia (r x : ℝ) (hr : 1 / 2 ≤ r) (hx : r < x) :
    (x : ℂ) ∉ filledJulia (realParameter r : ℂ) := by
  rintro ⟨B, hB⟩
  have hgap : 0 < (x - r) ^ 2 := sq_pos_of_pos (sub_pos.mpr hx)
  obtain ⟨n, hn⟩ := exists_nat_gt ((B - x) / (x - r) ^ 2)
  have hn' := (div_lt_iff₀ hgap).mp hn
  have hbound := hB (Set.mem_range_self n)
  rw [iterate_quadratic_real, Complex.norm_real, Real.norm_eq_abs] at hbound
  linarith [real_iterate_lower r x hr hx.le n,
    le_abs_self ((fun y : ℝ => y ^ 2 + realParameter r)^[n] x)]

/-- The larger real fixed point is an actual Julia-set point, including at the cusp. -/
theorem real_fixedPoint_mem_julia (r : ℝ) (hr : 1 / 2 ≤ r) (hr1 : r ≤ 1) :
    (r : ℂ) ∈ julia (realParameter r : ℂ) := by
  rw [julia, frontier_eq_closure_inter_closure]
  refine ⟨subset_closure ?_, ?_⟩
  · exact mem_filledJulia_of_norm_le_radius r (by linarith) hr1 (r : ℂ)
      (by simp [abs_of_nonneg (by linarith : 0 ≤ r)])
  · apply Metric.mem_closure_iff.mpr
    intro epsilon he
    refine ⟨((r + epsilon / 2 : ℝ) : ℂ), real_not_mem_filledJulia r _ hr (by linarith), ?_⟩
    rw [Complex.isometry_ofReal.dist_eq, Real.dist_eq, abs_of_nonpos (by linarith)]
    linarith

/-- On the positive real radial segment, the larger fixed point realizes the
distance to the actual Julia set. -/
theorem infDist_real_julia (r x : ℝ) (hr : 1 / 2 ≤ r) (hr1 : r ≤ 1)
    (hx : 0 ≤ x) (hxr : x ≤ r) :
    Metric.infDist (x : ℂ) (julia (realParameter r : ℂ)) = r - x := by
  have hr0 : 0 ≤ r := by linarith
  apply le_antisymm
  · simpa [Complex.isometry_ofReal.dist_eq, Real.dist_eq,
      abs_of_nonpos (sub_nonpos.mpr hxr)] using
      (Metric.infDist_le_dist_of_mem (x := (x : ℂ)) (real_fixedPoint_mem_julia r hr hr1))
  · apply (Metric.le_infDist ⟨(r : ℂ), real_fixedPoint_mem_julia r hr hr1⟩).mpr
    intro z hz
    have hnorm := norm_sub_norm_le z (x : ℂ)
    simpa [dist_eq_norm, norm_sub_rev, Complex.norm_real, Real.norm_eq_abs,
      abs_of_nonneg hx] using
      (sub_le_sub_right (radius_le_norm_of_mem_julia r hr0 hr1 hz) ‖(x : ℂ)‖).trans hnorm

/-- A supplied onto motion with the sharp displacement bound gives exact
Hausdorff distance. The radial Julia-set facts are proved above; existence
and the displacement bound of this motion remain explicit hypotheses. -/
theorem hausdorffDist_eq_radius_gap_of_motion (r q : ℝ)
    (hr : 1 / 2 ≤ r) (hr1 : r ≤ 1) (hq : 1 / 2 ≤ q) (hqr : q ≤ r)
    (h : ℂ → ℂ)
    (himage : h '' julia (realParameter r : ℂ) = julia (realParameter q : ℂ))
    (hbound : ∀ z ∈ julia (realParameter r : ℂ), dist z (h z) ≤ r - q) :
    Metric.hausdorffDist (julia (realParameter r : ℂ))
      (julia (realParameter q : ℂ)) = r - q := by
  have hforward : ∀ z ∈ julia (realParameter r : ℂ),
      ∃ w ∈ julia (realParameter q : ℂ), dist z w ≤ r - q :=
    fun z hz => ⟨h z, himage ▸ Set.mem_image_of_mem h hz, hbound z hz⟩
  have hbackward : ∀ w ∈ julia (realParameter q : ℂ),
      ∃ z ∈ julia (realParameter r : ℂ), dist w z ≤ r - q := by
    rw [← himage]
    rintro _ ⟨z, hz, rfl⟩
    exact ⟨z, hz, by simpa only [dist_comm] using hbound z hz⟩
  have hedist : EMetric.hausdorffEdist (julia (realParameter q : ℂ))
      (julia (realParameter r : ℂ)) ≤ ENNReal.ofReal (r - q) := by
    apply EMetric.hausdorffEdist_le_of_mem_edist
    · simpa only [edist_dist, ENNReal.ofReal_le_ofReal_iff (sub_nonneg.mpr hqr)] using hbackward
    · simpa only [edist_dist, ENNReal.ofReal_le_ofReal_iff (sub_nonneg.mpr hqr)] using hforward
  have hfinite : EMetric.hausdorffEdist (julia (realParameter q : ℂ))
      (julia (realParameter r : ℂ)) ≠ ⊤ :=
    ne_of_lt (lt_of_le_of_lt hedist ENNReal.ofReal_lt_top)
  apply le_antisymm (Metric.hausdorffDist_le_of_mem_dist (sub_nonneg.mpr hqr) hforward hbackward)
  simpa only [infDist_real_julia r q hr hr1 (by linarith) hqr,
    Metric.hausdorffDist_comm] using
    (Metric.infDist_le_hausdorffDist_of_mem
      (real_fixedPoint_mem_julia q hq (hqr.trans hr1)) hfinite)

end FractalSync.QuadraticJuliaSet
