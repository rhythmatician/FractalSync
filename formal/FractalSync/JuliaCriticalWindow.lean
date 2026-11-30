import FractalSync.JuliaCriticalZoom
import FractalSync.JuliaCriticalScale

/-!
# Admissible finite windows for critical return maps

The actual scalar residual majorant is monotone in nonnegative radius and
continuous in radius and parameter. These facts justify shrinking a certified
window and searching a bounded interval for its largest admissible radius.
They do not select a return index or guarantee visually useful occupancy.
The normalized-map interpretation still requires a nonzero quadratic
coefficient; Lean's totalized division at zero is not an admissible scale.
-/

namespace FractalSync.JuliaCriticalWindow

open Filter Topology Set
open FractalSync.JuliaCriticalReturn
open FractalSync.JuliaCriticalZoom
open FractalSync.JuliaCriticalScale

noncomputable section

/-- The actual majorant grows monotonically with nonnegative disk radius. -/
theorem remainderMajorant_mono (c : ℂ) (n : ℕ) {r s : ℝ}
    (hr : 0 ≤ r) (hrs : r ≤ s) :
    remainderMajorant c n r ≤ remainderMajorant c n s := by
  induction n with
  | zero => exact le_rfl
  | succ n ih =>
      have hM := remainderMajorant_nonneg c n r
      dsimp only [remainderMajorant]
      gcongr

/-- The entire scalar majorant is jointly continuous in parameter and radius. -/
theorem remainderMajorant_continuous (n : ℕ) :
    Continuous (fun p : ℂ × ℝ => remainderMajorant p.1 n p.2) := by
  induction n with
  | zero => exact continuous_const
  | succ n ih =>
      have ha : Continuous (fun p : ℂ × ℝ => ‖criticalOrbit p.1 n‖) :=
        ((criticalOrbit_continuous n).comp continuous_fst).norm
      have hb : Continuous (fun p : ℂ × ℝ => ‖quadraticCoefficient p.1 n‖) :=
        ((quadraticCoefficient_continuous n).comp continuous_fst).norm
      exact (((hb.pow 2).add ((continuous_const.mul ha).mul ih)).add
        (((continuous_const.mul hb).mul (continuous_snd.pow 2)).mul ih)).add
        ((continuous_snd.pow 4).mul (ih.pow 2))

/-- Every fixed-parameter error factor is continuous in radius. -/
theorem relativeErrorBound_radius_continuous (c : ℂ) (n : ℕ) :
    Continuous (relativeErrorBound c n) := by
  exact ((continuous_id.pow 2).mul
    ((remainderMajorant_continuous n).comp (continuous_const.prodMk continuous_id))).div_const _

/-- The actual error factor is jointly continuous wherever normalization exists. -/
theorem relativeErrorBound_continuousAt (c : ℂ) (n : ℕ) (r : ℝ)
    (hb : quadraticCoefficient c n ≠ 0) :
    ContinuousAt (fun p : ℂ × ℝ => relativeErrorBound p.1 n p.2) (c, r) := by
  exact ((continuous_snd.continuousAt.pow 2).mul
    (remainderMajorant_continuous n).continuousAt).div
    (((quadraticCoefficient_continuous n).comp continuous_fst).norm.continuousAt)
    (norm_ne_zero_iff.mpr hb)

/-- The certificate at a fixed physical radius varies continuously in parameter. -/
theorem relativeErrorBound_parameter_continuousAt (c : ℂ) (n : ℕ) (r : ℝ)
    (hb : quadraticCoefficient c n ≠ 0) :
    ContinuousAt (fun p : ℂ => relativeErrorBound p n r) c := by
  exact (relativeErrorBound_continuousAt c n r hb).comp (f := fun p : ℂ => (p, r))
    (continuousAt_id.prodMk continuousAt_const)

/-- A strict error margin and normalization availability persist in a parameter
neighborhood. This supplies a local certificate for retaining a fixed window. -/
theorem strict_certificate_eventually (c : ℂ) (n : ℕ) (r ε : ℝ)
    (hb : quadraticCoefficient c n ≠ 0) (hη : relativeErrorBound c n r < ε) :
    ∀ᶠ p in 𝓝 c, quadraticCoefficient p n ≠ 0 ∧ relativeErrorBound p n r < ε := by
  exact (quadraticCoefficient_eventually_ne_zero n hb).and
    ((relativeErrorBound_parameter_continuousAt c n r hb).eventually_lt_const hη)

/-- The factor vanishes at zero radius; this alone says nothing about occupancy. -/
@[simp] theorem relativeErrorBound_zero (c : ℂ) (n : ℕ) :
    relativeErrorBound c n 0 = 0 := by simp [relativeErrorBound]

/-- The factor is nonnegative, even though its dynamical use needs `b != 0`. -/
theorem relativeErrorBound_nonneg (c : ℂ) (n : ℕ) (r : ℝ) :
    0 ≤ relativeErrorBound c n r := by
  exact div_nonneg (mul_nonneg (sq_nonneg r) (remainderMajorant_nonneg c n r)) (norm_nonneg _)

/-- A smaller nonnegative disk cannot worsen this sufficient error bound. -/
theorem relativeErrorBound_mono (c : ℂ) (n : ℕ) {r s : ℝ}
    (hr : 0 ≤ r) (hrs : r ≤ s) :
    relativeErrorBound c n r ≤ relativeErrorBound c n s := by
  exact div_le_div_of_nonneg_right
    (mul_le_mul (pow_le_pow_left₀ hr hrs 2) (remainderMajorant_mono c n hr hrs)
      (remainderMajorant_nonneg c n r) (sq_nonneg s)) (norm_nonneg _)

/-- Every nontrivial return majorant contains the previous quadratic square. -/
theorem quadraticCoefficient_sq_le_majorant (c : ℂ) (n : ℕ) (r : ℝ) :
    ‖quadraticCoefficient c n‖ ^ 2 ≤ remainderMajorant c (n + 1) r := by
  have hM := remainderMajorant_nonneg c n r
  dsimp only [remainderMajorant]
  linarith [show 0 ≤ 2 * ‖criticalOrbit c n‖ * remainderMajorant c n r +
      2 * ‖quadraticCoefficient c n‖ * r ^ 2 * remainderMajorant c n r +
      r ^ 4 * remainderMajorant c n r ^ 2 by positivity]

/-- A nondegenerate return of at least two iterates has positive residual
majorant at every radius, including zero. -/
theorem remainderMajorant_pos (c : ℂ) (n : ℕ) (r : ℝ)
    (hb : quadraticCoefficient c (n + 1) ≠ 0) :
    0 < remainderMajorant c (n + 1) r := by
  have hprev : quadraticCoefficient c n ≠ 0 :=
    fun h => hb (by simp [quadraticCoefficient, h])
  exact (sq_pos_of_pos (norm_pos_iff.mpr hprev)).trans_le
    (quadraticCoefficient_sq_le_majorant c n r)

/-- For a nondegenerate return of at least two iterates, the sufficient error
factor is strictly increasing on nonnegative radii. -/
theorem relativeErrorBound_strictMono (c : ℂ) (n : ℕ)
    (hb : quadraticCoefficient c (n + 1) ≠ 0) :
    StrictMonoOn (relativeErrorBound c (n + 1)) (Ici 0) := by
  intro r hr s hs hrs
  exact div_lt_div_of_pos_right
    ((mul_lt_mul_of_pos_right ((sq_lt_sq₀ hr hs).mpr hrs)
      (remainderMajorant_pos c n r hb)).trans_le
      (mul_le_mul_of_nonneg_left (remainderMajorant_mono c (n + 1) hr hrs.le)
        (sq_nonneg s))) (norm_pos_iff.mpr hb)

/-- Shrinking a certified nontrivial window strictly creates an error margin.
Combined with `strict_certificate_eventually`, that margin persists locally
under parameter motion. -/
theorem strict_margin_of_smaller_radius (c : ℂ) (n : ℕ)
    (hb : quadraticCoefficient c (n + 1) ≠ 0) {s r ε : ℝ}
    (hs : 0 ≤ s) (hsr : s < r) (hcert : relativeErrorBound c (n + 1) r ≤ ε) :
    relativeErrorBound c (n + 1) s < ε := by
  exact ((relativeErrorBound_strictMono c n hb) hs (hs.trans hsr.le) hsr).trans_le hcert

/-- Any positive search cap and tolerance admit a strictly positive radius.
The nonzero-coefficient guard must additionally hold to normalize the return. -/
theorem exists_admissible_radius_le (c : ℂ) (n : ℕ) {R ε : ℝ}
    (hR : 0 < R) (hε : 0 < ε) :
    ∃ r : ℝ, 0 < r ∧ r ≤ R ∧ relativeErrorBound c n r < ε := by
  obtain ⟨δ, hδ, hclose⟩ := Metric.continuousAt_iff.mp
    ((relativeErrorBound_radius_continuous c n).continuousAt :
      ContinuousAt (relativeErrorBound c n) 0) ε hε
  refine ⟨min (δ / 2) R, lt_min (half_pos hδ) hR, min_le_right _ _, ?_⟩
  have hsmall : dist (min (δ / 2) R) 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_of_nonneg (le_min (half_pos hδ).le hR.le)]
    exact (min_le_left _ _).trans_lt (half_lt_self hδ)
  simpa only [relativeErrorBound_zero, Real.dist_eq, sub_zero,
    abs_of_nonneg (relativeErrorBound_nonneg c n _)] using hclose hsmall

/-- Closed radius candidates within the caller's finite search cap. -/
def admissibleRadii (c : ℂ) (n : ℕ) (ε R : ℝ) : Set ℝ :=
  Icc 0 R ∩ {r | relativeErrorBound c n r ≤ ε}

/-- The bounded admissible-radius set is compact. -/
theorem admissibleRadii_isCompact (c : ℂ) (n : ℕ) (ε R : ℝ) :
    IsCompact (admissibleRadii c n ε R) := by
  exact isCompact_Icc.inter_right
    (isClosed_le (relativeErrorBound_radius_continuous c n) continuous_const)

/-- A largest radius satisfying the actual scalar certificate exists in a
positive bounded search interval. This exact-real existence statement does not
certify a floating-point bisection implementation. -/
theorem exists_maximal_admissible_radius (c : ℂ) (n : ℕ) {R ε : ℝ}
    (hR : 0 < R) (hε : 0 < ε) :
    ∃ r : ℝ, 0 < r ∧ r ≤ R ∧ relativeErrorBound c n r ≤ ε ∧
      ∀ s : ℝ, 0 ≤ s → s ≤ R → relativeErrorBound c n s ≤ ε → s ≤ r := by
  obtain ⟨s, hs, hsR, hsε⟩ := exists_admissible_radius_le c n hR hε
  have hmem : s ∈ admissibleRadii c n ε R := ⟨⟨hs.le, hsR⟩, hsε.le⟩
  obtain ⟨r, hr, hmax⟩ := (admissibleRadii_isCompact c n ε R).exists_isMaxOn
    ⟨s, hmem⟩ (continuous_id.continuousOn : ContinuousOn (fun x : ℝ => x) _)
  exact ⟨r, lt_of_lt_of_le hs (hmax hmem), hr.1.2, hr.2,
    fun t ht htR htε => hmax ⟨⟨ht, htR⟩, htε⟩⟩

/-- When the search cap reaches the tolerance, a nontrivial nondegenerate
return has exactly one positive tolerance-crossing radius in that interval. -/
theorem exists_unique_tolerance_radius (c : ℂ) (n : ℕ)
    (hb : quadraticCoefficient c (n + 1) ≠ 0) {R ε : ℝ}
    (hR : 0 < R) (hε : 0 < ε) (hcap : ε ≤ relativeErrorBound c (n + 1) R) :
    ∃! r : ℝ, 0 < r ∧ r ≤ R ∧ relativeErrorBound c (n + 1) r = ε := by
  obtain ⟨r, hr, heq⟩ := intermediate_value_Icc hR.le
    (relativeErrorBound_radius_continuous c (n + 1)).continuousOn
    (show ε ∈ Icc (relativeErrorBound c (n + 1) 0)
      (relativeErrorBound c (n + 1) R) from ⟨by simpa using hε.le, hcap⟩)
  have hpos : 0 < r := ((relativeErrorBound_strictMono c n hb).lt_iff_lt
    (show (0 : ℝ) ∈ Ici 0 by simp) hr.1).mp (by simpa [heq] using hε)
  exact ⟨r, ⟨hpos, hr.2, heq⟩, fun s hs =>
    (relativeErrorBound_strictMono c n hb).injOn hs.1.le hr.1 (hs.2.2.trans heq.symm)⟩

/-- Any exact maximizing-radius selection is continuous on a fixed nontrivial
nondegenerate return branch. The proof includes transitions into and out of the
fixed search cap. It does not give continuity across changes of return index. -/
theorem maximal_radius_continuousAt (n : ℕ) (ε R : ℝ) (g : ℂ → ℝ)
    (hsel : ∀ p : ℂ, 0 < g p ∧ g p ≤ R ∧ relativeErrorBound p (n + 1) (g p) ≤ ε ∧
      ∀ s : ℝ, 0 ≤ s → s ≤ R → relativeErrorBound p (n + 1) s ≤ ε → s ≤ g p)
    (c : ℂ) (hb : quadraticCoefficient c (n + 1) ≠ 0) : ContinuousAt g c := by
  apply tendsto_order.2
  constructor
  · intro a ha
    obtain ⟨m, ham, hmc⟩ := exists_between (max_lt_iff.mpr ⟨ha, (hsel c).1⟩)
    have hm : 0 ≤ m := (le_max_right a 0).trans ham.le
    have hη := strict_margin_of_smaller_radius c n hb hm hmc (hsel c).2.2.1
    filter_upwards [(relativeErrorBound_parameter_continuousAt c (n + 1) m hb).eventually_lt_const hη]
      with p hp
    exact ((le_max_left a 0).trans_lt ham).trans_le
      ((hsel p).2.2.2 m hm (hmc.le.trans (hsel c).2.1) hp.le)
  · intro a ha
    by_cases hcap : R < a
    · exact Filter.Eventually.of_forall fun p => (hsel p).2.1.trans_lt hcap
    · have ha0 : 0 ≤ a := (hsel c).1.le.trans ha.le
      have hη : ε < relativeErrorBound c (n + 1) a := lt_of_not_ge fun h =>
        ha.not_ge ((hsel c).2.2.2 a ha0 (not_lt.mp hcap) h)
      filter_upwards [continuousAt_const.eventually_lt
        (relativeErrorBound_parameter_continuousAt c (n + 1) a hb) hη] with p hp
      exact lt_of_not_ge fun h => hp.not_ge
        ((relativeErrorBound_mono p (n + 1) ha0 h).trans (hsel p).2.2.1)

/-- The mathematical largest certified radius within a positive search cap.
This noncomputable selection specifies a target for certified search; it is
not a numerical implementation and has no scale interpretation when `b = 0`. -/
def maximalRadius (n : ℕ) (ε R : ℝ) (hR : 0 < R) (hε : 0 < ε) (c : ℂ) : ℝ :=
  Classical.choose (exists_maximal_admissible_radius c n hR hε)

/-- The defined radius is positive, within the cap, certified, and maximal. -/
theorem maximalRadius_spec (n : ℕ) (ε R : ℝ) (hR : 0 < R) (hε : 0 < ε) (c : ℂ) :
    0 < maximalRadius n ε R hR hε c ∧ maximalRadius n ε R hR hε c ≤ R ∧
      relativeErrorBound c n (maximalRadius n ε R hR hε c) ≤ ε ∧
      ∀ s : ℝ, 0 ≤ s → s ≤ R → relativeErrorBound c n s ≤ ε →
        s ≤ maximalRadius n ε R hR hε c := by
  exact Classical.choose_spec (exists_maximal_admissible_radius c n hR hε)

/-- The actual maximal-radius function is continuous on each nondegenerate
return branch of at least two iterates, including when the cap becomes active. -/
theorem maximalRadius_continuousAt (n : ℕ) (ε R : ℝ) (hR : 0 < R) (hε : 0 < ε)
    (c : ℂ) (hb : quadraticCoefficient c (n + 1) ≠ 0) :
    ContinuousAt (maximalRadius (n + 1) ε R hR hε) c := by
  exact maximal_radius_continuousAt n ε R (maximalRadius (n + 1) ε R hR hε)
    (maximalRadius_spec (n + 1) ε R hR hε) c hb

/-- Limit the certified physical radius by a chosen normalized framing radius.
Both terms are evaluated at the same parameter and fixed return index. -/
def framedRadius (n : ℕ) (ε R k : ℝ) (hR : 0 < R) (hε : 0 < ε) (c : ℂ) : ℝ :=
  min (maximalRadius n ε R hR hε c) (candidateScale k n c)

/-- A positive framing target retains positivity and the actual error
certificate while respecting both the physical and normalized framing caps. -/
theorem framedRadius_spec (n : ℕ) (ε R k : ℝ) (hR : 0 < R) (hε : 0 < ε)
    (hk : 0 < k) (c : ℂ) (hb : quadraticCoefficient c n ≠ 0) :
    0 < framedRadius n ε R k hR hε c ∧ framedRadius n ε R k hR hε c ≤ R ∧
      framedRadius n ε R k hR hε c ≤ k / ‖quadraticCoefficient c n‖ ∧
      relativeErrorBound c n (framedRadius n ε R k hR hε c) ≤ ε := by
  have hm := maximalRadius_spec n ε R hR hε c
  have hkpos := candidateScale_pos hk n hb
  refine ⟨lt_min hm.1 hkpos, (min_le_left _ _).trans hm.2.1, min_le_right _ _, ?_⟩
  exact (relativeErrorBound_mono c n (le_min hm.1.le hkpos.le)
    (min_le_left _ _)).trans hm.2.2.1

/-- The framed certified radius is continuous on every fixed nontrivial
nondegenerate return branch, including either cap's activation. -/
theorem framedRadius_continuousAt (n : ℕ) (ε R k : ℝ) (hR : 0 < R) (hε : 0 < ε)
    (c : ℂ) (hb : quadraticCoefficient c (n + 1) ≠ 0) :
    ContinuousAt (framedRadius (n + 1) ε R k hR hε) c := by
  exact (maximalRadius_continuousAt n ε R hR hε c hb).min
    (candidateScale_continuousAt k (n + 1) hb)

end

end FractalSync.JuliaCriticalWindow
