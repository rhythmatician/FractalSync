import FractalSync.JuliaCriticalReturn

/-!
# Continuous candidate scales for a critical-centered Julia view

These statements concern the actual finite-iterate coefficients from
`JuliaCriticalReturn`.  A fixed positive reference diameter divided by the
quadratic coefficient's norm is positive and continuous wherever that
coefficient is nonzero.  This supplies a locally well-defined candidate scale;
it does not select a useful return index or certify a visually faithful zoom.
Lean totalizes division at zero; no interpretation as a usable scale is
assigned to that value when the quadratic coefficient vanishes.
As in the imported module, index `n` denotes the `(n + 1)`-st iterate.
-/

namespace FractalSync.JuliaCriticalScale

open Filter Topology
open FractalSync.JuliaCriticalReturn
open FractalSync.PeriodTwoAttachment (quadratic)

noncomputable section

/-- The underlying quadratic map has the expected complex derivative. -/
theorem quadratic_hasDerivAt (c z : ℂ) : HasDerivAt (quadratic c) (2 * z) z := by
  change HasDerivAt (fun w : ℂ => w ^ 2 + c) (2 * z) z
  simpa using ((hasDerivAt_id z).pow 2).add_const c

/-- Zero is the unique critical point of the underlying quadratic map.
Higher iterates can also have critical points at preimages of zero. -/
theorem quadratic_deriv_zero_iff (c z : ℂ) : deriv (quadratic c) z = 0 ↔ z = 0 := by
  simp [(quadratic_hasDerivAt c z).deriv]

/-- Reciprocal-norm scaling is continuous along any continuous nonzero coefficient. -/
theorem coefficientScale_continuousAt (k : ℝ) {b : ℂ → ℂ} {c : ℂ}
    (hb : ContinuousAt b c) (hne : b c ≠ 0) :
    ContinuousAt (fun p => k / ‖b p‖) c := by
  exact continuousAt_const.div hb.norm (norm_ne_zero_iff.mpr hne)

/-- Every fixed finite critical-orbit value varies continuously with the parameter. -/
theorem criticalOrbit_continuous (n : ℕ) :
    Continuous (fun c : ℂ => criticalOrbit c n) := by
  induction n with
  | zero => simpa only [criticalOrbit_zero] using (continuous_id : Continuous (fun c : ℂ => c))
  | succ n ih => simpa only [criticalOrbit_succ] using (ih.pow 2).add continuous_id

/-- The actual quadratic coefficient of each fixed positive iterate is continuous. -/
theorem quadraticCoefficient_continuous (n : ℕ) :
    Continuous (fun c : ℂ => quadraticCoefficient c n) := by
  induction n with
  | zero => exact continuous_const
  | succ n ih =>
      simpa only [quadraticCoefficient] using
        (continuous_const.mul (criticalOrbit_continuous n)).mul ih

/-- A nonzero coefficient stays nonzero throughout some parameter neighborhood. -/
theorem quadraticCoefficient_eventually_ne_zero (n : ℕ) {c : ℂ}
    (hb : quadraticCoefficient c n ≠ 0) :
    ∀ᶠ p in 𝓝 c, quadraticCoefficient p n ≠ 0 := by
  exact (quadraticCoefficient_continuous n).continuousAt.eventually_ne hb

/-- The parameters admitting this fixed-index normalization form an open set. -/
theorem isOpen_nonzeroCoefficient (n : ℕ) :
    IsOpen {c : ℂ | quadraticCoefficient c n ≠ 0} := by
  exact isOpen_ne.preimage (quadraticCoefficient_continuous n)

/-- The constant term of the normalized quadratic model varies continuously. -/
theorem effectiveParameter_continuous (n : ℕ) :
    Continuous (fun c : ℂ => quadraticCoefficient c n * criticalOrbit c n) := by
  exact (quadraticCoefficient_continuous n).mul (criticalOrbit_continuous n)

/-- A reference diameter converted to the original dynamical coordinate scale. -/
def candidateScale (k : ℝ) (n : ℕ) (c : ℂ) : ℝ := k / ‖quadraticCoefficient c n‖

/-- The candidate scale is continuous at every parameter where normalization is defined. -/
theorem candidateScale_continuousAt (k : ℝ) (n : ℕ) {c : ℂ}
    (hb : quadraticCoefficient c n ≠ 0) : ContinuousAt (candidateScale k n) c := by
  exact coefficientScale_continuousAt k (quadraticCoefficient_continuous n).continuousAt hb

/-- A positive reference diameter gives a positive candidate scale on the normalization domain. -/
theorem candidateScale_pos {k : ℝ} (hk : 0 < k) (n : ℕ) {c : ℂ}
    (hb : quadraticCoefficient c n ≠ 0) : 0 < candidateScale k n c := by
  exact div_pos hk (norm_pos_iff.mpr hb)

/-- The candidate scale is continuous throughout its open normalization domain. -/
theorem candidateScale_continuousOn (k : ℝ) (n : ℕ) :
    ContinuousOn (candidateScale k n) {c : ℂ | quadraticCoefficient c n ≠ 0} := by
  exact fun c hc => (candidateScale_continuousAt k n hc).continuousWithinAt

/-- Both normalization availability and a positive continuous scale persist locally. -/
theorem candidateScale_eventually_regular {k : ℝ} (hk : 0 < k) (n : ℕ) {c : ℂ}
    (hb : quadraticCoefficient c n ≠ 0) :
    ∀ᶠ p in 𝓝 c, quadraticCoefficient p n ≠ 0 ∧
      0 < candidateScale k n p ∧ ContinuousAt (candidateScale k n) p := by
  exact (quadraticCoefficient_eventually_ne_zero n hb).mono fun p hp =>
    ⟨hp, candidateScale_pos hk n hp, candidateScale_continuousAt k n hp⟩

end

end FractalSync.JuliaCriticalScale
