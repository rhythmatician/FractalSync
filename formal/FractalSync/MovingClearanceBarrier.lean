import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Differential clearance certificates for a moving recursive scene

Issue #283 research only. The joint field depends on camera position and morphology.
The chain rule below uses an actual Fréchet derivative, and the interval theorem
uses actual derivatives of the resulting scalar clearance path. Neither result
asserts that a signed-distance field is differentiable at every scene point.
-/

namespace FractalSync.MovingClearance

variable {World Params : Type*}
  [NormedAddCommGroup World] [NormedSpace ℝ World]
  [NormedAddCommGroup Params] [NormedSpace ℝ Params]

/-- Spatial motion and morphology motion both enter the clearance derivative.
The two terms are the restrictions of the joint differential to the two factors. -/
theorem hasDerivAt_joint_clearance
    {D : World × Params → ℝ} {D' : World × Params →L[ℝ] ℝ}
    {x : ℝ → World} {p : ℝ → Params} {vx : World} {vp : Params} {t : ℝ}
    (hD : HasFDerivAt D D' (x t, p t))
    (hx : HasDerivAt x vx t) (hp : HasDerivAt p vp t) :
    HasDerivAt (fun u => D (x u, p u)) (D' (vx, 0) + D' (0, vp)) t := by
  have h := hD.comp_hasDerivAt t (hx.prodMk hp)
  convert h using 1
  simp only [← map_add, Prod.mk_add_mk, add_zero, zero_add]

/-- A differential barrier inequality gives an explicit lower bound on the
clearance margin throughout a closed time interval. `k` may be any real number;
the usual control-barrier choice is nonnegative. -/
theorem clearance_margin_lower_bound {d d' : ℝ → ℝ} {a b R k t : ℝ}
    (hc : ContinuousOn d (Set.Icc a b))
    (hd : ∀ u ∈ Set.Ioo a b, HasDerivAt d (d' u) u)
    (hbarrier : ∀ u ∈ Set.Ioo a b, -k * (d u - R) ≤ d' u)
    (ht : t ∈ Set.Icc a b) :
    Real.exp (-k * (t - a)) * (d a - R) ≤ d t - R := by
  have hwc : ContinuousOn (fun u => Real.exp (k * u) * (d u - R)) (Set.Icc a b) :=
    (Real.continuous_exp.comp (continuous_const.mul continuous_id)).continuousOn.mul
      (hc.sub continuousOn_const)
  have hwd : ∀ u ∈ Set.Ioo a b,
      HasDerivAt (fun v => Real.exp (k * v) * (d v - R))
        (Real.exp (k * u) * (d' u + k * (d u - R))) u := by
    intro u hu
    convert (((hasDerivAt_id u).const_mul k).exp.mul ((hd u hu).sub_const R)) using 1
    simp only [id_eq]
    ring
  have hwm : MonotoneOn (fun u => Real.exp (k * u) * (d u - R)) (Set.Icc a b) := by
    apply monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc a b) hwc
      (fun u hu => (hwd u (by simpa only [interior_Icc] using hu)).hasDerivWithinAt)
    intro u hu
    apply mul_nonneg (Real.exp_pos _).le
    have hb := hbarrier u (by simpa only [interior_Icc] using hu)
    linarith
  have hbound := mul_le_mul_of_nonneg_left
    (hwm ⟨le_rfl, ht.1.trans ht.2⟩ ht ht.1) (Real.exp_pos (-k * t)).le
  simpa only [← mul_assoc, ← Real.exp_add,
    show -k * t + k * t = 0 by ring, Real.exp_zero, one_mul,
    show -k * t + k * a = -k * (t - a) by ring] using hbound

/-- The differential inequality preserves an initially nonnegative clearance
margin at every time in the interval, including its endpoints. -/
theorem clearance_preserved {d d' : ℝ → ℝ} {a b R k t : ℝ}
    (hc : ContinuousOn d (Set.Icc a b))
    (hd : ∀ u ∈ Set.Ioo a b, HasDerivAt d (d' u) u)
    (hbarrier : ∀ u ∈ Set.Ioo a b, -k * (d u - R) ≤ d' u)
    (hinitial : R ≤ d a) (ht : t ∈ Set.Icc a b) : R ≤ d t := by
  exact sub_nonneg.mp ((mul_nonneg (Real.exp_pos _).le (sub_nonneg.mpr hinitial)).trans
    (clearance_margin_lower_bound hc hd hbarrier ht))

/-- A direct certificate for simultaneous camera and morphology motion.
The control inequality uses the two actual terms of the joint differential. -/
theorem joint_clearance_preserved
    {D : World × Params → ℝ} {D' : ℝ → World × Params →L[ℝ] ℝ}
    {x vx : ℝ → World} {p vp : ℝ → Params} {a b R k t : ℝ}
    (hc : ContinuousOn (fun u => D (x u, p u)) (Set.Icc a b))
    (hD : ∀ u ∈ Set.Ioo a b, HasFDerivAt D (D' u) (x u, p u))
    (hx : ∀ u ∈ Set.Ioo a b, HasDerivAt x (vx u) u)
    (hp : ∀ u ∈ Set.Ioo a b, HasDerivAt p (vp u) u)
    (hbarrier : ∀ u ∈ Set.Ioo a b,
      -k * (D (x u, p u) - R) ≤ D' u (vx u, 0) + D' u (0, vp u))
    (hinitial : R ≤ D (x a, p a)) (ht : t ∈ Set.Icc a b) :
    R ≤ D (x t, p t) := by
  exact clearance_preserved hc
    (fun u hu => hasDerivAt_joint_clearance (hD u hu) (hx u hu) (hp u hu))
    hbarrier hinitial ht

end FractalSync.MovingClearance
