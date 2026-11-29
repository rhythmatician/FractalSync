import FractalSync.JuliaEyeDynamics

/-!
# Centering a Julia landmark does not freeze its local dynamics

These are exact identities and derivatives for the quadratic map and its
return maps under a camera similarity. They distinguish positional lock from
preservation of a local dynamical multiplier. They do not assert a perceptual
error bound or identify a particular visible spiral with a periodic point.
-/

noncomputable section

namespace FractalSync.JuliaLocalShape

open Filter Topology
open PeriodTwoAttachment (quadratic multiplier)

/-- The map expressed in camera coordinates about `point`. The nonzero complex
factor `scale` can include both zoom and rotation. -/
def centeredMap (f : ℂ → ℂ) (point scale : ℂ) (u : ℂ) : ℂ :=
  scale * (f (point + u / scale) - point)

/-- A camera similarity leaves the actual linear multiplier unchanged. -/
theorem centeredMap_hasDerivAt {f : ℂ → ℂ} {point scale lambda : ℂ}
    (hscale : scale ≠ 0) (hf : HasDerivAt f lambda point) :
    HasDerivAt (centeredMap f point scale) lambda 0 := by
  have hinput : HasDerivAt (fun u : ℂ => point + u / scale) (1 / scale) 0 := by
    simpa using ((hasDerivAt_id (0 : ℂ)).div_const scale).const_add point
  convert ((hf.comp_of_eq 0 hinput (by simp)).sub_const point).const_mul scale using 1
  field_simp

/-- Even different camera similarities cannot make two local dynamical germs
equal unless their multipliers agree. This concerns maps, not rendered pixels. -/
theorem equal_centeredMaps_same_multiplier {f g : ℂ → ℂ} {p q a b lambda mu : ℂ}
    (ha : a ≠ 0) (hb : b ≠ 0) (hf : HasDerivAt f lambda p) (hg : HasDerivAt g mu q)
    (hsame : centeredMap f p a =ᶠ[𝓝 0] centeredMap g q b) : lambda = mu := by
  exact ((centeredMap_hasDerivAt ha hf).congr_of_eventuallyEq hsame.symm).unique
    (centeredMap_hasDerivAt hb hg)

/-- The centered quadratic has a linear multiplier and an exactly known
quadratic remainder in camera coordinates. -/
theorem centered_fixedPoint {c point scale : ℂ} (hfixed : quadratic c point = point)
    (hscale : scale ≠ 0) (u : ℂ) :
    centeredMap (quadratic c) point scale u = 2 * point * u + u ^ 2 / scale := by
  rw [centeredMap, JuliaEyeDynamics.fixedPoint_displacement hfixed]
  field_simp

/-- At a common zoom and orientation, the difference of centered fixed-point
maps retains a linear term that is independent of camera scale. -/
theorem centered_fixedPoint_difference {c d p q scale : ℂ}
    (hp : quadratic c p = p) (hq : quadratic d q = q) (hscale : scale ≠ 0) (u : ℂ) :
    centeredMap (quadratic d) q scale u - centeredMap (quadratic c) p scale u =
      2 * (q - p) * u := by
  rw [centered_fixedPoint hq hscale, centered_fixedPoint hp hscale]
  ring

/-- The exact centered second-return polynomial at any point fixed by the
second iterate. The least period need not be exactly two. -/
theorem second_return_displacement {c point : ℂ}
    (hreturn : quadratic c (quadratic c point) = point) (w : ℂ) :
    quadratic c (quadratic c (point + w)) - point =
      ((2 * quadratic c point) * (2 * point)) * w +
      (4 * point ^ 2 + 2 * quadratic c point) * w ^ 2 +
      4 * point * w ^ 3 + w ^ 4 := by
  unfold quadratic at hreturn ⊢
  linear_combination hreturn

/-- The period-two factor gives the return multiplier `4 * (c + 1)`,
including at its degenerate attachment parameter. -/
theorem periodTwo_return_displacement {c point : ℂ}
    (hroot : point ^ 2 + point + c + 1 = 0) (w : ℂ) :
    quadratic c (quadratic c (point + w)) - point =
      multiplier c * w + (4 * point ^ 2 + 2 * quadratic c point) * w ^ 2 +
      4 * point * w ^ 3 + w ^ 4 := by
  have hreturn : quadratic c (quadratic c point) = point := by
    rw [← sub_eq_zero, PeriodTwoAttachment.secondIterate_sub, hroot, mul_zero]
  simpa only [PeriodTwoAttachment.cycle_multiplier c point hroot] using
    second_return_displacement hreturn w

/-- Deep zoom suppresses the nonlinear return-map terms but leaves the
parameter-dependent multiplier in the linear term. -/
theorem centered_periodTwo {c point scale : ℂ}
    (hroot : point ^ 2 + point + c + 1 = 0) (hscale : scale ≠ 0) (u : ℂ) :
    centeredMap (fun z => quadratic c (quadratic c z)) point scale u =
      multiplier c * u + (4 * point ^ 2 + 2 * quadratic c point) * u ^ 2 / scale +
      4 * point * u ^ 3 / scale ^ 2 + u ^ 4 / scale ^ 3 := by
  rw [centeredMap, periodTwo_return_displacement hroot]
  field_simp

/-- The period-two multiplier is the actual derivative of the second return. -/
theorem periodTwo_return_hasDerivAt {c point : ℂ}
    (hroot : point ^ 2 + point + c + 1 = 0) :
    HasDerivAt (fun z => quadratic c (quadratic c z)) (multiplier c) point := by
  have hquadratic (z : ℂ) : HasDerivAt (quadratic c) (2 * z) z := by
    convert ((hasDerivAt_id z).pow 2).add_const c using 1
    simp
  simpa only [Function.comp_def, PeriodTwoAttachment.cycle_multiplier c point hroot] using
    (hquadratic (quadratic c point)).comp point (hquadratic point)

/-- A change of parameter cannot be removed from the complete local second
return merely by recentering, zooming, and rotating the camera. -/
theorem equal_periodTwo_centeredMaps_same_parameter {c d p q a b : ℂ}
    (hp : p ^ 2 + p + c + 1 = 0) (hq : q ^ 2 + q + d + 1 = 0)
    (ha : a ≠ 0) (hb : b ≠ 0)
    (hsame : centeredMap (fun z => quadratic c (quadratic c z)) p a =ᶠ[𝓝 0]
      centeredMap (fun z => quadratic d (quadratic d z)) q b) : c = d := by
  have hm := equal_centeredMaps_same_multiplier ha hb
    (periodTwo_return_hasDerivAt hp) (periodTwo_return_hasDerivAt hq) hsame
  unfold multiplier at hm
  linear_combination hm / 4

end FractalSync.JuliaLocalShape
