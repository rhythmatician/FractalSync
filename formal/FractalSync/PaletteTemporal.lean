import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Time-varying palette wavelength and phase

These are exact-real statements about differentiable scalar fields, palette
wavelengths and phases. A time trace may include camera and parameter motion,
but its derivative is an explicit premise. No finite-iteration branch crossing,
floating-point evaluation, lighting or perceptual regularity is inferred.

The wavelength here is in units of the underlying scalar field. For the ideal
unclamped Julia coloring rule the field is `sqrt n` and the wavelength is
`sqrt N`. The shader's cycle-parameter floor must be inactive to identify that
formula with its code. The palette is fixed; changing palette coefficients
introduces additional temporal terms outside these statements.
-/

namespace FractalSync.PaletteTemporal

/-- Unwrapped palette coordinate; wrapping is handled by periodicity. -/
noncomputable def coordinate (u wavelength phase : ℝ) : ℝ :=
  u / wavelength + phase

/-- The phase convention that leaves scalar level `anchor` at `targetPhase`. -/
noncomputable def anchoredCoordinate (u anchor wavelength targetPhase : ℝ) : ℝ :=
  (u - anchor) / wavelength + targetPhase

/-- Inverse wavelength extends the anchored control to exact flattening at
frequency zero without evaluating an infinite wavelength. -/
noncomputable def frequencyCoordinate (u anchor frequency targetPhase : ℝ) : ℝ :=
  frequency * (u - anchor) + targetPhase

/-- Actual temporal derivative of the unwrapped coordinate. -/
theorem hasDerivAt_coordinate
    (u wavelength phase : ℝ → ℝ) (u' wavelength' phase' t : ℝ)
    (hu : HasDerivAt u u' t) (hw : HasDerivAt wavelength wavelength' t)
    (hp : HasDerivAt phase phase' t) (hw0 : wavelength t ≠ 0) :
    HasDerivAt (fun s => coordinate (u s) (wavelength s) (phase s))
      (u' / wavelength t - u t * wavelength' / wavelength t ^ 2 + phase') t := by
  convert (hu.div hw hw0).add hp using 1
  field_simp

/-- The temporal derivative of a fixed differentiable palette includes the
palette's derivative at the current phase, not a universal color gain. -/
theorem hasDerivAt_palette
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (P : ℝ → E) (P' : E) (u wavelength phase : ℝ → ℝ)
    (u' wavelength' phase' t : ℝ)
    (hu : HasDerivAt u u' t) (hw : HasDerivAt wavelength wavelength' t)
    (hp : HasDerivAt phase phase' t) (hw0 : wavelength t ≠ 0)
    (hP : HasDerivAt P P' (coordinate (u t) (wavelength t) (phase t))) :
    HasDerivAt (fun s => P (coordinate (u s) (wavelength s) (phase s)))
      ((u' / wavelength t - u t * wavelength' / wavelength t ^ 2 + phase') • P') t := by
  exact hP.scomp t (hasDerivAt_coordinate u wavelength phase u' wavelength' phase' t hu hw hp hw0)

/-- Actual derivative of the ideal, unclamped square-root escape coordinate.
Positivity excludes the square-root singularity and a zero cycle parameter.
Correspondence to the shader additionally requires its cycle floor to be inactive. -/
theorem hasDerivAt_sqrtCoordinate
    (n N phase : ℝ → ℝ) (n' N' phase' t : ℝ)
    (hn : HasDerivAt n n' t) (hN : HasDerivAt N N' t)
    (hp : HasDerivAt phase phase' t) (hn0 : 0 < n t) (hN0 : 0 < N t) :
    HasDerivAt (fun s => Real.sqrt (n s) / Real.sqrt (N s) + phase s)
      (n' / (2 * Real.sqrt (n t) * Real.sqrt (N t)) -
        Real.sqrt (n t) * N' / (2 * N t * Real.sqrt (N t)) + phase') t := by
  convert hasDerivAt_coordinate (fun s => Real.sqrt (n s))
    (fun s => Real.sqrt (N s)) phase (n' / (2 * Real.sqrt (n t)))
    (N' / (2 * Real.sqrt (N t))) phase' t (hn.sqrt hn0.ne')
    (hN.sqrt hN0.ne') hp (Real.sqrt_pos.2 hN0).ne' using 1
  rw [Real.sq_sqrt hN0.le]
  ring

/-- Multiplying the cycle parameter by nine triples wavelength. -/
theorem sqrt_nine_mul (N : ℝ) : Real.sqrt (9 * N) = 3 * Real.sqrt N := by
  rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 9),
    (Real.sqrt_eq_iff_mul_self_eq_of_pos (by norm_num : (0 : ℝ) < 3)).2 (by norm_num)]

theorem sqrt_288 : Real.sqrt (288 : ℝ) = 3 * Real.sqrt 32 := by
  convert sqrt_nine_mul 32 using 1
  norm_num

/-- The exact 32-to-288 scaling acts on the unwrapped coordinate relative to
its fixed phase. It is not a claim that RGB differences shrink exactly threefold. -/
theorem coordinate_32_288 (u phase : ℝ) :
    coordinate u (Real.sqrt 288) phase - phase =
      (coordinate u (Real.sqrt 32) phase - phase) / 3 := by
  simp only [coordinate, sqrt_288, add_sub_cancel_right]
  ring

/-- Compensating phase expresses a wavelength change around a selected scalar
anchor, instead of around scalar value zero. -/
theorem anchoredCoordinate_eq_compensated (u anchor wavelength targetPhase : ℝ) :
    anchoredCoordinate u anchor wavelength targetPhase =
      coordinate u wavelength (targetPhase - anchor / wavelength) := by
  simp only [anchoredCoordinate, coordinate, sub_div]
  ring

theorem anchoredCoordinate_self (anchor wavelength targetPhase : ℝ) :
    anchoredCoordinate anchor anchor wavelength targetPhase = targetPhase := by
  simp [anchoredCoordinate]

/-- Wavelength-driven drift depends on the residual from the anchor. -/
theorem hasDerivAt_anchoredCoordinate
    (u anchor wavelength targetPhase : ℝ → ℝ)
    (u' anchor' wavelength' targetPhase' t : ℝ)
    (hu : HasDerivAt u u' t) (ha : HasDerivAt anchor anchor' t)
    (hw : HasDerivAt wavelength wavelength' t)
    (hp : HasDerivAt targetPhase targetPhase' t) (hw0 : wavelength t ≠ 0) :
    HasDerivAt (fun s => anchoredCoordinate (u s) (anchor s) (wavelength s) (targetPhase s))
      ((u' - anchor') / wavelength t -
        (u t - anchor t) * wavelength' / wavelength t ^ 2 + targetPhase') t := by
  exact hasDerivAt_coordinate (fun s => u s - anchor s) wavelength targetPhase
    (u' - anchor') wavelength' targetPhase' t (hu.sub ha) hw hp hw0

/-- A sufficient coordinate-speed budget retains field, wavelength and phase
motion separately. The field argument can be the residual from an anchor. -/
theorem coordinate_rate_abs_le (u wavelength u' wavelength' phase' : ℝ)
    (hw : 0 < wavelength) :
    |u' / wavelength - u * wavelength' / wavelength ^ 2 + phase'| ≤
      |u'| / wavelength + |u| * |wavelength'| / wavelength ^ 2 + |phase'| := by
  have h := (abs_add_le (u' / wavelength - u * wavelength' / wavelength ^ 2) phase').trans
    (add_le_add_right (abs_sub_le (u' / wavelength) 0
      (u * wavelength' / wavelength ^ 2)) |phase'|)
  simp only [sub_zero, zero_sub, abs_neg] at h
  simpa only [abs_div, abs_mul, abs_pow, abs_of_pos hw] using h

/-- A positive wavelength floor and separate motion budgets bound speed.
Use `u - anchor` and `u' - anchor'` for an anchored coordinate. -/
theorem coordinate_rate_budget
    (u wavelength u' wavelength' phase' floor D V W H : ℝ)
    (hf : 0 < floor) (hw : floor ≤ wavelength)
    (hD : |u| ≤ D) (hV : |u'| ≤ V) (hW : |wavelength'| ≤ W) (hH : |phase'| ≤ H) :
    |u' / wavelength - u * wavelength' / wavelength ^ 2 + phase'| ≤
      V / floor + D * W / floor ^ 2 + H := by
  have hV0 : 0 ≤ V := (abs_nonneg _).trans hV
  have hD0 : 0 ≤ D := (abs_nonneg _).trans hD
  have hW0 : 0 ≤ W := (abs_nonneg _).trans hW
  apply (coordinate_rate_abs_le u wavelength u' wavelength' phase' (hf.trans_le hw)).trans
  gcongr

/-- Converting a coordinate-speed budget into an actual palette-speed budget
requires an independent bound on the palette derivative at the sampled phase. -/
theorem norm_deriv_palette_le
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (P : ℝ → E) (P' : E) (q : ℝ → ℝ) (q' t B L : ℝ)
    (hq : HasDerivAt q q' t) (hP : HasDerivAt P P' (q t))
    (hqB : |q'| ≤ B) (hPL : ‖P'‖ ≤ L) :
    ‖deriv (fun s => P (q s)) t‖ ≤ B * L := by
  change ‖deriv (P ∘ q) t‖ ≤ B * L
  rw [(hP.scomp t hq).deriv, norm_smul, Real.norm_eq_abs]
  exact mul_le_mul hqB hPL (norm_nonneg _) ((abs_nonneg _).trans hqB)

/-- The inverse-wavelength parameterization has an actual derivative even at
frequency zero, assuming the field and controls have the stated derivatives.
The zero endpoint is a mathematical extension, not a finite shader `N` value. -/
theorem hasDerivAt_frequencyCoordinate
    (u anchor frequency targetPhase : ℝ → ℝ)
    (u' anchor' frequency' targetPhase' t : ℝ)
    (hu : HasDerivAt u u' t) (ha : HasDerivAt anchor anchor' t)
    (hf : HasDerivAt frequency frequency' t)
    (hp : HasDerivAt targetPhase targetPhase' t) :
    HasDerivAt (fun s => frequencyCoordinate (u s) (anchor s) (frequency s) (targetPhase s))
      (frequency' * (u t - anchor t) + frequency t * (u' - anchor') + targetPhase') t := by
  exact (hf.mul (hu.sub ha)).add hp

theorem frequencyCoordinate_inv (u anchor wavelength targetPhase : ℝ) :
    frequencyCoordinate u anchor wavelength⁻¹ targetPhase =
      anchoredCoordinate u anchor wavelength targetPhase := by
  simp [frequencyCoordinate, anchoredCoordinate, div_eq_mul_inv, mul_comm]

theorem frequencyCoordinate_zero (u anchor targetPhase : ℝ) :
    frequencyCoordinate u anchor 0 targetPhase = targetPhase := by
  simp [frequencyCoordinate]

/-- Zero frequency and zero frequency speed remove both field and wavelength
contributions at a join. The remaining derivative is the target phase speed. -/
theorem hasDerivAt_frequencyCoordinate_zero
    (u anchor frequency targetPhase : ℝ → ℝ) (u' anchor' targetPhase' t : ℝ)
    (hu : HasDerivAt u u' t) (ha : HasDerivAt anchor anchor' t)
    (hf : HasDerivAt frequency 0 t) (hp : HasDerivAt targetPhase targetPhase' t)
    (hf0 : frequency t = 0) :
    HasDerivAt (fun s => frequencyCoordinate (u s) (anchor s) (frequency s) (targetPhase s))
      targetPhase' t := by
  simpa only [hf0, zero_mul, zero_add] using
    hasDerivAt_frequencyCoordinate u anchor frequency targetPhase u' anchor' 0 targetPhase' t
      hu ha hf hp

/-- A fixed differentiable palette inherits the common phase velocity at an
exactly flattened, stationary-frequency join. This is first-order matching,
not a claim of global smoothness or of a visually imperceptible transition. -/
theorem hasDerivAt_palette_zero_frequency
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (P : ℝ → E) (P' : E) (u anchor frequency targetPhase : ℝ → ℝ)
    (u' anchor' targetPhase' t : ℝ)
    (hu : HasDerivAt u u' t) (ha : HasDerivAt anchor anchor' t)
    (hf : HasDerivAt frequency 0 t) (hp : HasDerivAt targetPhase targetPhase' t)
    (hf0 : frequency t = 0) (hP : HasDerivAt P P' (targetPhase t)) :
    HasDerivAt
      (fun s => P (frequencyCoordinate (u s) (anchor s) (frequency s) (targetPhase s)))
      (targetPhase' • P') t := by
  exact hP.scomp_of_eq t
    (hasDerivAt_frequencyCoordinate_zero u anchor frequency targetPhase
      u' anchor' targetPhase' t hu ha hf hp hf0)
    (by simp [frequencyCoordinate, hf0])

end FractalSync.PaletteTemporal
