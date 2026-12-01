import FractalSync.JuliaOrbitCertificate

/-!
# Composable Julia perturbation blocks

A parameter offset is fixed during each Julia orbit, but may differ between
frames. The exact blocks below are tied to actual iterates at that offset
parameter. Approximation contracts include input uncertainty, evaluation
defects and the domain needed by the following block. Their hypotheses must
be supplied by a numerical implementation; no IEEE arithmetic is certified.
-/

namespace FractalSync.JuliaPerturbationBlocks

open FractalSync.PeriodTwoAttachment (quadratic)
open FractalSync.JuliaOrbitCertificate (norm_enclosure)

noncomputable section

/-- Exact deviation update about a reference value, with a fixed parameter
offset. The offset is zero for pixels sharing the reference Julia parameter. -/
def perturbStep (a dc δ : ℂ) : ℂ := 2 * a * δ + δ ^ 2 + dc

/-- Reusing a reference at parameter `c` for parameter `c + dc` adds `dc`
at every original iteration, not only to the initial pixel coordinate. -/
theorem quadratic_parameter_perturbation (c a dc δ : ℂ) :
    quadratic (c + dc) (a + δ) = quadratic c a + perturbStep a dc δ := by
  unfold quadratic perturbStep
  ring

/-- The reference orbit keeps its original parameter throughout. -/
def referenceValue (c a : ℂ) (n : ℕ) : ℂ := ((quadratic c)^[n]) a

/-- An exact block of `N` original iterations, beginning at reference time `n`.
The output is a deviation from the reference at time `n + N`. -/
def perturbBlock (c a dc : ℂ) (n N : ℕ) (δ : ℂ) : ℂ :=
  ((quadratic (c + dc))^[N]) (referenceValue c a n + δ) -
    referenceValue c a (n + N)

theorem perturbBlock_zero (c a dc δ : ℂ) (n : ℕ) :
    perturbBlock c a dc n 0 δ = δ := by
  simp [perturbBlock]

theorem perturbBlock_one (c a dc δ : ℂ) (n : ℕ) :
    perturbBlock c a dc n 1 δ = perturbStep (referenceValue c a n) dc δ := by
  simp [perturbBlock, referenceValue, Function.iterate_succ_apply',
    quadratic_parameter_perturbation]

/-- Blocks compose at the correct reference time. The parameter offset is the
same in both blocks, so this is still an iterate of one Julia polynomial. -/
theorem perturbBlock_compose (c a dc δ : ℂ) (n N M : ℕ) :
    perturbBlock c a dc n (N + M) δ =
      perturbBlock c a dc (n + N) M (perturbBlock c a dc n N δ) := by
  simp [perturbBlock, sub_eq_add_neg, add_comm, add_left_comm,
    ← Function.iterate_add_apply]

/-- A polynomial block certificate must cover the full incoming uncertainty
ball. `T` bounds model truncation on the disk; `rho` bounds the actual stored
evaluation, including any coefficient and arithmetic error. -/
theorem approximate_block_contract (f p : ℂ → ℂ) (x y y' : ℂ)
    (r E L T rho : ℝ) (hL : 0 ≤ L)
    (hinput : ‖x - y‖ ≤ E) (hdomain : ‖y‖ + E ≤ r)
    (hmodel : ∀ z, ‖z‖ ≤ r → ‖f z - p z‖ ≤ T)
    (hlip : ∀ z w, ‖z‖ ≤ r → ‖w‖ ≤ r → ‖p z - p w‖ ≤ L * ‖z - w‖)
    (hround : ‖p y - y'‖ ≤ rho) :
    ‖x‖ ≤ r ∧ ‖f x - y'‖ ≤ T + L * E + rho := by
  have hx : ‖x‖ ≤ r := ((norm_enclosure x y E hinput).2).trans hdomain
  have hy : ‖y‖ ≤ r :=
    (le_add_of_nonneg_right ((norm_nonneg (x - y)).trans hinput)).trans hdomain
  refine ⟨hx, ?_⟩
  calc
    ‖f x - y'‖ ≤ ‖f x - p x‖ + (‖p x - p y‖ + ‖p y - y'‖) :=
      (norm_sub_le_norm_sub_add_norm_sub _ _ _).trans
        (add_le_add_left (norm_sub_le_norm_sub_add_norm_sub _ _ _) _)
    _ ≤ T + L * E + rho := by
      simpa only [add_assoc] using add_le_add (hmodel x hx)
        (add_le_add ((hlip x y hx hy).trans (mul_le_mul_of_nonneg_left hinput hL)) hround)

/-- This contract requires the second disk to contain the whole first output
ball. Local model and evaluation budgets propagate through the second block's
Lipschitz factor; the intermediate reference time is handled separately by
`perturbBlock_compose`. -/
theorem two_block_contract (f p g q : ℂ → ℂ) (x y v w : ℂ)
    (r₁ r₂ E L₁ L₂ T₁ T₂ rho₁ rho₂ : ℝ)
    (hL₁ : 0 ≤ L₁) (hL₂ : 0 ≤ L₂)
    (hinput : ‖x - y‖ ≤ E) (hdomain₁ : ‖y‖ + E ≤ r₁)
    (hmodel₁ : ∀ z, ‖z‖ ≤ r₁ → ‖f z - p z‖ ≤ T₁)
    (hlip₁ : ∀ z z', ‖z‖ ≤ r₁ → ‖z'‖ ≤ r₁ →
      ‖p z - p z'‖ ≤ L₁ * ‖z - z'‖)
    (hround₁ : ‖p y - v‖ ≤ rho₁)
    (hdomain₂ : ‖v‖ + (T₁ + L₁ * E + rho₁) ≤ r₂)
    (hmodel₂ : ∀ z, ‖z‖ ≤ r₂ → ‖g z - q z‖ ≤ T₂)
    (hlip₂ : ∀ z z', ‖z‖ ≤ r₂ → ‖z'‖ ≤ r₂ →
      ‖q z - q z'‖ ≤ L₂ * ‖z - z'‖)
    (hround₂ : ‖q v - w‖ ≤ rho₂) :
    ‖x‖ ≤ r₁ ∧ ‖f x‖ ≤ r₂ ∧
      ‖g (f x) - w‖ ≤ T₂ + L₂ * (T₁ + L₁ * E + rho₁) + rho₂ := by
  have hfirst := approximate_block_contract f p x y v r₁ E L₁ T₁ rho₁
    hL₁ hinput hdomain₁ hmodel₁ hlip₁ hround₁
  exact ⟨hfirst.1, approximate_block_contract g q (f x) v w r₂
    (T₁ + L₁ * E + rho₁) L₂ T₂ rho₂ hL₂ hfirst.2 hdomain₂ hmodel₂ hlip₂ hround₂⟩

/-- Any chosen finite schedule of variable-length blocks retains an error
certificate at its accumulated original-iteration times. Each local contract
must already include its domain and approximation/evaluation budgets, for
example by `approximate_block_contract`. Endpoints alone do not certify that
no interior iteration crossed the bailout radius. -/
theorem adaptive_block_orbit_certificate (c a dc δ : ℂ)
    (time length : ℕ → ℕ) (p : ℕ → ℂ) (E : ℕ → ℝ)
    (htime0 : time 0 = 0)
    (htime : ∀ k, time (k + 1) = time k + length k)
    (h0 : ‖δ - p 0‖ ≤ E 0)
    (hblock : ∀ k z, ‖z - p k‖ ≤ E k →
      ‖perturbBlock c a dc (time k) (length k) z - p (k + 1)‖ ≤ E (k + 1))
    (n : ℕ) :
    ‖((quadratic (c + dc))^[time n]) (a + δ) -
      (referenceValue c a (time n) + p n)‖ ≤ E n := by
  suffices h : ‖perturbBlock c a dc 0 (time n) δ - p n‖ ≤ E n by
    simpa only [perturbBlock, zero_add, referenceValue, Function.iterate_zero_apply,
      sub_sub] using h
  induction n with
  | zero => simpa only [htime0, perturbBlock_zero] using h0
  | succ n ih =>
      rw [htime n, perturbBlock_compose, zero_add]
      exact hblock n _ ih

/-- The linear response coefficient with respect to a fixed parameter shift,
for an initial point independent of the parameter. -/
def parameterCoefficient (c a : ℂ) : ℕ → ℂ
  | 0 => 0
  | n + 1 => 2 * referenceValue c a n * parameterCoefficient c a n + 1

/-- The recurrence coefficient is the actual complex derivative in the
parameter, with the initial point held fixed. -/
theorem referenceValue_hasDerivAt (c a : ℂ) (n : ℕ) :
    HasDerivAt (fun p : ℂ => referenceValue p a n) (parameterCoefficient c a n) c := by
  induction n with
  | zero => simpa [referenceValue, parameterCoefficient] using hasDerivAt_const c a
  | succ n ih =>
      simpa [parameterCoefficient, referenceValue, Function.iterate_succ_apply',
        quadratic] using (ih.pow 2).add (hasDerivAt_id c)

def parameterPredictor (c a dc : ℂ) (n : ℕ) : ℂ :=
  referenceValue c a n + parameterCoefficient c a n * dc

def parameterResidual (c a dc : ℂ) (n : ℕ) : ℂ :=
  ((quadratic (c + dc))^[n]) a - parameterPredictor c a dc n

/-- The predictor's actual one-step defect is quadratic in the parameter
offset. This identity includes the offset at every iteration. -/
theorem parameterPredictor_defect (c a dc : ℂ) (n : ℕ) :
    quadratic (c + dc) (parameterPredictor c a dc n) -
      parameterPredictor c a dc (n + 1) =
        (parameterCoefficient c a n * dc) ^ 2 := by
  simp only [parameterPredictor, parameterCoefficient, referenceValue,
    Function.iterate_succ_apply', quadratic]
  ring

/-- The actual residual obeys a nonlinear recurrence even though the predictor
is first order in the parameter. Omitting the squared residual is not exact. -/
theorem parameterResidual_recurrence (c a dc : ℂ) (n : ℕ) :
    parameterResidual c a dc (n + 1) =
      2 * parameterPredictor c a dc n * parameterResidual c a dc n +
        parameterResidual c a dc n ^ 2 + (parameterCoefficient c a n * dc) ^ 2 := by
  have h := parameterPredictor_defect c a dc n
  simp only [parameterResidual, Function.iterate_succ_apply', quadratic] at h ⊢
  linear_combination h

/-- A finite-window coefficient for the quadratic parameter remainder. It is
uniform for every fixed parameter offset of norm at most `s`. -/
def parameterRemainderMajorant (c a : ℂ) (s : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 =>
      2 * (‖referenceValue c a n‖ + ‖parameterCoefficient c a n‖ * s) *
          parameterRemainderMajorant c a s n +
        s ^ 2 * parameterRemainderMajorant c a s n ^ 2 +
        ‖parameterCoefficient c a n‖ ^ 2

theorem parameterRemainderMajorant_nonneg (c a : ℂ) (s : ℝ) (hs : 0 ≤ s)
    (n : ℕ) : 0 ≤ parameterRemainderMajorant c a s n := by
  induction n with
  | zero => exact le_refl 0
  | succ n ih =>
      simp only [parameterRemainderMajorant]
      positivity

theorem parameterPredictor_norm_le (c a dc : ℂ) (s : ℝ) (hdc : ‖dc‖ ≤ s)
    (n : ℕ) :
    ‖parameterPredictor c a dc n‖ ≤
      ‖referenceValue c a n‖ + ‖parameterCoefficient c a n‖ * s := by
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul]
  gcongr

theorem parameterPredictor_defect_le (c a dc : ℂ) (s : ℝ) (hdc : ‖dc‖ ≤ s)
    (n : ℕ) :
    ‖quadratic (c + dc) (parameterPredictor c a dc n) -
      parameterPredictor c a dc (n + 1)‖ ≤ (‖parameterCoefficient c a n‖ * s) ^ 2 := by
  rw [parameterPredictor_defect, norm_pow, norm_mul]
  gcongr

/-- The actual Julia orbit, at a neighboring parameter, lies within a proved
quadratic remainder of the first-order predictor. The initial point is fixed;
this does not assume a moving camera anchor has the same derivative. -/
theorem parameterPredictor_error (c a dc : ℂ) (s : ℝ)
    (hdc : ‖dc‖ ≤ s) (n : ℕ) :
    ‖((quadratic (c + dc))^[n]) a - parameterPredictor c a dc n‖ ≤
      s ^ 2 * parameterRemainderMajorant c a s n := by
  induction n with
  | zero => simp [parameterPredictor, referenceValue, parameterCoefficient,
      parameterRemainderMajorant]
  | succ n ih =>
      have hpred := parameterPredictor_norm_le c a dc s hdc n
      have hdefect :
          ‖FractalSync.JuliaOrbitCertificate.scaledStep (c + dc) 1
              (parameterPredictor c a dc n) - parameterPredictor c a dc (n + 1)‖ ≤
            (‖parameterCoefficient c a n‖ * s) ^ 2 := by
        simpa only [FractalSync.JuliaOrbitCertificate.scaledStep, quadratic,
          div_one, one_mul] using parameterPredictor_defect_le c a dc s hdc n
      have hstep := FractalSync.JuliaOrbitCertificate.scaledStep_error_le
        (c + dc) 1 _ _ _ _ _ _ hpred ih hdefect
      convert hstep using 1
      · simp only [Function.iterate_succ_apply', FractalSync.JuliaOrbitCertificate.scaledStep,
          quadratic, div_one, one_mul]
      · simp only [parameterRemainderMajorant, norm_one, div_one]
        ring

end

end FractalSync.JuliaPerturbationBlocks
