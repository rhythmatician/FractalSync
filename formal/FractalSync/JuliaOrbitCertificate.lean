import FractalSync.JuliaCriticalZoom

/-!
# Finite-orbit certificates for Julia block acceleration

The exact scaled quadratic is conjugate to the original map. Bounds on actual
local defects propagate to the actual orbit and give finite bailout and smooth
escape-count certificates. Coefficient truncation, rounding and evaluation
errors must all be included in the supplied defects. This does not certify an
IEEE implementation or replace orbit-history shading with escape-time color.
-/

namespace FractalSync.JuliaOrbitCertificate

open FractalSync.PeriodTwoAttachment (quadratic)

noncomputable section

/-- The original quadratic in the coordinate `w = b * z`. -/
def scaledStep (c b w : ℂ) : ℂ := w ^ 2 / b + b * c

/-- Exact perturbation around any reference value, with the parameter fixed. -/
theorem quadratic_perturbation (c a δ : ℂ) :
    quadratic c (a + δ) = quadratic c a + (2 * a * δ + δ ^ 2) := by
  unfold quadratic
  ring

/-- The scalar positive-iterate field has exact half-turn symmetry. A shader
using directional lighting or other asymmetric channels need not share it. -/
theorem positive_iterate_neg (c z : ℂ) (n : ℕ) :
    ((quadratic c)^[n + 1]) (-z) = ((quadratic c)^[n + 1]) z := by
  simp only [Function.iterate_succ_apply, FractalSync.JuliaEyeDynamics.quadratic_neg]

/-- Nonzero scaling changes coordinates without replacing the map. -/
theorem scaledStep_conjugacy (c b z : ℂ) (hb : b ≠ 0) :
    scaledStep c b (b * z) = b * quadratic c z := by
  dsimp only [scaledStep, quadratic]
  field_simp

/-- The coordinate identity holds for every finite iterate. -/
theorem scaledStep_iterate (c b z : ℂ) (hb : b ≠ 0) (n : ℕ) :
    ((scaledStep c b)^[n]) (b * z) = b * ((quadratic c)^[n]) z := by
  have h : Function.Semiconj (fun z : ℂ => b * z) (quadratic c) (scaledStep c b) :=
    fun z => (scaledStep_conjugacy c b z hb).symm
  exact ((h.iterate_right n) z).symm

/-- Repeating an exact block of length `N` preserves the original iteration
count; no quadratic substitute has been introduced. -/
theorem exact_block_iterate (c b z : ℂ) (hb : b ≠ 0) (N k : ℕ) :
    (((scaledStep c b)^[N])^[k]) (b * z) =
      b * ((quadratic c)^[N * k]) z := by
  rw [← Function.iterate_mul, scaledStep_iterate c b z hb]

/-- The difference identity retains the exact quadratic dependence on the error. -/
theorem scaledStep_sub_eq (c b x y : ℂ) :
    scaledStep c b x - scaledStep c b y =
      (2 * y * (x - y) + (x - y) ^ 2) / b := by
  unfold scaledStep
  ring

/-- One step of an approximate sequence, including its actual local defect.
Applied to truncated polynomials pointwise, this is the whole-disk error
recurrence once the polynomial norms and discarded tails are bounded. -/
theorem scaledStep_error_le (c b x y y' : ℂ) (S E T : ℝ)
    (hy : ‖y‖ ≤ S) (hxy : ‖x - y‖ ≤ E)
    (hdefect : ‖scaledStep c b y - y'‖ ≤ T) :
    ‖scaledStep c b x - y'‖ ≤ (2 * S * E + E ^ 2) / ‖b‖ + T := by
  have hS : 0 ≤ S := (norm_nonneg y).trans hy
  calc
    _ ≤ ‖scaledStep c b x - scaledStep c b y‖ +
        ‖scaledStep c b y - y'‖ := norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ (2 * ‖y‖ * ‖x - y‖ + ‖x - y‖ ^ 2) / ‖b‖ + T := by
      rw [scaledStep_sub_eq, norm_div]
      refine add_le_add (div_le_div_of_nonneg_right ?_ (norm_nonneg b)) hdefect
      simpa only [Complex.norm_mul, Complex.norm_pow, Complex.norm_two] using
        norm_add_le (2 * y * (x - y)) ((x - y) ^ (2 : ℕ))
    _ ≤ _ := by gcongr

/-- Every bound applies to the actual orbit, conditional on the complete
local-defect ledger. In particular, truncation alone is not a rounding budget. -/
theorem orbit_error_certificate (c b w : ℂ) (p : ℕ → ℂ)
    (S E T : ℕ → ℝ)
    (h0 : ‖w - p 0‖ ≤ E 0)
    (hp : ∀ k, ‖p k‖ ≤ S k)
    (hdefect : ∀ k, ‖scaledStep c b (p k) - p (k + 1)‖ ≤ T k)
    (hstep : ∀ k, (2 * S k * E k + E k ^ 2) / ‖b‖ + T k ≤ E (k + 1))
    (n : ℕ) : ‖((scaledStep c b)^[n]) w - p n‖ ≤ E n := by
  induction n with
  | zero => exact h0
  | succ n ih =>
      rw [Function.iterate_succ_apply']
      exact (scaledStep_error_le c b _ _ _ _ _ _ (hp n) ih (hdefect n)).trans (hstep n)

/-- A complex error disk supplies both radial bounds. -/
theorem norm_enclosure (x y : ℂ) (E : ℝ) (h : ‖x - y‖ ≤ E) :
    ‖y‖ - E ≤ ‖x‖ ∧ ‖x‖ ≤ ‖y‖ + E := by
  have hdiff := (abs_norm_sub_norm_le x y).trans h
  constructor
  · linarith [(abs_le.mp hdiff).1]
  · linarith [(abs_le.mp hdiff).2]

/-- A certified approximate orbit can determine the first bailout step.
Every skipped intermediate step must satisfy the upper guard. -/
theorem first_bailout_certificate (x p : ℕ → ℂ) (E : ℕ → ℝ)
    (R : ℝ) (N : ℕ) (herror : ∀ k ≤ N, ‖x k - p k‖ ≤ E k)
    (hbefore : ∀ k < N, ‖p k‖ + E k < R)
    (hat : R ≤ ‖p N‖ - E N) :
    (∀ k < N, ‖x k‖ < R) ∧ R ≤ ‖x N‖ := by
  exact ⟨fun k hk => ((norm_enclosure (x k) (p k) (E k)
    (herror k hk.le)).2).trans_lt (hbefore k hk),
    hat.trans (norm_enclosure (x N) (p N) (E N) (herror N le_rfl)).1⟩

/-- The usual smooth escape count with natural logarithms. Its domain in the
following theorems is restricted to radii strictly greater than one. -/
def smoothCount (n : ℕ) (r : ℝ) : ℝ :=
  (n : ℝ) + 1 - Real.log (Real.log r) / Real.log 2

/-- At a fixed original iteration count, the smooth count decreases with radius. -/
theorem smoothCount_antitone (n : ℕ) {a b : ℝ} (ha : 1 < a) (hab : a ≤ b) :
    smoothCount n b ≤ smoothCount n a := by
  unfold smoothCount
  exact sub_le_sub_left (div_le_div_of_nonneg_right
    (Real.log_le_log (Real.log_pos ha) (Real.log_le_log (zero_lt_one.trans ha) hab))
    (Real.log_pos (by norm_num : (1 : ℝ) < 2)).le) _

/-- After the bailout count is certified, an error disk bounds the actual
smooth escape observable. This does not bound a different shading channel. -/
theorem smoothCount_enclosure (n : ℕ) (x y : ℂ) (E : ℝ)
    (herror : ‖x - y‖ ≤ E) (hlo : 1 < ‖y‖ - E) :
    smoothCount n (‖y‖ + E) ≤ smoothCount n ‖x‖ ∧
      smoothCount n ‖x‖ ≤ smoothCount n (‖y‖ - E) := by
  exact ⟨smoothCount_antitone n
    (hlo.trans_le (norm_enclosure x y E herror).1) (norm_enclosure x y E herror).2,
    smoothCount_antitone n hlo (norm_enclosure x y E herror).1⟩

end

end FractalSync.JuliaOrbitCertificate
