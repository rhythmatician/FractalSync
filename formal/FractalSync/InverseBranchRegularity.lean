import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.Complex.Analytic
import Mathlib.Topology.Algebra.Field
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination

/-!
# Local inverse branches of the quadratic family

The stored nonzero root selects a local branch without future parameter samples.
The global formula below is not asserted to be globally continuous: its complex
power uses a branch cut.  The theorems establish regularity at the anchor and
on the stated normalized slit plane.  These are exact-complex results, not
floating-point or visual landmark certificates.
-/

namespace FractalSync.InverseBranchRegularity

open Filter Topology

/-- The square-root section whose value at `r²` is the stored root `r`. -/
noncomputable def anchoredRoot (r q : ℂ) : ℂ :=
  r * (q / r ^ 2) ^ ((2 : ℂ)⁻¹)

/-- A nonzero stored root gives a genuine differentiable inverse germ. -/
theorem anchoredRoot_hasStrictDerivAt {r : ℂ} (hr : r ≠ 0) :
    HasStrictDerivAt (anchoredRoot r) (1 / (2 * r)) (r ^ 2) := by
  have h := ((hasStrictDerivAt_id (r ^ 2)).div_const (r ^ 2)).cpow_const
    (c := (2 : ℂ)⁻¹) (by simp [hr])
  convert h.const_mul r using 1
  simp [hr]
  field_simp

/-- The explicit section solves the square equation, even away from its continuity chart. -/
theorem anchoredRoot_sq {r : ℂ} (hr : r ≠ 0) (q : ℂ) :
    anchoredRoot r q ^ 2 = q := by
  simp [anchoredRoot, mul_pow]
  field_simp

/-- The section preserves the chosen sign at initialization. -/
theorem anchoredRoot_at_anchor {r : ℂ} (hr : r ≠ 0) :
    anchoredRoot r (r ^ 2) = r := by
  simp [anchoredRoot, hr]

/-- The chosen section is holomorphic on its explicitly normalized branch chart. -/
theorem anchoredRoot_analyticAt {r q : ℂ} (hr : r ≠ 0)
    (hchart : q / r ^ 2 ∈ Complex.slitPlane) :
    AnalyticAt ℂ (anchoredRoot r) q := by
  exact analyticAt_const.mul
    ((analyticAt_id.div analyticAt_const (pow_ne_zero 2 hr)).cpow analyticAt_const hchart)

/-- The actual local inverse germ is also the strict nearest-root choice near its anchor. -/
theorem anchoredRoot_eventually_strict_nearest {r : ℂ} (hr : r ≠ 0) :
    ∀ᶠ q in 𝓝 (r ^ 2), ‖anchoredRoot r q - r‖ < ‖anchoredRoot r q + r‖ := by
  have hc := (anchoredRoot_hasStrictDerivAt hr).hasDerivAt.continuousAt
  apply (hc.sub continuousAt_const).norm.eventually_lt (hc.add continuousAt_const).norm
  simpa [anchoredRoot_at_anchor hr, ← two_mul] using
    (norm_pos_iff.mpr (mul_ne_zero (show (2 : ℂ) ≠ 0 by norm_num) hr))

/-- Composing the anchored inverse germ with a moving parent is causal and differentiable. -/
theorem moving_section_hasDerivAt {p : ℂ → ℂ} {c r d : ℂ}
    (hp : HasDerivAt p d c) (hroot : r ^ 2 + c = p c) (hr : r ≠ 0) :
    HasDerivAt (fun a => anchoredRoot r (p a - a)) ((d - 1) / (2 * r)) c := by
  have heq : p c - c = r ^ 2 := by linear_combination -hroot
  have h : HasDerivAt (anchoredRoot r) (1 / (2 * r)) (p c - c) :=
    heq.symm ▸ (anchoredRoot_hasStrictDerivAt hr).hasDerivAt
  simpa [div_eq_mul_inv, mul_comm] using
    h.comp c (h := fun a => p a - a) (hp.sub (hasDerivAt_id c))

/-- Actual local branch existence requires only the present nonzero root and parent germ. -/
theorem inverse_branch_exists {p : ℂ → ℂ} {c r d : ℂ}
    (hp : HasDerivAt p d c) (hroot : r ^ 2 + c = p c) (hr : r ≠ 0) :
    ∃ b : ℂ → ℂ, b c = r ∧ (∀ a, b a ^ 2 + a = p a) ∧
      HasDerivAt b ((d - 1) / (2 * r)) c := by
  refine ⟨fun a => anchoredRoot r (p a - a), ?_, ?_,
    moving_section_hasDerivAt hp hroot hr⟩
  · simpa [← hroot] using anchoredRoot_at_anchor hr
  · simp [anchoredRoot_sq hr]

/-- Differentiating the actual parent equation exposes the inverse conditioning factor. -/
theorem branch_derivative_relation {b p : ℂ → ℂ} {c e d : ℂ}
    (hb : HasDerivAt b e c) (hp : HasDerivAt p d c)
    (heq : (fun a => b a ^ 2 + a) =ᶠ[𝓝 c] p) :
    2 * b c * e + 1 = d := by
  have h : HasDerivAt (fun a => b a ^ 2 + a) (2 * b c * e + 1) c := by
    simpa using (hb.pow 2).add (hasDerivAt_id c)
  exact (h.congr_of_eventuallyEq heq.symm).unique hp

/-- A simple inverse branch has the derivative used by continuation predictors. -/
theorem branch_derivative {b p : ℂ → ℂ} {c e d : ℂ}
    (hb : HasDerivAt b e c) (hp : HasDerivAt p d c)
    (heq : (fun a => b a ^ 2 + a) =ᶠ[𝓝 c] p) (hnonzero : b c ≠ 0) :
    e = (d - 1) / (2 * b c) := by
  apply (eq_div_iff (mul_ne_zero (by norm_num) hnonzero)).2
  linear_combination branch_derivative_relation hb hp heq

/-- At a coalescence, a transverse radicand zero prevents a differentiable inverse branch. -/
theorem no_differentiable_branch_at_transverse_collision {b p : ℂ → ℂ} {c d : ℂ}
    (hp : HasDerivAt p d c) (heq : (fun a => b a ^ 2 + a) =ᶠ[𝓝 c] p)
    (hzero : b c = 0) (htransverse : d ≠ 1) :
    ¬ DifferentiableAt ℂ b c := by
  intro hb
  exact htransverse (by simpa [hzero] using
    (branch_derivative_relation hb.hasDerivAt hp heq).symm)

/-- The current simple fixed point selects its own local fixed-point anchor germ. -/
noncomputable def fixedPointAnchor (p c : ℂ) : ℂ :=
  (1 - anchoredRoot (1 - 2 * p) (1 - 4 * c)) / 2

theorem fixedPoint_discriminant_eq {p c : ℂ} (hp : p ^ 2 + c = p) :
    1 - 4 * c = (1 - 2 * p) ^ 2 := by
  linear_combination -4 * hp

/-- The explicit anchor solves the actual fixed-point equation. -/
theorem fixedPointAnchor_fixed (p c : ℂ) (hsimple : 1 - 2 * p ≠ 0) :
    fixedPointAnchor p c ^ 2 + c = fixedPointAnchor p c := by
  have hs := anchoredRoot_sq hsimple (1 - 4 * c)
  unfold fixedPointAnchor
  linear_combination hs / 4

/-- Initialization keeps the supplied fixed point, including its sign choice. -/
theorem fixedPointAnchor_at_anchor {p c : ℂ} (hp : p ^ 2 + c = p)
    (hsimple : 1 - 2 * p ≠ 0) : fixedPointAnchor p c = p := by
  simp [fixedPointAnchor, fixedPoint_discriminant_eq hp, anchoredRoot_at_anchor hsimple]

/-- A simple fixed point supplies the analytic anchor premise for an inverse chain. -/
theorem fixedPointAnchor_analyticAt {p c : ℂ} (hp : p ^ 2 + c = p)
    (hsimple : 1 - 2 * p ≠ 0) : AnalyticAt ℂ (fixedPointAnchor p) c := by
  have hchart : (1 - 4 * c) / (1 - 2 * p) ^ 2 ∈ Complex.slitPlane := by
    simp [fixedPoint_discriminant_eq hp, hsimple]
  have h := (anchoredRoot_analyticAt hsimple hchart).comp
    (f := fun a : ℂ => 1 - 4 * a)
    (analyticAt_const.sub (analyticAt_const.mul analyticAt_id))
  exact (analyticAt_const.sub h).div analyticAt_const (by norm_num)

/-- The constructed fixed-point anchor has the simple-root derivative. -/
theorem fixedPointAnchor_hasDerivAt {p c : ℂ} (hp : p ^ 2 + c = p)
    (hsimple : 1 - 2 * p ≠ 0) :
    HasDerivAt (fixedPointAnchor p) (1 / (1 - 2 * p)) c := by
  have hd := (fixedPointAnchor_analyticAt hp hsimple).differentiableAt.hasDerivAt
  have hrel := branch_derivative_relation hd hd
    (Eventually.of_forall (fun a => fixedPointAnchor_fixed p a hsimple))
  rw [fixedPointAnchor_at_anchor hp hsimple] at hrel
  have heq : deriv (fixedPointAnchor p) c = 1 / (1 - 2 * p) := by
    apply (eq_div_iff hsimple).2
    linear_combination -hrel
  exact heq ▸ hd

/-- Continuous continuation on a connected parameter domain is fixed by one initial root.
The nonvanishing premise is required on the entire domain, not just sampled frames. -/
theorem continuous_branch_unique {X : Type*} [TopologicalSpace X] {s : Set X}
    {b₁ b₂ p c : X → ℂ} {x₀ : X} (hs : IsPreconnected s)
    (h₁ : ContinuousOn b₁ s) (h₂ : ContinuousOn b₂ s)
    (hroot₁ : ∀ x ∈ s, b₁ x ^ 2 + c x = p x)
    (hroot₂ : ∀ x ∈ s, b₂ x ^ 2 + c x = p x)
    (hnonzero : ∀ x ∈ s, b₂ x ≠ 0) (hx₀ : x₀ ∈ s) (hinit : b₁ x₀ = b₂ x₀) :
    Set.EqOn b₁ b₂ s := by
  apply hs.eq_of_sq_eq h₁ h₂ ?_ (fun hx => hnonzero _ hx) hx₀ hinit
  intro x hx
  exact add_right_cancel ((hroot₁ x hx).trans (hroot₂ x hx).symm)

/-- A finite stored chain fixes a recursively constructed local branch at each level. -/
noncomputable def localChain (old : ℕ → ℂ) (anchor : ℂ → ℂ) : ℕ → ℂ → ℂ
  | 0 => anchor
  | j + 1 => fun c => anchoredRoot (old (j + 1)) (localChain old anchor j c - c)

/-- The derivative recurrence for the initialized inverse chain. -/
noncomputable def chainDerivative (old : ℕ → ℂ) (d₀ : ℂ) : ℕ → ℂ
  | 0 => d₀
  | j + 1 => (chainDerivative old d₀ j - 1) / (2 * old (j + 1))

/-- The constructed chain satisfies the actual quadratic parent equation. -/
theorem localChain_parent_eq (old : ℕ → ℂ) (anchor : ℂ → ℂ) (j : ℕ)
    (hnonzero : old (j + 1) ≠ 0) (c : ℂ) :
    localChain old anchor (j + 1) c ^ 2 + c = localChain old anchor j c := by
  simp [localChain, anchoredRoot_sq hnonzero]

/-- At any finite depth, nonzero stored ancestors give actual local branch germs.
No future values of the parameter or parent branch occur in the construction. -/
theorem localChain_germ {old : ℕ → ℂ} {anchor : ℂ → ℂ} {c d₀ : ℂ} {N : ℕ}
    (hanchor : anchor c = old 0) (hd : HasDerivAt anchor d₀ c)
    (hchain : ∀ j < N, old (j + 1) ^ 2 + c = old j)
    (hnonzero : ∀ j < N, old (j + 1) ≠ 0) :
    ∀ j ≤ N, localChain old anchor j c = old j ∧
      HasDerivAt (localChain old anchor j) (chainDerivative old d₀ j) c := by
  intro j
  induction j with
  | zero => exact fun _ => ⟨hanchor, hd⟩
  | succ j ih =>
    intro hj
    have hjN : j < N := Nat.lt_of_succ_le hj
    obtain ⟨heval, hderiv⟩ := ih hjN.le
    refine ⟨?_, moving_section_hasDerivAt hderiv ((hchain j hjN).trans heval.symm)
      (hnonzero j hjN)⟩
    simpa [localChain, heval, ← hchain j hjN] using anchoredRoot_at_anchor (hnonzero j hjN)

/-- An analytic anchor gives analytic inverse germs at every finite noncritical depth. -/
theorem localChain_analytic {old : ℕ → ℂ} {anchor : ℂ → ℂ} {c : ℂ} {N : ℕ}
    (hanchor : anchor c = old 0) (ha : AnalyticAt ℂ anchor c)
    (hchain : ∀ j < N, old (j + 1) ^ 2 + c = old j)
    (hnonzero : ∀ j < N, old (j + 1) ≠ 0) :
    ∀ j ≤ N, AnalyticAt ℂ (localChain old anchor j) c := by
  intro j
  induction j with
  | zero => exact fun _ => ha
  | succ j ih =>
    intro hj
    have hjN : j < N := Nat.lt_of_succ_le hj
    have heval := (localChain_germ hanchor ha.differentiableAt.hasDerivAt
      hchain hnonzero j hjN.le).1
    have hchart : (localChain old anchor j c - c) / old (j + 1) ^ 2 ∈
        Complex.slitPlane := by simp [heval, ← hchain j hjN, hnonzero j hjN]
    exact (anchoredRoot_analyticAt (hnonzero j hjN) hchart).comp
      (f := fun a => localChain old anchor j a - a) ((ih hjN.le).sub analyticAt_id)

/-- All finitely many inverse levels are analytic and nonzero on one common neighborhood. -/
theorem localChain_common_neighborhood {old : ℕ → ℂ} {anchor : ℂ → ℂ} {c : ℂ} {N : ℕ}
    (hanchor : anchor c = old 0) (ha : AnalyticAt ℂ anchor c)
    (hchain : ∀ j < N, old (j + 1) ^ 2 + c = old j)
    (hnonzero : ∀ j < N, old (j + 1) ≠ 0) :
    ∀ᶠ a in 𝓝 c, ∀ j < N, AnalyticAt ℂ (localChain old anchor (j + 1)) a ∧
      localChain old anchor (j + 1) a ≠ 0 := by
  apply (Set.finite_Iio N).eventually_all.mpr
  intro j hj
  have han := localChain_analytic hanchor ha hchain hnonzero (j + 1) (Nat.succ_le_of_lt hj)
  have heval := (localChain_germ hanchor ha.differentiableAt.hasDerivAt
    hchain hnonzero (j + 1) (Nat.succ_le_of_lt hj)).1
  exact han.eventually_analyticAt.and
    (han.continuousAt.eventually_ne (by simpa [heval] using hnonzero j hj))

/-- A simple fixed point discharges the analytic-anchor premise for every finite depth.
Simplicity is not a repelling-multiplier or rendered-visibility hypothesis. -/
theorem fixedPointChain_germ {old : ℕ → ℂ} {c : ℂ} {N : ℕ}
    (hfixed : old 0 ^ 2 + c = old 0) (hsimple : 1 - 2 * old 0 ≠ 0)
    (hchain : ∀ j < N, old (j + 1) ^ 2 + c = old j)
    (hnonzero : ∀ j < N, old (j + 1) ≠ 0) :
    ∀ j ≤ N, localChain old (fixedPointAnchor (old 0)) j c = old j ∧
      HasDerivAt (localChain old (fixedPointAnchor (old 0)) j)
        (chainDerivative old (1 / (1 - 2 * old 0)) j) c ∧
      AnalyticAt ℂ (localChain old (fixedPointAnchor (old 0)) j) c := by
  intro j hj
  have hg := localChain_germ (fixedPointAnchor_at_anchor hfixed hsimple)
    (fixedPointAnchor_hasDerivAt hfixed hsimple) hchain hnonzero j hj
  exact ⟨hg.1, hg.2, localChain_analytic (fixedPointAnchor_at_anchor hfixed hsimple)
    (fixedPointAnchor_analyticAt hfixed hsimple) hchain hnonzero j hj⟩

/-- Two continuous finite-chain continuations with the same initialization agree
throughout a connected domain, provided the reference chain never coalesces. -/
theorem continuous_chain_unique {X : Type*} [TopologicalSpace X] {s : Set X} {N : ℕ}
    {b₁ b₂ : ℕ → X → ℂ} {c : X → ℂ} {x₀ : X} (hs : IsPreconnected s)
    (hcont₁ : ∀ j ≤ N, ContinuousOn (b₁ j) s)
    (hcont₂ : ∀ j ≤ N, ContinuousOn (b₂ j) s)
    (hchain₁ : ∀ j < N, ∀ x ∈ s, b₁ (j + 1) x ^ 2 + c x = b₁ j x)
    (hchain₂ : ∀ j < N, ∀ x ∈ s, b₂ (j + 1) x ^ 2 + c x = b₂ j x)
    (hnonzero : ∀ j < N, ∀ x ∈ s, b₂ (j + 1) x ≠ 0)
    (hx₀ : x₀ ∈ s) (hinit : ∀ j ≤ N, b₁ j x₀ = b₂ j x₀)
    (hanchor : Set.EqOn (b₁ 0) (b₂ 0) s) :
    ∀ j ≤ N, Set.EqOn (b₁ j) (b₂ j) s := by
  intro j
  induction j with
  | zero => exact fun _ => hanchor
  | succ j ih =>
    intro hj
    have hjN : j < N := Nat.lt_of_succ_le hj
    apply continuous_branch_unique hs (hcont₁ (j + 1) hj) (hcont₂ (j + 1) hj)
      (p := b₂ j) (c := c) ?_ (hchain₂ j hjN) (hnonzero j hjN) hx₀ (hinit (j + 1) hj)
    exact fun x hx => (hchain₁ j hjN x hx).trans (ih hjN.le hx)

/-- An explicit nonvanishing root path from `1` to `-1`; its square is a loop. -/
noncomputable def rootArch (t : ℝ) : ℂ :=
  1 - 2 * (t : ℂ) + 4 * Complex.I * (t : ℂ) * (1 - (t : ℂ))

theorem rootArch_ne_zero (t : ℝ) : rootArch t ≠ 0 := by
  intro h
  have hr : 1 - 2 * t = 0 := by simpa [rootArch] using congrArg Complex.re h
  have hi : 4 * t * (1 - t) = 0 := by simpa [rootArch] using congrArg Complex.im h
  nlinarith

/-- No current-target-only square-root rule can be continuous around every nonzero target.
The obstruction uses a loop that never reaches the branch coalescence at zero. -/
theorem no_continuous_square_root_on_punctured_plane (f : ℂ → ℂ)
    (hf : ContinuousOn f {z | z ≠ 0})
    (hroot : ∀ z : ℂ, z ≠ 0 → f z ^ 2 = z) : False := by
  have ha : Continuous rootArch := by unfold rootArch; fun_prop
  have hcomp : Continuous (fun t : ℝ => f (rootArch t ^ 2)) :=
    hf.comp_continuous (ha.pow 2) (fun t => pow_ne_zero 2 (rootArch_ne_zero t))
  have hsq : Set.EqOn ((fun t : ℝ => f (rootArch t ^ 2)) ^ 2) (rootArch ^ 2)
      Set.univ := fun t _ => hroot _ (pow_ne_zero 2 (rootArch_ne_zero t))
  rcases isPreconnected_univ.eq_or_eq_neg_of_sq_eq hcomp.continuousOn ha.continuousOn
    hsq (fun {t} _ => rootArch_ne_zero t) with h | h
  all_goals have h0 := h (x := 0) (Set.mem_univ 0)
  all_goals have h1 := h (x := 1) (Set.mem_univ 1)
  all_goals norm_num [rootArch] at h0 h1
  all_goals norm_num [h0] at h1

end FractalSync.InverseBranchRegularity
