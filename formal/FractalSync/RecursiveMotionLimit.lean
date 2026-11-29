import FractalSync.RecursiveContraction
import FractalSync.RecursiveMotionBounds
import Mathlib.Analysis.Calculus.UniformLimitsDeriv

/-!
# Actual derivatives of infinite affine recursive geometry

Issue #283. This module treats fixed contractive continuous linear parts and
time-dependent translations. The finite geometry is the literal address prefix
with zero seed. Its derivative is another literal prefix, with the translation
derivatives in place of the translations. Uniform geometric tails then justify
differentiating the infinite limit. Time-dependent linear parts require extra
product-rule terms and are not covered by this subclass.
-/

namespace FractalSync.RecursiveMotionLimit

open Filter FractalSync.RecursiveArchitecture
open scoped Topology NNReal

variable {E I : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The actual finite affine recursive geometry, with a fixed zero seed. -/
noncomputable def affinePrefix (A : I → E →L[ℝ] E) (b : I → ℝ → E)
    (n : ℕ) (a : ℕ → I) (t : ℝ) : E :=
  addressPrefix (fun i x => A i x + b i t) n a 0

/-- The limit of the literal finite prefixes. Theorems below establish its
existence and identity; no behavior is claimed without their contraction bounds. -/
noncomputable def affineLimit (A : I → E →L[ℝ] E) (b : I → ℝ → E)
    (a : ℕ → I) (t : ℝ) : E :=
  limUnder atTop (fun n => affinePrefix A b n a t)

/-- Translation leaves the operator-norm contraction bound unchanged. -/
theorem affine_generator_lipschitz (A : E →L[ℝ] E) (s : ℝ≥0)
    (hA : ‖A‖ ≤ s) (b : E) : LipschitzWith s (fun x => A x + b) := by
  refine LipschitzWith.of_dist_le_mul fun x y => ?_
  simpa only [dist_add_right] using
    (A.dist_le_opNorm x y).trans (mul_le_mul_of_nonneg_right hA dist_nonneg)

/-- The derivative of a finite prefix is the same affine recursion with
translation velocities substituted and a zero derivative seed. -/
theorem hasDerivAt_affinePrefix
    (A : I → E →L[ℝ] E) (b db : I → ℝ → E)
    (hb : ∀ i t, HasDerivAt (b i) (db i t) t) (n : ℕ) (a : ℕ → I) (t : ℝ) :
    HasDerivAt (fun u => affinePrefix A b n a u) (affinePrefix A db n a t) t := by
  induction n generalizing a with
  | succ n ih =>
    exact ((A (a 0)).hasFDerivAt.comp_hasDerivAt t
      (ih (fun k => a (k + 1)))).add (hb (a 0) t)
  | zero => exact hasDerivAt_const t 0

/-- Contraction constructs the actual position limit at each time; the
translation bound may depend on time. -/
theorem tendsto_affinePrefix [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b : I → ℝ → E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1) (a : ℕ → I) (t B : ℝ)
    (hB : ∀ i, ‖b i t‖ ≤ B) :
    Tendsto (fun n => affinePrefix A b n a t) atTop (𝓝 (affineLimit A b a t)) := by
  obtain ⟨y, hy, _⟩ := exists_address_limit (fun i x => A i x + b i t) s B (0 : E)
    (fun i => affine_generator_lipschitz (A i) s (hA i) (b i t)) hs
    (by simpa only [map_zero, zero_add, dist_zero_left] using hB) a
  exact tendsto_nhds_limUnder ⟨y, hy⟩

/-- Quantitative truncation error for the literal finite prefix and its
constructed infinite limit. The same theorem will control velocity and acceleration. -/
theorem affinePrefix_error [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b : I → ℝ → E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1) (a : ℕ → I) (t B : ℝ)
    (hB : ∀ i, ‖b i t‖ ≤ B) (n : ℕ) :
    dist (affinePrefix A b n a t) (affineLimit A b a t) ≤
      B * (s : ℝ) ^ n / (1 - s) := by
  exact dist_le_of_le_geometric_of_tendsto (s : ℝ) B hs
    (fun k => addressPrefix_increment (fun i x => A i x + b i t) s B (0 : E)
      (fun i => affine_generator_lipschitz (A i) s (hA i) (b i t))
      (by simpa only [map_zero, zero_add, dist_zero_left] using hB) k a)
    (tendsto_affinePrefix A b s hA hs a t B hB) n

/-- A uniform translation bound gives uniform-in-time convergence of the
actual recursive geometry. It will be applied to translation velocities. -/
theorem tendstoUniformly_affinePrefix [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b : I → ℝ → E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1) (a : ℕ → I) (B : ℝ)
    (hB : ∀ t i, ‖b i t‖ ≤ B) :
    TendstoUniformly (fun n t => affinePrefix A b n a t) (affineLimit A b a) atTop := by
  have htail : Tendsto (fun n => B * (s : ℝ) ^ n / (1 - s)) atTop (𝓝 0) := by
    simpa only [mul_zero, zero_div] using
      ((tendsto_pow_atTop_nhds_zero_of_lt_one s.2 (show (s : ℝ) < 1 from hs)).const_mul B).div_const
        (1 - (s : ℝ))
  exact Metric.tendstoUniformly_iff.mpr fun epsilon hepsilon =>
    (htail.eventually (gt_mem_nhds hepsilon)).mono fun n hn t =>
      (dist_comm _ _).trans_lt ((affinePrefix_error A b s hA hs a t B (hB t) n).trans_lt hn)

/-- The derivative of the actual infinite recursive geometry is the infinite
recursion of translation velocities. The velocity bound is uniform in time;
the position bound only needs to exist separately at each time. -/
theorem hasDerivAt_affineLimit [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b db : I → ℝ → E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1)
    (hb : ∀ i t, HasDerivAt (b i) (db i t) t)
    (B : ℝ → ℝ) (D : ℝ) (hB : ∀ t i, ‖b i t‖ ≤ B t)
    (hD : ∀ t i, ‖db i t‖ ≤ D) (a : ℕ → I) (t : ℝ) :
    HasDerivAt (affineLimit A b a) (affineLimit A db a t) t := by
  exact hasDerivAt_of_tendstoUniformly
    (tendstoUniformly_affinePrefix A db s hA hs a D hD)
    (Eventually.of_forall fun n t => hasDerivAt_affinePrefix A b db hb n a t)
    (fun u => tendsto_affinePrefix A b s hA hs a u (B u) (hB u)) t

/-- The actual finite derivative function is identified with the velocity recursion. -/
theorem deriv_affinePrefix
    (A : I → E →L[ℝ] E) (b db : I → ℝ → E)
    (hb : ∀ i t, HasDerivAt (b i) (db i t) t) (n : ℕ) (a : ℕ → I) :
    deriv (affinePrefix A b n a) = affinePrefix A db n a := by
  exact funext fun t => (hasDerivAt_affinePrefix A b db hb n a t).deriv

/-- The actual infinite derivative function is identified with the velocity limit. -/
theorem deriv_affineLimit [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b db : I → ℝ → E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1)
    (hb : ∀ i t, HasDerivAt (b i) (db i t) t)
    (B : ℝ → ℝ) (D : ℝ) (hB : ∀ t i, ‖b i t‖ ≤ B t)
    (hD : ∀ t i, ‖db i t‖ ≤ D) (a : ℕ → I) :
    deriv (affineLimit A b a) = affineLimit A db a := by
  exact funext fun t => (hasDerivAt_affineLimit A b db s hA hs hb B D hB hD a t).deriv

/-- The geometric tail is now an error bound for the actual time derivatives,
not just a separately defined velocity sequence. -/
theorem deriv_affinePrefix_error [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b db : I → ℝ → E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1)
    (hb : ∀ i t, HasDerivAt (b i) (db i t) t)
    (B : ℝ → ℝ) (D : ℝ) (hB : ∀ t i, ‖b i t‖ ≤ B t)
    (hD : ∀ t i, ‖db i t‖ ≤ D) (a : ℕ → I) (t : ℝ) (n : ℕ) :
    dist (deriv (affinePrefix A b n a) t) (deriv (affineLimit A b a) t) ≤
      D * (s : ℝ) ^ n / (1 - s) := by
  simpa only [deriv_affinePrefix A b db hb n a,
    deriv_affineLimit A b db s hA hs hb B D hB hD a] using
      affinePrefix_error A db s hA hs a t D (hD t) n

/-- Convergence of the actual derivative functions is uniform in musical time. -/
theorem tendstoUniformly_deriv_affinePrefix [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b db : I → ℝ → E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1)
    (hb : ∀ i t, HasDerivAt (b i) (db i t) t)
    (B : ℝ → ℝ) (D : ℝ) (hB : ∀ t i, ‖b i t‖ ≤ B t)
    (hD : ∀ t i, ‖db i t‖ ≤ D) (a : ℕ → I) :
    TendstoUniformly (fun n => deriv (affinePrefix A b n a))
      (deriv (affineLimit A b a)) atTop := by
  simpa only [deriv_affinePrefix A b db hb,
    deriv_affineLimit A b db s hA hs hb B D hB hD a] using
      tendstoUniformly_affinePrefix A db s hA hs a D hD

/-- Actual second derivative of a finite recursive prefix. -/
theorem hasDerivAt_deriv_affinePrefix
    (A : I → E →L[ℝ] E) (b db ddb : I → ℝ → E)
    (hb : ∀ i t, HasDerivAt (b i) (db i t) t)
    (hdb : ∀ i t, HasDerivAt (db i) (ddb i t) t) (n : ℕ) (a : ℕ → I) (t : ℝ) :
    HasDerivAt (deriv (affinePrefix A b n a)) (affinePrefix A ddb n a t) t := by
  simpa only [deriv_affinePrefix A b db hb n a] using
    hasDerivAt_affinePrefix A db ddb hdb n a t

/-- Actual second derivative of the infinite recursive geometry. This requires
one uniform acceleration bound in addition to the uniform velocity bound. -/
theorem hasDerivAt_deriv_affineLimit [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b db ddb : I → ℝ → E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1)
    (hb : ∀ i t, HasDerivAt (b i) (db i t) t)
    (hdb : ∀ i t, HasDerivAt (db i) (ddb i t) t)
    (B : ℝ → ℝ) (D F : ℝ) (hB : ∀ t i, ‖b i t‖ ≤ B t)
    (hD : ∀ t i, ‖db i t‖ ≤ D) (hF : ∀ t i, ‖ddb i t‖ ≤ F)
    (a : ℕ → I) (t : ℝ) :
    HasDerivAt (deriv (affineLimit A b a)) (affineLimit A ddb a t) t := by
  simpa only [deriv_affineLimit A b db s hA hs hb B D hB hD a] using
    hasDerivAt_affineLimit A db ddb s hA hs hdb (fun _ => D) F hD hF a t

/-- Actual acceleration truncation has the same geometric decay as position
and velocity, with the generator acceleration bound as numerator. -/
theorem deriv2_affinePrefix_error [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b db ddb : I → ℝ → E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1)
    (hb : ∀ i t, HasDerivAt (b i) (db i t) t)
    (hdb : ∀ i t, HasDerivAt (db i) (ddb i t) t)
    (B : ℝ → ℝ) (D F : ℝ) (hB : ∀ t i, ‖b i t‖ ≤ B t)
    (hD : ∀ t i, ‖db i t‖ ≤ D) (hF : ∀ t i, ‖ddb i t‖ ≤ F)
    (a : ℕ → I) (t : ℝ) (n : ℕ) :
    dist (deriv (deriv (affinePrefix A b n a)) t)
      (deriv (deriv (affineLimit A b a)) t) ≤ F * (s : ℝ) ^ n / (1 - s) := by
  simpa only [(hasDerivAt_deriv_affinePrefix A b db ddb hb hdb n a t).deriv,
    (hasDerivAt_deriv_affineLimit A b db ddb s hA hs hb hdb B D F hB hD hF a t).deriv] using
      affinePrefix_error A ddb s hA hs a t F (hF t) n

/-- The actual infinite address inherits a finite norm budget. -/
theorem affineLimit_norm_le [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b : I → ℝ → E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1) (a : ℕ → I) (t B : ℝ)
    (hB : ∀ i, ‖b i t‖ ≤ B) : ‖affineLimit A b a t‖ ≤ B / (1 - s) := by
  simpa only [affinePrefix, addressPrefix, dist_zero_left, pow_zero, mul_one] using
    affinePrefix_error A b s hA hs a t B hB 0

/-- A genuine infinite-address motion curve, carrying its actual first and
second derivatives. The linear generators stay fixed while translations move. -/
noncomputable def infiniteAffineMotion [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b : I → MotionCurve E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1)
    (B : ℝ → ℝ) (D F : ℝ) (hB : ∀ t i, ‖(b i).position t‖ ≤ B t)
    (hD : ∀ t i, ‖(b i).velocity t‖ ≤ D) (hF : ∀ t i, ‖(b i).acceleration t‖ ≤ F)
    (a : ℕ → I) : MotionCurve E where
  position := affineLimit A (fun i => (b i).position) a
  velocity := affineLimit A (fun i => (b i).velocity) a
  acceleration := affineLimit A (fun i => (b i).acceleration) a
  hasVelocity t := hasDerivAt_affineLimit A _ _ s hA hs
    (fun i u => (b i).hasVelocity u) B D hB hD a t
  hasAcceleration t := hasDerivAt_affineLimit A _ _ s hA hs
    (fun i u => (b i).hasAcceleration u) (fun _ => D) F hD hF a t

/-- The infinite geometry has position, speed and acceleration budgets that
do not depend on address depth. These are bounds on the certified actual jets. -/
theorem infiniteAffineMotion_bounds [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b : I → MotionCurve E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1)
    (B : ℝ → ℝ) (D F : ℝ) (hB : ∀ t i, ‖(b i).position t‖ ≤ B t)
    (hD : ∀ t i, ‖(b i).velocity t‖ ≤ D) (hF : ∀ t i, ‖(b i).acceleration t‖ ≤ F)
    (a : ℕ → I) (t : ℝ) :
    let motion := infiniteAffineMotion A b s hA hs B D F hB hD hF a
    ‖motion.position t‖ ≤ B t / (1 - s) ∧
      ‖motion.velocity t‖ ≤ D / (1 - s) ∧
      ‖motion.acceleration t‖ ≤ F / (1 - s) := by
  exact ⟨affineLimit_norm_le A (fun i => (b i).position) s hA hs a t (B t) (hB t),
    affineLimit_norm_le A (fun i => (b i).velocity) s hA hs a t D (hD t),
    affineLimit_norm_le A (fun i => (b i).acceleration) s hA hs a t F (hF t)⟩

/-- The constructed infinite motion is a point of the actual recursive limit
set at each time. This connects the derivative theorem to the existing geometry. -/
theorem affineLimit_mem_recursiveLimitSet [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b : I → ℝ → E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1) (a : ℕ → I) (t B : ℝ)
    (hB : ∀ i, ‖b i t‖ ≤ B) :
    affineLimit A b a t ∈ recursiveLimitSet (fun i x => A i x + b i t) 0 := by
  exact ⟨a, tendsto_affinePrefix A b s hA hs a t B hB⟩

/-- A different fixed seed converges to exactly the same constructed infinite
motion. The zero seed is a finite-prefix convention, not a restriction on the limit. -/
theorem tendsto_affinePrefix_from_seed [CompleteSpace E]
    (A : I → E →L[ℝ] E) (b : I → ℝ → E) (s : ℝ≥0)
    (hA : ∀ i, ‖A i‖ ≤ s) (hs : s < 1) (a : ℕ → I) (t B : ℝ)
    (hB : ∀ i, ‖b i t‖ ≤ B) (seed : E) :
    Tendsto (fun n => addressPrefix (fun i x => A i x + b i t) n a seed)
      atTop (𝓝 (affineLimit A b a t)) := by
  exact (tendsto_affinePrefix A b s hA hs a t B hB).congr_dist
    (tendsto_addressPrefix_dist_zero (fun i x => A i x + b i t) s
      (fun i => affine_generator_lipschitz (A i) s (hA i) (b i t)) hs a 0 seed)

end FractalSync.RecursiveMotionLimit
