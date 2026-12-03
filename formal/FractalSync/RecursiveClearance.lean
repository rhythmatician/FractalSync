import Mathlib.Topology.MetricSpace.Lipschitz
import Mathlib.Tactic.Linarith

/-!
# Whole-subtree and continuous-time clearance

Exploratory contracts for issue #283. These are statements about exact metric
geometry, independent of a renderer, distance-estimator implementation, or GPU.
A closed-ball enclosure can certify every recursive descendant without visiting
it. Temporal certificates include both camera and architecture motion.
-/

namespace FractalSync.RecursiveArchitecture

open Set Metric
open scoped NNReal

variable {E I : Type*} [PseudoMetricSpace E]

/-- A center-radius certificate gives a lower bound on every enclosed point's
distance to the camera. The radius may already include primitive thickness. -/
theorem enclosed_point_clearance (c x q : E) (r R margin : ℝ)
    (hx : dist x c ≤ r) (hsep : r + R + margin ≤ dist c q) :
    R + margin ≤ dist x q := by
  linarith [dist_triangle_left c q x]

omit [PseudoMetricSpace E] in
/-- Any common invariant container contains every finite recursive descendant.
The word is evaluated from its leaf toward its root. -/
theorem foldr_mem_of_mapsTo (T : I → E → E) (B : Set E)
    (hT : ∀ i, MapsTo (T i) B B) (word : List I) (x : E) (hx : x ∈ B) :
    word.foldr (fun i y => T i y) x ∈ B := by
  exact List.rec hx (fun i _ ih => hT i ih) word

/-- A Lipschitz gain and the image of the center suffice to verify an entire
child enclosure; neither sampled surfaces nor descendant enumeration occur. -/
theorem mapsTo_closedBall_of_center_budget (T : E → E) (s : ℝ≥0)
    (c : E) (r : ℝ) (hT : LipschitzWith s T)
    (hbudget : (s : ℝ) * r + dist (T c) c ≤ r) :
    MapsTo T (closedBall c r) (closedBall c r) := by
  exact fun x hx => (dist_triangle (T x) (T c) c).trans
    ((add_le_add_right (hT.dist_le_mul_of_le hx) _).trans hbudget)

/-- One center-radius invariant certifies every finite recursive word, with
branch-dependent gains allowed. A primitive's seed must include its thickness. -/
theorem recursive_closedBall_enclosure (T : I → E → E) (s : I → ℝ≥0)
    (c : E) (r : ℝ) (hT : ∀ i, LipschitzWith (s i) (T i))
    (hbudget : ∀ i, (s i : ℝ) * r + dist (T i c) c ≤ r)
    (word : List I) (x : E) (hx : x ∈ closedBall c r) :
    word.foldr (fun i y => T i y) x ∈ closedBall c r := by
  exact foldr_mem_of_mapsTo T (closedBall c r)
    (fun i => mapsTo_closedBall_of_center_budget (T i) (s i) c r (hT i) (hbudget i))
    word x hx

/-- The same finite certificate covers the closure of all recursive seed
images, hence also any infinite-address limit that belongs to this closure. -/
theorem recursive_closure_enclosure (T : I → E → E) (s : I → ℝ≥0)
    (c : E) (r : ℝ) (seed : Set E) (hseed : seed ⊆ closedBall c r)
    (hT : ∀ i, LipschitzWith (s i) (T i))
    (hbudget : ∀ i, (s i : ℝ) * r + dist (T i c) c ≤ r) :
    closure (⋃ word : List I, (fun x => word.foldr (fun i y => T i y) x) '' seed) ⊆
      closedBall c r := by
  apply isClosed_closedBall.closure_subset_iff.mpr
  exact iUnion_subset fun word => image_subset_iff.mpr fun x hx =>
    recursive_closedBall_enclosure T s c r hT hbudget word x (hseed hx)

/-- Hereditary clearance: testing a root enclosure once certifies all words.
This is a sufficient geometric certificate, not a test of exact navigability. -/
theorem recursive_clearance (T : I → E → E) (s : I → ℝ≥0)
    (c q : E) (r R margin : ℝ) (hT : ∀ i, LipschitzWith (s i) (T i))
    (hbudget : ∀ i, (s i : ℝ) * r + dist (T i c) c ≤ r)
    (hsep : r + R + margin ≤ dist c q)
    (word : List I) (x : E) (hx : x ∈ closedBall c r) :
    R + margin ≤ dist (word.foldr (fun i y => T i y) x) q := by
  exact enclosed_point_clearance c _ q r R margin
    (recursive_closedBall_enclosure T s c r hT hbudget word x hx) hsep

/-- Closed camera balls over an arbitrary set of planned times. Indexing by a
subtype restricts the horizon without requiring future audio. -/
def sweptEnvelope {J : Type*} (camera : J → E) (radius : J → ℝ) : Set E :=
  ⋃ t, closedBall (camera t) (radius t)

/-- A planned camera displacement bound encloses its entire swept envelope,
including its collision radius, in one conservative ball. -/
theorem sweptEnvelope_subset_closedBall {J : Type*} (camera : J → E)
    (radius : J → ℝ) (q : E) (L R : ℝ)
    (hcamera : ∀ t, dist (camera t) q ≤ L) (hradius : ∀ t, radius t ≤ R) :
    sweptEnvelope camera radius ⊆ closedBall q (R + L) := by
  exact iUnion_subset fun t x hx => (dist_triangle x (camera t) q).trans
    (add_le_add (hx.trans (hradius t)) (hcamera t))

/-- Positive margin excludes even contact with the closed swept envelope. -/
theorem disjoint_sweptEnvelope_of_clearance {J : Type*} (B : Set E)
    (camera : J → E) (radius : J → ℝ) (margin : ℝ) (hm : 0 < margin)
    (hclear : ∀ x ∈ B, ∀ t, radius t + margin ≤ dist x (camera t)) :
    Disjoint B (sweptEnvelope camera radius) := by
  refine Set.disjoint_left.mpr ?_
  intro x hx henv
  obtain ⟨t, ht⟩ := mem_iUnion.mp henv
  linarith [hclear x hx t, show dist x (camera t) ≤ radius t from ht]

/-- An arbitrary deformation with a certified displacement budget only needs
that budget added to the old enclosure radius. -/
theorem displaced_ball_enclosure (c x x' : E) (r displacement : ℝ)
    (hx : dist x c ≤ r) (hmove : dist x' x ≤ displacement) :
    dist x' c ≤ displacement + r := by
  exact (dist_triangle x' x c).trans (add_le_add hmove hx)

/-- A sampled separation with a relative-speed buffer certifies every nearby
time, including between integration samples. `r` and `R` are bounds valid
throughout that interval, not merely the radii measured at the sample. -/
theorem temporal_center_clearance (center camera : ℝ → E) (Vc Vq : ℝ≥0)
    (hc : LipschitzWith Vc center) (hq : LipschitzWith Vq camera)
    (s t r R margin timeRadius : ℝ) (hnear : dist s t ≤ timeRadius)
    (hsample : r + R + margin + ((Vc : ℝ) + Vq) * timeRadius ≤
      dist (center s) (camera s)) :
    r + R + margin ≤ dist (center t) (camera t) := by
  linarith [hc.dist_le_mul_of_le hnear, hq.dist_le_mul_of_le hnear,
    dist_triangle4_right (center s) (camera s) (center t) (camera t)]

/-- Endpoint checks with a half-cell relative-speed allowance certify the
whole time cell. Radius bounds must cover the whole cell. -/
theorem temporal_point_clearance_of_endpoints (center camera : ℝ → E)
    (Vc Vq : ℝ≥0) (hc : LipschitzWith Vc center) (hq : LipschitzWith Vq camera)
    (a b t r R margin : ℝ) (ht : t ∈ Icc a b)
    (ha : r + R + margin + ((Vc : ℝ) + Vq) * ((b - a) / 2) ≤
      dist (center a) (camera a))
    (hb : r + R + margin + ((Vc : ℝ) + Vq) * ((b - a) / 2) ≤
      dist (center b) (camera b))
    (x : E) (hx : dist x (center t) ≤ r) : R + margin ≤ dist x (camera t) := by
  apply enclosed_point_clearance (center t) x (camera t) r R margin hx
  by_cases hmid : t ≤ (a + b) / 2
  case neg =>
    apply temporal_center_clearance center camera Vc Vq hc hq b t r R margin
      ((b - a) / 2) ?_ hb
    rw [Real.dist_eq, abs_of_nonneg (sub_nonneg.mpr ht.2)]
    linarith
  case pos =>
    apply temporal_center_clearance center camera Vc Vq hc hq a t r R margin
      ((b - a) / 2) ?_ ha
    rw [Real.dist_eq, abs_of_nonpos (sub_nonpos.mpr ht.1)]
    linarith

end FractalSync.RecursiveArchitecture
