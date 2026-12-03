import FractalSync.PseudoKleinianWindow
import FractalSync.RecursiveClearance
import Mathlib.Analysis.Convex.PathConnected
import Mathlib.Analysis.Normed.Affine.AddTorsor

/-!
# Passage persistence for finite unions of implicit layers

Local parameter and spatial Lipschitz bounds turn signed-field residuals into
zero-free balls. Finite sample coverage then certifies an entire swept camera
envelope, including the camera radius and points between samples. The affine
edge certificate uses a half-edge allowance at both endpoints and produces an
actual path in the space of collision-free camera centers.

The obstacles are the union of the component zero sets. No component is assumed
to be a signed distance field. The bounds are explicit hypotheses on specified
domains; this module does not provide numerical constants for a fractal preset.
-/

namespace FractalSync.PseudoKleinianPassage

open Set Metric FractalSync.RecursiveArchitecture
open scoped NNReal unitInterval

variable {P X ι : Type*} [PseudoMetricSpace P] [PseudoMetricSpace X]

/-- Separate uniform Lipschitz bounds on the stated parameter and spatial domains. -/
structure LayerLipschitzOn (F : P → X → ℝ) (params : Set P) (space : Set X)
    (parameterGain spatialGain : ℝ≥0) : Prop where
  parameter : ∀ x ∈ space, LipschitzOnWith parameterGain (fun θ => F θ x) params
  spatial : ∀ θ ∈ params, LipschitzOnWith spatialGain (F θ) space

/-- The actual obstacle surfaces, expressed as a finite union of signed-field zero sets. -/
def zeroUnion (F : ι → P → X → ℝ) (layers : Finset ι) (θ : P) : Set X :=
  {x | ∃ i ∈ layers, F i θ x = 0}

/-- Centers whose entire closed camera ball avoids the specified obstacle set. -/
def cameraFree (walls : Set X) (radius : ℝ) : Set X :=
  {x | Disjoint (closedBall x radius) walls}

/-- Combined parameter and spatial variation, derived from the two local bounds. -/
theorem field_change_bound {F : P → X → ℝ} {params : Set P} {space : Set X}
    {Lp Lx : ℝ≥0} (hF : LayerLipschitzOn F params space Lp Lx)
    {θ₀ θ : P} {x₀ x : X} (hθ₀ : θ₀ ∈ params) (hθ : θ ∈ params)
    (hx₀ : x₀ ∈ space) (hx : x ∈ space) :
    |F θ x - F θ₀ x₀| ≤ (Lp : ℝ) * dist θ θ₀ + (Lx : ℝ) * dist x x₀ := by
  simpa only [Real.dist_eq, add_comm] using
    (dist_triangle (F θ x) (F θ x₀) (F θ₀ x₀)).trans
      (add_le_add ((hF.spatial θ hθ).dist_le_mul x hx x₀ hx₀)
        ((hF.parameter x₀ hx₀).dist_le_mul θ hθ θ₀ hθ₀))

/-- A strict residual budget excludes every component zero, without an SDF assumption. -/
theorem not_mem_zeroUnion_of_margin
    {F : ι → P → X → ℝ} {layers : Finset ι} {params : Set P} {space : Set X}
    {Lp Lx : ι → ℝ≥0}
    (hF : ∀ i ∈ layers, LayerLipschitzOn (F i) params space (Lp i) (Lx i))
    {θ₀ θ : P} {x₀ x : X} {delta radius : ℝ}
    (hθ₀ : θ₀ ∈ params) (hθ : θ ∈ params) (hx₀ : x₀ ∈ space) (hx : x ∈ space)
    (hparam : dist θ θ₀ ≤ delta) (hspace : dist x x₀ ≤ radius)
    (hmargin : ∀ i ∈ layers,
      (Lp i : ℝ) * delta + (Lx i : ℝ) * radius < |F i θ₀ x₀|) :
    x ∉ zeroUnion F layers θ := by
  rintro ⟨i, hi, hzero⟩
  have hbound := (field_change_bound (hF i hi) hθ₀ hθ hx₀ hx).trans
    (add_le_add (mul_le_mul_of_nonneg_left hparam (Lp i).coe_nonneg)
      (mul_le_mul_of_nonneg_left hspace (Lx i).coe_nonneg))
  exact (hmargin i hi).not_ge (by simpa only [hzero, zero_sub, abs_neg] using hbound)

/-- The complete closed ball remains free for every allowed nearby parameter. -/
theorem closedBall_disjoint_of_margin
    {F : ι → P → X → ℝ} {layers : Finset ι} {params : Set P} {space : Set X}
    {Lp Lx : ι → ℝ≥0}
    (hF : ∀ i ∈ layers, LayerLipschitzOn (F i) params space (Lp i) (Lx i))
    {θ₀ θ : P} {x₀ : X} {delta radius : ℝ}
    (hθ₀ : θ₀ ∈ params) (hθ : θ ∈ params) (hx₀ : x₀ ∈ space)
    (hparam : dist θ θ₀ ≤ delta) (hball : closedBall x₀ radius ⊆ space)
    (hmargin : ∀ i ∈ layers,
      (Lp i : ℝ) * delta + (Lx i : ℝ) * radius < |F i θ₀ x₀|) :
    Disjoint (closedBall x₀ radius) (zeroUnion F layers θ) := by
  exact Set.disjoint_left.mpr fun _ hx =>
    not_mem_zeroUnion_of_margin hF hθ₀ hθ hx₀ (hball hx) hparam hx hmargin

/-- A finite cover certifies all points in the swept envelope, with the camera radius
added to the sample-cover radius. Bounds hold on each enlarged sample ball. -/
theorem sweptEnvelope_disjoint_of_sample_cover {J : Type*}
    {F : ι → P → X → ℝ} {layers : Finset ι} {params : Set P} {space : Set X}
    {Lp Lx : ι → ℝ≥0}
    (hF : ∀ i ∈ layers, LayerLipschitzOn (F i) params space (Lp i) (Lx i))
    {θ₀ θ : P} {delta cameraRadius : ℝ}
    (hθ₀ : θ₀ ∈ params) (hθ : θ ∈ params) (hparam : dist θ θ₀ ≤ delta)
    (camera : J → X) (samples : Finset X) (coverRadius : X → ℝ)
    (hsamples : ∀ s ∈ samples, s ∈ space)
    (hcover : ∀ t, ∃ s ∈ samples, dist (camera t) s ≤ coverRadius s)
    (hballs : ∀ s ∈ samples, closedBall s (cameraRadius + coverRadius s) ⊆ space)
    (hmargin : ∀ s ∈ samples, ∀ i ∈ layers,
      (Lp i : ℝ) * delta + (Lx i : ℝ) * (cameraRadius + coverRadius s) < |F i θ₀ s|) :
    Disjoint (sweptEnvelope camera (fun _ => cameraRadius)) (zeroUnion F layers θ) := by
  apply Set.disjoint_left.mpr
  intro x hx
  obtain ⟨t, ht⟩ := mem_iUnion.mp hx
  obtain ⟨s, hs, hnear⟩ := hcover t
  exact Set.disjoint_left.mp
    (closedBall_disjoint_of_margin hF hθ₀ hθ (hsamples s hs) hparam
      (hballs s hs) (hmargin s hs))
    (displaced_ball_enclosure s (camera t) x (coverRadius s) cameraRadius hnear ht)

/-- The supplied continuous path witnesses connectivity in the space of camera centers
whose whole closed radius ball is free, throughout the parameter budget. -/
theorem joinedIn_cameraFree_of_sample_cover
    {F : ι → P → X → ℝ} {layers : Finset ι} {params : Set P} {space : Set X}
    {Lp Lx : ι → ℝ≥0}
    (hF : ∀ i ∈ layers, LayerLipschitzOn (F i) params space (Lp i) (Lx i))
    {θ₀ θ : P} {delta cameraRadius : ℝ}
    (hθ₀ : θ₀ ∈ params) (hθ : θ ∈ params) (hparam : dist θ θ₀ ≤ delta)
    {a b : X} (path : Path a b) (samples : Finset X) (coverRadius : X → ℝ)
    (hsamples : ∀ s ∈ samples, s ∈ space)
    (hcover : ∀ t, ∃ s ∈ samples, dist (path t) s ≤ coverRadius s)
    (hballs : ∀ s ∈ samples, closedBall s (cameraRadius + coverRadius s) ⊆ space)
    (hmargin : ∀ s ∈ samples, ∀ i ∈ layers,
      (Lp i : ℝ) * delta + (Lx i : ℝ) * (cameraRadius + coverRadius s) < |F i θ₀ s|) :
    JoinedIn (cameraFree (zeroUnion F layers θ) cameraRadius) a b := by
  refine ⟨path, fun t => ?_⟩
  exact (sweptEnvelope_disjoint_of_sample_cover hF hθ₀ hθ hparam path samples
    coverRadius hsamples hcover hballs hmargin).mono_left
      (fun _ hx => mem_iUnion.mpr ⟨t, hx⟩)

section AffineEdge

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Every point of an affine edge is within half its length of an endpoint. -/
theorem lineMap_half_cover (a b : E) (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) :
    dist (AffineMap.lineMap a b t) a ≤ dist a b / 2 ∨
      dist (AffineMap.lineMap a b t) b ≤ dist a b / 2 := by
  by_cases hhalf : t ≤ 1 / 2
  case neg =>
    right
    rw [dist_lineMap_right, Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr ht.2)]
    nlinarith [dist_nonneg (x := a) (y := b)]
  case pos =>
    left
    rw [dist_lineMap_left, Real.norm_eq_abs, abs_of_nonneg ht.1]
    nlinarith [dist_nonneg (x := a) (y := b)]

/-- Endpoint residuals exceeding the parameter budget plus the camera radius and
half-edge spatial budget certify a continuous traversable edge at every parameter
in the stated neighborhood. Degenerate edges are included. -/
theorem affine_edge_passage
    {F : ι → P → E → ℝ} {layers : Finset ι} {params : Set P} {space : Set E}
    {Lp Lx : ι → ℝ≥0}
    (hF : ∀ i ∈ layers, LayerLipschitzOn (F i) params space (Lp i) (Lx i))
    {θ₀ θ : P} {delta cameraRadius : ℝ} {a b : E}
    (hθ₀ : θ₀ ∈ params) (hθ : θ ∈ params) (hparam : dist θ θ₀ ≤ delta)
    (hR : 0 ≤ cameraRadius)
    (hballA : closedBall a (cameraRadius + dist a b / 2) ⊆ space)
    (hballB : closedBall b (cameraRadius + dist a b / 2) ⊆ space)
    (hmarginA : ∀ i ∈ layers,
      (Lp i : ℝ) * delta + (Lx i : ℝ) * (cameraRadius + dist a b / 2) < |F i θ₀ a|)
    (hmarginB : ∀ i ∈ layers,
      (Lp i : ℝ) * delta + (Lx i : ℝ) * (cameraRadius + dist a b / 2) < |F i θ₀ b|) :
    JoinedIn (cameraFree (zeroUnion F layers θ) cameraRadius) a b := by
  classical
  refine joinedIn_cameraFree_of_sample_cover hF hθ₀ hθ hparam
    (Path.segment a b) {a, b} (fun _ => dist a b / 2) ?_ ?_ ?_ ?_
  case refine_2 =>
    exact fun t => (lineMap_half_cover a b t t.property).elim
      (fun h => ⟨a, Finset.mem_insert_self a {b}, h⟩)
      (fun h => ⟨b, Finset.mem_insert_of_mem (Finset.mem_singleton_self b), h⟩)
  case refine_3 => simpa using And.intro hballA hballB
  case refine_4 => simpa using And.intro hmarginA hmarginB
  case refine_1 =>
    simpa using And.intro
      (hballA (mem_closedBall_self (add_nonneg hR (div_nonneg dist_nonneg zero_le_two))))
      (hballB (mem_closedBall_self (add_nonneg hR (div_nonneg dist_nonneg zero_le_two))))

end AffineEdge

omit [PseudoMetricSpace P] [PseudoMetricSpace X] in
/-- The finite-depth window already used by the shell construction has exactly
the obstacle set certified above, with one signed component for each depth. -/
theorem window_zeroSet_eq_zeroUnion (T : P → X → X)
    (scale terminal seed : P → X → ℝ) (θ : P) (n w : ℕ) :
    {x | PseudoKleinianWindow.windowField (T θ) (scale θ) (terminal θ) (seed θ) n w x = 0} =
      zeroUnion (fun i θ x => PseudoKleinianShell.terminalShell
        (T θ) (scale θ) (terminal θ) (seed θ) (n + i) x) (Finset.range (w + 1)) θ := by
  ext x
  simp only [zeroUnion, mem_setOf_eq, PseudoKleinianWindow.windowField_eq_zero_iff,
    Finset.mem_range, Nat.lt_succ_iff]

end FractalSync.PseudoKleinianPassage
