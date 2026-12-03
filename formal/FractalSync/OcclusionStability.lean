import FractalSync.RecursiveRendering

/-!
# A depth-ordering certificate and an occlusion obstruction

Research for issue #283. This is an idealized one-ray renderer with two opaque,
fixed-color layers. The nearest depth selects the visible color; a tie selects
the first layer. It isolates the mathematical discontinuity of depth selection,
not a production rasterizer, shading model or antialiasing implementation.

The counterexample moves each labeled layer by an arbitrarily small amount,
keeps every depth at least one, and keeps the uncolored world geometry and its
projected set exactly unchanged. Nevertheless the visible value changes by one.
Coordinate products use their standard maximum metric; in the axial witnesses
the label-matched distance is exactly the absolute depth displacement.
-/

namespace FractalSync.OcclusionStability

open Set Metric Filter FractalSync.RecursiveFlight
open scoped Topology

/-- Deterministic nearest-depth color, with the first layer winning a tie. -/
noncomputable def nearestColor {Color : Type*} (firstDepth secondDepth : ℝ)
    (firstColor secondColor : Color) : Color :=
  if firstDepth ≤ secondDepth then firstColor else secondColor

/-- Three-dimensional camera coordinates: two transverse coordinates and depth. -/
abbrev World := (ℝ × ℝ) × ℝ

def axisPoint (depth : ℝ) : World := ((0, 0), depth)

def labeledPositions (firstDepth secondDepth : ℝ) : World × World :=
  (axisPoint firstDepth, axisPoint secondDepth)

def geometry (firstDepth secondDepth : ℝ) : Set World :=
  {axisPoint firstDepth, axisPoint secondDepth}

noncomputable def project (p : World) : ℝ × ℝ := pinhole 1 p.1 p.2

/-- The first fixed material is black and the second is white. Their colors
remain attached to the same layer identities throughout the counterexample. -/
noncomputable def imageValue (firstDepth secondDepth : ℝ) : ℝ :=
  nearestColor firstDepth secondDepth 0 1

/-- Swapping two positive depths changes visible color while preserving both
the uncolored geometry and the projected point set. The label-matched geometric
displacement is exactly the depth separation, which can be arbitrarily small. -/
theorem swap_depth_family (separation : ℝ) (hs : 0 < separation) :
    (∀ p ∈ geometry 1 (1 + separation) ∪ geometry (1 + separation) 1, 1 ≤ p.2) ∧
    dist (labeledPositions 1 (1 + separation))
      (labeledPositions (1 + separation) 1) = separation ∧
    geometry 1 (1 + separation) = geometry (1 + separation) 1 ∧
    project '' geometry 1 (1 + separation) = {(0, 0)} ∧
    dist (imageValue 1 (1 + separation)) (imageValue (1 + separation) 1) = 1 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro p ((rfl | rfl) | (rfl | rfl))
    all_goals simp [axisPoint, hs.le]
  · simp [labeledPositions, axisPoint, Prod.dist_eq, abs_of_pos hs, hs.le]
  · exact Set.pair_comm _ _
  · simp [project, geometry, axisPoint, pinhole, Set.image_pair]
  · simp only [imageValue, nearestColor, if_pos (by linarith : (1 : ℝ) ≤ 1 + separation),
      if_neg (by linarith : ¬1 + separation ≤ (1 : ℝ))]
    norm_num

/-- Unequal per-layer depth error allowances consume their sum from the depth
separation. The nearer identity is preserved when a strict margin remains. -/
theorem depth_order_stable (first second approxFirst approxSecond errorFirst errorSecond : ℝ)
    (hfirst : |approxFirst - first| ≤ errorFirst)
    (hsecond : |approxSecond - second| ≤ errorSecond)
    (hgap : errorFirst + errorSecond < second - first) : approxFirst < approxSecond := by
  linarith [(abs_le.mp hfirst).2, (abs_le.mp hsecond).1]

/-- A depth gap larger than twice a uniform depth error preserves the actual
selected color. Colors remain attached to their corresponding layer identities. -/
theorem nearestColor_stable {Color : Type*} (first second approxFirst approxSecond error : ℝ)
    (firstColor secondColor : Color) (hfirst : |approxFirst - first| ≤ error)
    (hsecond : |approxSecond - second| ≤ error) (hgap : 2 * error < |first - second|) :
    nearestColor approxFirst approxSecond firstColor secondColor =
      nearestColor first second firstColor secondColor := by
  by_cases horder : first ≤ second
  · have hnew := depth_order_stable first second approxFirst approxSecond error error
      hfirst hsecond (by simpa only [abs_of_nonpos (sub_nonpos.mpr horder), neg_sub, two_mul]
        using hgap)
    simp only [nearestColor, if_pos horder, if_pos hnew.le]
  · have hnew := depth_order_stable second first approxSecond approxFirst error error
      hsecond hfirst (by simpa only [abs_of_pos (sub_pos.mpr (lt_of_not_ge horder)), two_mul]
        using hgap)
    simp only [nearestColor, if_neg horder, if_neg (not_le_of_gt hnew)]

/-- Even the stronger label-matched geometric distance admits no uniform color
modulus tending to zero, unless further visibility conditions are imposed.
Every scene quantified here lies beyond depth one and has no depth tie. -/
theorem no_vanishing_label_modulus (modulus : ℝ → ℝ)
    (hlimit : Tendsto modulus (𝓝[>] (0 : ℝ)) (𝓝 0)) :
    ¬ ∀ a b c d : ℝ, 1 ≤ a → 1 ≤ b → 1 ≤ c → 1 ≤ d → a ≠ b → c ≠ d →
      dist (imageValue a b) (imageValue c d) ≤
        modulus (dist (labeledPositions a b) (labeledPositions c d)) := by
  intro hbound
  have hbad : ∀ separation : ℝ, 0 < separation → 1 ≤ modulus separation := by
    intro separation hs
    have hfamily := swap_depth_family separation hs
    simpa only [hfamily.2.1, hfamily.2.2.2.2] using
      hbound 1 (1 + separation) (1 + separation) 1 le_rfl
        (by linarith) (by linarith) le_rfl (by linarith) (by linarith)
  have hpositive : ∀ᶠ separation in 𝓝[>] (0 : ℝ), 0 < separation := self_mem_nhdsWithin
  have hcontradiction : (1 : ℝ) ≤ 0 :=
    ge_of_tendsto hlimit (hpositive.mono (fun separation hs => hbad separation hs))
  norm_num at hcontradiction

/-- A projected Hausdorff tolerance alone cannot control this ray's color at
all: the two projected sets can be exactly equal while the selected fixed
material changes. Even continuity of `modulus` is unnecessary for this obstruction. -/
theorem no_projected_hausdorff_color_modulus (modulus : ℝ → ℝ) (hzero : modulus 0 = 0) :
    ¬ ∀ a b c d : ℝ, 1 ≤ a → 1 ≤ b → 1 ≤ c → 1 ≤ d → a ≠ b → c ≠ d →
      dist (imageValue a b) (imageValue c d) ≤
        modulus (hausdorffDist (project '' geometry a b) (project '' geometry c d)) := by
  intro hbound
  have hfamily := swap_depth_family 1 (by norm_num)
  have hbad := hbound 1 (1 + 1) (1 + 1) 1 le_rfl (by norm_num) (by norm_num)
    le_rfl (by norm_num) (by norm_num)
  simp only [hfamily.2.2.1, hausdorffDist_self_zero, hzero, hfamily.2.2.2.2,
    not_le.mpr (by norm_num : (0 : ℝ) < 1)] at hbad

end FractalSync.OcclusionStability
