import Mathlib.Topology.MetricSpace.HausdorffDistance
import Mathlib.Topology.MetricSpace.Pseudo.Constructions
import Mathlib.Data.Real.Archimedean
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Data.Finset.Prod
import Mathlib.Tactic.Choose
import Mathlib.Tactic.Linarith

/-!
# Finite projected-set complexity: covering and packing

Research for issue #283. The screen grid uses the product maximum metric on
`ℝ × ℝ`: an error bound controls both pixel coordinates separately. It is not
the Euclidean norm. Representatives are points of the actual projected set,
which supplies the reverse Hausdorff match even when many cells are empty.

The occupied-cell construction is a mathematical existence certificate. It
does not provide inexpensive discovery of occupied cells, visibility resolution,
geometry traversal, color filtering, or an implementation's floating-point
floor operation. It measures geometric projected-set complexity only.
-/

namespace FractalSync.ScreenCovering

open Set Metric
open scoped NNReal

variable {Point Cell : Type*} [MetricSpace Point]

/-- Pairwise separation larger than twice the cover tolerance prevents two
samples from sharing a representative. Every finite cover therefore needs at
least as many representatives as there are separated samples. -/
theorem packing_card_le_cover_card (samples representatives : Finset Point) (error : ℝ)
    (hseparated : ∀ x ∈ samples, ∀ y ∈ samples, x ≠ y → 2 * error < dist x y)
    (hcover : ∀ x ∈ samples, ∃ y ∈ representatives, dist x y ≤ error) :
    samples.card ≤ representatives.card := by
  classical
  choose representative hmem hdist using
    (fun x : {x // x ∈ samples} => hcover x.val x.property)
  apply Finset.card_le_card_of_injective
    (f := fun x : {x // x ∈ samples} =>
      (⟨representative x, hmem x⟩ : {x // x ∈ representatives}))
  intro x y hxy
  apply Subtype.ext
  by_contra hne
  have hreps : representative x = representative y := congrArg Subtype.val hxy
  have htri := (dist_triangle (x : Point) (representative x) (y : Point)).trans
    (add_le_add (hdist x) (by simpa only [hreps, dist_comm] using hdist y))
  linarith [hseparated x.val x.property y.val y.property hne]

/-- A finite partition into small-diameter cells admits a finite internal
cover. Empty cells contribute no representatives and the empty set is covered
without an inhabitance assumption. Selecting the witnesses is noncomputable. -/
theorem exists_internal_cover_of_cells (A : Set Point) (cells : Finset Cell)
    (cell : Point → Cell) (error : ℝ)
    (hcell : ∀ x ∈ A, cell x ∈ cells)
    (hdiameter : ∀ x ∈ A, ∀ y ∈ A, cell x = cell y → dist x y ≤ error) :
    ∃ representatives : Finset Point,
      (↑representatives : Set Point) ⊆ A ∧ representatives.card ≤ cells.card ∧
      ∀ x ∈ A, ∃ y ∈ representatives, dist x y ≤ error := by
  classical
  let occupied := cells.filter (fun i => ∃ x ∈ A, cell x = i)
  have hwitness : ∀ i : {i // i ∈ occupied}, ∃ x ∈ A, cell x = i.val :=
    fun i => (Finset.mem_filter.mp i.property).2
  choose representative hmem hindex using hwitness
  refine ⟨occupied.attach.image representative, ?_, ?_, ?_⟩
  · rintro x hx
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp hx
    exact hmem i
  · exact Finset.card_image_le.trans
      ((Finset.card_attach (s := occupied)).le.trans
        (Finset.card_le_card (Finset.filter_subset _ _)))
  · intro x hx
    have hcx : cell x ∈ occupied := Finset.mem_filter.mpr ⟨hcell x hx, x, hx, rfl⟩
    exact ⟨representative ⟨cell x, hcx⟩,
      Finset.mem_image.mpr ⟨⟨cell x, hcx⟩, Finset.mem_attach _ _, rfl⟩,
      hdiameter x hx _ (hmem ⟨cell x, hcx⟩) (hindex ⟨cell x, hcx⟩).symm⟩

/-- Internal representatives provide exact reverse matches; only the forward
cover needs a positive error budget. This also handles an empty source set. -/
theorem internal_cover_hausdorff (A : Set Point) (representatives : Finset Point)
    (error : ℝ) (he : 0 ≤ error) (hsubset : (↑representatives : Set Point) ⊆ A)
    (hcover : ∀ x ∈ A, ∃ y ∈ representatives, dist x y ≤ error) :
    hausdorffDist A (↑representatives : Set Point) ≤ error := by
  exact hausdorffDist_le_of_mem_dist he hcover
    (fun y hy => ⟨y, hsubset hy, by simpa only [dist_self] using he⟩)

/-- Closed screen rectangle, including both upper edges. -/
def screenBox (width height : ℝ) : Set (ℝ × ℝ) :=
  {p | p.1 ∈ Icc 0 width ∧ p.2 ∈ Icc 0 height}

/-- Half-open grid cells, with a separate cell at an exactly aligned upper edge. -/
noncomputable def screenCell (spacing : ℝ) (p : ℝ × ℝ) : ℕ × ℕ :=
  (⌊p.1 / spacing⌋₊, ⌊p.2 / spacing⌋₊)

/-- Finite rectangular grid containing every possible occupied cell. -/
noncomputable def screenCells (width height spacing : ℝ) : Finset (ℕ × ℕ) :=
  (Finset.range (⌊width / spacing⌋₊ + 1)).product
    (Finset.range (⌊height / spacing⌋₊ + 1))

theorem screenCells_card (width height spacing : ℝ) :
    (screenCells width height spacing).card =
      (⌊width / spacing⌋₊ + 1) * (⌊height / spacing⌋₊ + 1) := by
  simp [screenCells]

/-- Nonnegative coordinates with the same exact grid index differ by less
than one cell width, including an exactly aligned coordinate at the screen edge. -/
theorem same_floor_dist_lt (spacing x y : ℝ) (hs : 0 < spacing)
    (hx : 0 ≤ x) (hy : 0 ≤ y) (hcell : ⌊x / spacing⌋₊ = ⌊y / spacing⌋₊) :
    dist x y < spacing := by
  have hxb : (⌊x / spacing⌋₊ : ℝ) * spacing ≤ x ∧
      x < ((⌊x / spacing⌋₊ : ℝ) + 1) * spacing :=
    ⟨(le_div_iff₀ hs).mp (Nat.floor_le (div_nonneg hx hs.le)),
      (div_lt_iff₀ hs).mp (Nat.lt_floor_add_one (x / spacing))⟩
  have hyb : (⌊y / spacing⌋₊ : ℝ) * spacing ≤ y ∧
      y < ((⌊y / spacing⌋₊ : ℝ) + 1) * spacing :=
    ⟨(le_div_iff₀ hs).mp (Nat.floor_le (div_nonneg hy hs.le)),
      (div_lt_iff₀ hs).mp (Nat.lt_floor_add_one (y / spacing))⟩
  rw [hcell] at hxb
  exact abs_lt.mpr ⟨by nlinarith [hxb.1, hyb.2], by nlinarith [hyb.1, hxb.2]⟩

/-- Grid cells have diameter less than the spacing in the maximum screen
metric. The coordinate nonnegativity is supplied by the containing rectangle. -/
theorem same_screenCell_dist_lt (width height spacing : ℝ) (hs : 0 < spacing)
    (x y : ℝ × ℝ) (hx : x ∈ screenBox width height) (hy : y ∈ screenBox width height)
    (hcell : screenCell spacing x = screenCell spacing y) : dist x y < spacing := by
  exact max_lt (same_floor_dist_lt spacing x.1 y.1 hs hx.1.1 hy.1.1
    (congrArg Prod.fst hcell)) (same_floor_dist_lt spacing x.2 y.2 hs hx.2.1 hy.2.1
      (congrArg Prod.snd hcell))

/-- The finite index rectangle includes every cell touched by the closed
screen rectangle. No interior-only assumption is made at the upper edges. -/
theorem screenCell_mem (width height spacing : ℝ) (hs : 0 < spacing)
    (x : ℝ × ℝ) (hx : x ∈ screenBox width height) :
    screenCell spacing x ∈ screenCells width height spacing := by
  exact Finset.mem_product.mpr
    ⟨Finset.mem_range.mpr (Nat.lt_succ_of_le
      (Nat.floor_mono (div_le_div_of_nonneg_right hx.1.2 hs.le))),
      Finset.mem_range.mpr (Nat.lt_succ_of_le
        (Nat.floor_mono (div_le_div_of_nonneg_right hx.2.2 hs.le)))⟩

/-- Cells that actually meet the projected set. Determining this predicate is
not assumed to be computationally cheap or decidable by a renderer. -/
noncomputable def occupiedScreenCells (A : Set (ℝ × ℝ))
    (width height spacing : ℝ) : Finset (ℕ × ℕ) := by
  classical
  exact (screenCells width height spacing).filter
    (fun index => ∃ x ∈ A, screenCell spacing x = index)

theorem occupiedScreenCells_card_le (A : Set (ℝ × ℝ)) (width height spacing : ℝ) :
    (occupiedScreenCells A width height spacing).card ≤
      (⌊width / spacing⌋₊ + 1) * (⌊height / spacing⌋₊ + 1) := by
  classical
  exact (Finset.card_le_card (Finset.filter_subset _ _)).trans_eq
    (screenCells_card width height spacing)

/-- Every point of the projected set has an occupied finite cell. -/
theorem screenCell_mem_occupied (A : Set (ℝ × ℝ)) (width height spacing : ℝ)
    (hs : 0 < spacing) (hbox : A ⊆ screenBox width height) (x : ℝ × ℝ) (hx : x ∈ A) :
    screenCell spacing x ∈ occupiedScreenCells A width height spacing := by
  classical
  exact Finset.mem_filter.mpr ⟨screenCell_mem width height spacing hs x (hbox hx), x, hx, rfl⟩

/-- Every projected subset of a finite screen rectangle has an internal
geometric approximation with at most one representative per occupied cell.
The count depends on projected occupancy and tolerance, not recursive depth.
This is a set-existence theorem, not an algorithmic cost or image-error bound. -/
theorem exists_screen_cover (A : Set (ℝ × ℝ)) (width height : ℝ≥0)
    (error : ℝ) (he : 0 < error) (hbox : A ⊆ screenBox width height) :
    ∃ representatives : Finset (ℝ × ℝ),
      (↑representatives : Set (ℝ × ℝ)) ⊆ A ∧
      representatives.card ≤ (occupiedScreenCells A width height error).card ∧
      representatives.card ≤
        (⌊(width : ℝ) / error⌋₊ + 1) * (⌊(height : ℝ) / error⌋₊ + 1) ∧
      (∀ x ∈ A, ∃ y ∈ representatives, dist x y ≤ error) ∧
      hausdorffDist A (↑representatives : Set (ℝ × ℝ)) ≤ error := by
  obtain ⟨representatives, hsubset, hcard, hcover⟩ := exists_internal_cover_of_cells
    A (occupiedScreenCells A width height error) (screenCell error) error
    (fun x hx => screenCell_mem_occupied A width height error he hbox x hx)
    (fun x hx y hy hcell =>
      (same_screenCell_dist_lt width height error he x y (hbox hx) (hbox hy) hcell).le)
  exact ⟨representatives, hsubset, hcard,
    hcard.trans (occupiedScreenCells_card_le A width height error), hcover,
    internal_cover_hausdorff A representatives error he.le hsubset hcover⟩

/-- Separated projected samples give a lower bound, and occupied cells give
an upper bound, for one certified finite geometric representation of the view.
The lower bound applies to every cover by `packing_card_le_cover_card`. -/
theorem screen_cover_card_sandwich (A : Set (ℝ × ℝ)) (width height : ℝ≥0)
    (error : ℝ) (he : 0 < error) (hbox : A ⊆ screenBox width height)
    (samples : Finset (ℝ × ℝ)) (hsamples : (↑samples : Set (ℝ × ℝ)) ⊆ A)
    (hseparated : ∀ x ∈ samples, ∀ y ∈ samples, x ≠ y → 2 * error < dist x y) :
    ∃ representatives : Finset (ℝ × ℝ),
      (↑representatives : Set (ℝ × ℝ)) ⊆ A ∧
      samples.card ≤ representatives.card ∧
      representatives.card ≤ (occupiedScreenCells A width height error).card ∧
      hausdorffDist A (↑representatives : Set (ℝ × ℝ)) ≤ error := by
  obtain ⟨representatives, hsubset, hcard, _, hcover, hdist⟩ :=
    exists_screen_cover A width height error he hbox
  exact ⟨representatives, hsubset,
    packing_card_le_cover_card samples representatives error hseparated
      (fun x hx => hcover x (hsamples hx)), hcard, hdist⟩

end FractalSync.ScreenCovering
