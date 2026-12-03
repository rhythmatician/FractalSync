import Mathlib.Data.List.Basic
import Mathlib.Algebra.BigOperators.Group.List.Basic

/-!
# Render-budget-independent authoritative execution

Research contract for issue #283. An input tick advances a deterministic closed
loop; a presentation event may inspect its authority and arbitrarily update
renderer-owned state. Renderer state can contain adaptive quality, cache,
interpolation history and measured frame times. Authority must contain every
stateful policy, clock and random-generator dependency of future tick results.

Erasing presentation events preserves the complete ordered tick trajectory and
tick outputs, not merely a final position. The model does not prove that a real
implementation obeys this separation or meets an audio/CPU/GPU deadline.
-/

namespace FractalSync.RenderBudgetIndependence

variable {Input Request Authority Presentation Output : Type*}

/-- Inputs are canonical simulation/audio ticks; requests are presentation-only
events, including adaptive quality changes and cache updates. -/
inductive Event (Input Request : Type*) where
  | tick : Input → Event Input Request
  | present : Request → Event Input Request

/-- Ordered canonical inputs, with every presentation event erased. -/
def inputTrace : List (Event Input Request) → List Input
  | [] => []
  | .tick input :: events => input :: inputTrace events
  | .present _ :: events => inputTrace events

/-- Final authority plus the post-tick authority/output ledger. -/
def replay (tick : Authority → Input → Authority × Output) :
    List Input → Authority → Authority × List (Authority × Output)
  | [], authority => (authority, [])
  | input :: inputs, authority =>
    let next := tick authority input
    let rest := replay tick inputs next.1
    (rest.1, next :: rest.2)

/-- Result of a particular interleaving. The history is an observational proof
ledger, not a requirement to retain all past states during live execution. -/
structure Result (Authority Presentation Output : Type*) where
  authority : Authority
  presentation : Presentation
  history : List (Authority × Output)

/-- The renderer can read authority and its own state, but returns only new
presentation state. Tick outputs include actions, morphology, event timestamps,
or any other authoritative quantity a concrete system chooses to expose. -/
def run (tick : Authority → Input → Authority × Output)
    (render : Authority → Request → Presentation → Presentation) :
    List (Event Input Request) → Authority → Presentation →
      Result Authority Presentation Output
  | [], authority, presentation => ⟨authority, presentation, []⟩
  | .tick input :: events, authority, presentation =>
    let next := tick authority input
    let rest := run tick render events next.1 presentation
    { rest with history := next :: rest.history }
  | .present request :: events, authority, presentation =>
    run tick render events authority (render authority request presentation)

/-- An arbitrary adaptive renderer and arbitrary presentation interleaving
leave exactly the pure tick execution and its entire authoritative ledger. -/
theorem run_erasure (tick : Authority → Input → Authority × Output)
    (render : Authority → Request → Presentation → Presentation)
    (events : List (Event Input Request)) (authority : Authority)
    (presentation : Presentation) :
    ((run tick render events authority presentation).authority,
      (run tick render events authority presentation).history) =
        replay tick (inputTrace events) authority := by
  induction events generalizing authority presentation with
  | nil => rfl
  | cons event events ih =>
    cases event with
    | tick input =>
      simpa only [run, inputTrace, replay] using
        congrArg (fun result : Authority × List (Authority × Output) =>
          (result.1, tick authority input :: result.2))
          (ih (tick authority input).1 presentation)
    | present request => exact ih authority (render authority request presentation)

/-- Even entirely different renderer implementations, request types and
presentation histories have identical authority and tick outputs when their
ordered canonical input streams agree. -/
theorem run_noninterference {Request₂ Presentation₂ : Type*}
    (tick : Authority → Input → Authority × Output)
    (render₁ : Authority → Request → Presentation → Presentation)
    (render₂ : Authority → Request₂ → Presentation₂ → Presentation₂)
    (events₁ : List (Event Input Request)) (events₂ : List (Event Input Request₂))
    (authority : Authority) (presentation₁ : Presentation) (presentation₂ : Presentation₂)
    (hinputs : inputTrace events₁ = inputTrace events₂) :
    ((run tick render₁ events₁ authority presentation₁).authority,
      (run tick render₁ events₁ authority presentation₁).history) =
    ((run tick render₂ events₂ authority presentation₂).authority,
      (run tick render₂ events₂ authority presentation₂).history) := by
  rw [run_erasure, run_erasure, hinputs]

/-- Any authority-derived observation, action/event projection, or morphology
descriptor has an identical tick trace. Rendered pixels are not such a
descriptor unless separately proved independent of presentation state. -/
theorem observation_trace_noninterference {Request₂ Presentation₂ Observation : Type*}
    (tick : Authority → Input → Authority × Output)
    (render₁ : Authority → Request → Presentation → Presentation)
    (render₂ : Authority → Request₂ → Presentation₂ → Presentation₂)
    (events₁ : List (Event Input Request)) (events₂ : List (Event Input Request₂))
    (authority : Authority) (presentation₁ : Presentation) (presentation₂ : Presentation₂)
    (observe : Authority × Output → Observation)
    (hinputs : inputTrace events₁ = inputTrace events₂) :
    (run tick render₁ events₁ authority presentation₁).history.map observe =
      (run tick render₂ events₂ authority presentation₂).history.map observe := by
  exact congrArg (fun result : Authority × List (Authority × Output) =>
    result.2.map observe) (run_noninterference tick render₁ render₂ events₁ events₂
      authority presentation₁ presentation₂ hinputs)

@[simp] theorem inputTrace_append (left right : List (Event Input Request)) :
    inputTrace (left ++ right) = inputTrace left ++ inputTrace right := by
  induction left with
  | nil => rfl
  | cons event events ih =>
    cases event with
    | tick input => simpa only [List.cons_append, inputTrace] using congrArg (input :: ·) ih
    | present request => exact ih

/-- Splitting canonical ticks into batches changes neither state nor ledger.
The second batch starts from the actual final authority of the first. -/
theorem replay_append (tick : Authority → Input → Authority × Output)
    (left right : List Input) (authority : Authority) :
    replay tick (left ++ right) authority =
      let first := replay tick left authority
      let second := replay tick right first.1
      (second.1, first.2 ++ second.2) := by
  induction left generalizing authority with
  | nil => rfl
  | cons input inputs ih => simp only [List.cons_append, replay, ih]

theorem replay_history_length (tick : Authority → Input → Authority × Output)
    (inputs : List Input) (authority : Authority) :
    (replay tick inputs authority).2.length = inputs.length := by
  induction inputs generalizing authority with
  | nil => rfl
  | cons input inputs ih => simp only [replay, List.length_cons, ih]

/-- Presentation load creates no extra ticks and removes none in this model. -/
theorem run_history_length (tick : Authority → Input → Authority × Output)
    (render : Authority → Request → Presentation → Presentation)
    (events : List (Event Input Request)) (authority : Authority)
    (presentation : Presentation) :
    (run tick render events authority presentation).history.length =
      (inputTrace events).length := by
  exact (congrArg (fun result : Authority × List (Authority × Output) => result.2.length)
    (run_erasure tick render events authority presentation)).trans
      (replay_history_length tick (inputTrace events) authority)

@[simp] theorem inputTrace_presentations (requests : List Request) :
    inputTrace (requests.map (Event.present (Input := Input))) = [] := by
  induction requests with
  | nil => rfl
  | cons request requests ih => exact ih

/-- Arbitrary frame insertion, removal, or replacement is harmless at any
point in the canonical stream, including a burst of quality/cache events. -/
theorem run_insert_presentations (tick : Authority → Input → Authority × Output)
    (render : Authority → Request → Presentation → Presentation)
    (left right : List (Event Input Request)) (requests : List Request)
    (authority : Authority) (presentation : Presentation) :
    ((run tick render (left ++ requests.map Event.present ++ right)
        authority presentation).authority,
      (run tick render (left ++ requests.map Event.present ++ right)
        authority presentation).history) =
    ((run tick render (left ++ right) authority presentation).authority,
      (run tick render (left ++ right) authority presentation).history) := by
  apply run_noninterference
  simp

/-- Attach an exact integer sample clock to authority. The per-input increment
may vary; neither presentation count nor frame duration enters the clock. -/
def clockedTick (tick : Authority → Input → Authority × Output)
    (sampleAdvance : Input → ℕ) (state : Authority × ℕ) (input : Input) :
    (Authority × ℕ) × Output :=
  let next := tick state.1 input
  ((next.1, state.2 + sampleAdvance input), next.2)

theorem replay_sampleClock (tick : Authority → Input → Authority × Output)
    (sampleAdvance : Input → ℕ) (inputs : List Input) (authority : Authority)
    (sampleClock : ℕ) :
    (replay (clockedTick tick sampleAdvance) inputs (authority, sampleClock)).1.2 =
      sampleClock + (inputs.map sampleAdvance).sum := by
  induction inputs generalizing authority sampleClock with
  | nil => simp [replay]
  | cons input inputs ih =>
    simp only [replay, clockedTick, List.map_cons, List.sum_cons, ih, Nat.add_assoc]

/-- A sample-clocked execution accumulates exactly its supplied sample
increments under every presentation interleaving. This is an ordering/timebase
identity; it does not bound latency relative to an external wall clock. -/
theorem run_sampleClock (tick : Authority → Input → Authority × Output)
    (sampleAdvance : Input → ℕ)
    (render : (Authority × ℕ) → Request → Presentation → Presentation)
    (events : List (Event Input Request)) (authority : Authority)
    (sampleClock : ℕ) (presentation : Presentation) :
    (run (clockedTick tick sampleAdvance) render events (authority, sampleClock)
      presentation).authority.2 =
        sampleClock + ((inputTrace events).map sampleAdvance).sum := by
  exact (congrArg
    (fun result : (Authority × ℕ) × List ((Authority × ℕ) × Output) => result.1.2)
    (run_erasure (clockedTick tick sampleAdvance) render events
      (authority, sampleClock) presentation)).trans
        (replay_sampleClock tick sampleAdvance (inputTrace events) authority sampleClock)

/-- Later canonical inputs cannot retroactively change already emitted
authoritative states or outputs. -/
theorem replay_history_prefix (tick : Authority → Input → Authority × Output)
    (left right : List Input) (authority : Authority) :
    (replay tick left authority).2 <+: (replay tick (left ++ right) authority).2 := by
  simpa only [replay_append] using List.prefix_append
    (replay tick left authority).2
    (replay tick right (replay tick left authority).1).2

/-- Concrete causal assembly of an observation, a stateful policy, and a
world update. Policy memory belongs to authority. The renderer has no access
path into either the observation or the policy decision. Random seeds must
likewise be included in `World` or `Memory` when those functions need them. -/
def closedLoopTick {World Memory Observation Action : Type*}
    (observe : World → Input → Observation)
    (policy : Memory → Observation → Memory × Action)
    (advance : World → Input → Action → World)
    (state : World × Memory) (input : Input) : (World × Memory) × Action :=
  let decision := policy state.2 (observe state.1 input)
  ((advance state.1 input decision.2, decision.1), decision.2)

end FractalSync.RenderBudgetIndependence
