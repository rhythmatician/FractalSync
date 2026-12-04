# Canonical musical observables and semantic selection

This is the first executable audio-evidence seam for
[#299](https://github.com/rhythmatician/FractalSync/issues/299), with future
consumers in [#109](https://github.com/rhythmatician/FractalSync/issues/109)
and [#326](https://github.com/rhythmatician/FractalSync/issues/326).
`runtime_core::musical_observables` is independently versioned as
`musical-observables/1` and remains an experimental API. It adds a Rust adapter
and headless consumer, without replacing any existing analysis or project source.

## Evidence and provenance

`CanonicalAnalysisObservables` owns one existing `CycleBank`, accepts every
actual `AnalysisTick`, and uses `cycle_observation_from_tick`. It exposes:

| Source | Meaning | Availability/absence |
| --- | --- | --- |
| `canonical.compressed-rms` | Unchanged `features/2` RMS compression from the newest causal FFT frame | Observed zero is `Silent`; positive values are typed levels |
| `canonical.temporal-modes` | Existing currently observed `cycle-bank/4` modes | Missing/coasting evidence is `Missing`; phase is not fabricated |

Source descriptors include semantic type, clock rate, support, normalization and
component versions. A temporal oscillation keeps phase in circular radians,
temporal frequency in Hz, strength, confidence and channel-support score distinct.
Confidence is the existing deterministic CycleBank score, not a calibrated
probability. Canonical RMS compression is nonnegative but not bounded by one.
The adapter exposes its exact CycleBank configuration for provenance.

The native editor's `project-rms/2` has different crossover, RMS-window and
normalization semantics. Its code and saved project meanings are unchanged.
The new source must not be substituted for it by matching the word RMS.

## Three clocks are not interchangeable

Each frame includes an observation stamp and a separately supplied availability
stamp on the same epoch-local canonical sample clock. Both use exclusive sample
boundaries. The observation is the original 48 kHz hop boundary; availability is
the host's reported delivery boundary. It must be at or after observation and
cannot move backwards within a continuous timeline. Several observations may
share one delivery stamp after batching.

The adapter cannot infer host delivery latency from an `AnalysisTick`. The
headless example uses the completed PCM block boundary, demonstrating batching
delay; it does not measure wall-clock scheduling or processing latency. Render
cadence is not involved. No forecast target is asserted by this API.

The adapter requires every canonical hop, starting at the first hop in an epoch.
Malformed or skipped ticks are rejected before the bank advances. Explicit
reset discards history and starts a fresh provider generation. Source-epoch
changes also reset the bank. Consumers cannot attach halfway through a stream
and claim they received its preceding history.

## Persistent criteria and ephemeral identities

`TemporalSelectorConfig` persists source ID, temporal-frequency interval and
minimum confidence. It does not persist a mode slot. The selector requires
exactly one eligible currently observed mode and returns one of:

- `Acquired`, `Tracking`, or `Reacquired`, carrying observed oscillator state;
- `Missing`, `Ambiguous`, or `Invalid`, carrying no fabricated oscillator.

Loss or ambiguity clears the selection. Reacquisition publishes the new observed
phase without stitching it to the old phase. Mode identity includes stream epoch,
provider generation and local mode ID. Generation handles reused IDs after reset;
it does not make an ID globally persistent. A selector belongs to one provider
instance. Replacing that instance requires a new selector as well.

Observation and availability ordering are validated before selector state changes.
A new generation may establish a fresh local timeline; within one generation
and epoch, a delivery stamp cannot regress. A `SelectionOutcome` still represents
phase at **observation time**. Consumers retain the containing frame's stamps;
selection does not extrapolate phase to a later delivery time.

Current CycleMode support is a fraction of contributing canonical channels,
not per-mode acoustic-band attribution. The selector therefore makes no
"bass-only rhythm" claim. Acoustic Hz, complex responses and event forecasts
require their own distinct typed variants when a concrete provider supports them.

## Executable checks

Eleven release contract tests passed. They compare against actual existing
AnalysisTimebase/CycleBank outputs, exercise real coasting modes, compare
different PCM partitions while allowing different delivery stamps, and check
causal prefixes, silence, atomic input rejection, generation/ID reuse,
ambiguity, loss/reacquisition, delivery regression and serialization.

```sh
cargo test --locked --release -p runtime_core --test musical_observables_contract
cargo run --locked --release -p runtime_core --example musical_observables
```

The headless example prints descriptors, exact provider/selector configuration
and sampled JSON frames from deterministic amplitude-modulated PCM. It feeds
every tick even though it prints only some diagnostics. This is an operational
example and contract check, not performance-corpus or listening evidence.

## Native choreography integration still required

The next #326 slice needs a persistent source binding and a prepared cache with
provider provenance, an explicit scalar projection for routing, loss policy,
and reconstruction compatible with the instrument's continuity requirements.
It must prove prepared/causal equivalence, save/reopen, seek and export through
`CompiledProject`. Raw circular phase cannot enter scalar addition directly.
This adapter establishes the evidence boundary; it does not claim GUI routing,
live retargeting, a learned Player tensor or a score follower is implemented.
