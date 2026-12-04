# Experimental rhythmic sources in native choreography

Issue #326 now has an executable native source path. It consumes the canonical
temporal modes exposed by `musical-observables/1`, selects by persistent semantic
criteria, and supplies a normalized scalar to the existing routing graph. This
does not add a detector, a metrical clock, a forecast, or a consonance label.

## Persistent source and evidence

Native document v7 adds an opt-in provider:

```json
{
  "kind": "audio_rhythm",
  "asset_id": "recording",
  "config": {
    "selector": {
      "source_id": "canonical.temporal-modes",
      "min_hz": 2.7,
      "max_hz": 3.3,
      "min_confidence": 0.2
    },
    "projection": "normalized_cosine",
    "smoothing_time_constant_seconds": 0.005333333333333333
  }
}
```

This example retains the original `canonical.temporal-modes` evidence profile,
which is also the default for new editor sources. The experimental
`canonical.recent-temporal-modes` profile requires an explicit choice in the
source inspector. Both fit the existing native v7 source shape. Opening a
document or editing its frequency range, confidence,
projection or smoothing does not change the saved profile. Rust's
`RhythmSourceConfig::default()` also retains the original profile;
`RhythmSourceConfig::recent()` opts into the recent provider.

The recent profile shortens CycleBank's memory to `q_cycles = 1` and qualifies
each existing candidate against the canonical directional-rise input over
three periods at its current frequency. The fit uses that same mode's observed
phase history, with other complete-history candidates included as nuisance
components. At least one channel must pass both the configured component
amplitude and conditional-fit thresholds. Missing history or an unidentifiable
fit abstains. An exactly zero current canonical RMS window also supplies no
temporal evidence. These are declared input-support criteria, not calibrated
probabilities of hearing a rhythm or guarantees of musical beat validity.
The complete versioned settings are part of the provider recipe; qualification
does not modify the generic selector's requirement for exactly one eligible
mode. Support and history are measured on the observation clock. Execution
responds only when the resulting evidence is delivered.

The recent profile remains experimental. In the fixed shared-carrier 2/3 Hz
control with a 10:1 modulation-amplitude ratio, it fails to expose the weaker
3 Hz component that the legacy profile selects. Its broad selector consequently
reports a unique mode while both physical rates remain present. A separate
tradeoff is reacquisition: a new identity must accumulate its own observed
phase history before it can qualify. These limitations keep the recent profile
opt-in; shorter memory and silence rejection do not establish reliable
simultaneous-rhythm selection.

Only one currently observed eligible mode may be selected. Missing, ambiguous,
or invalid evidence abstains. Reacquisition uses the newly observed phase; it
does not stitch phases, extrapolate a coasting tracker, or assume that two
successive tracker IDs describe the same perceptual object. Confidence gates
selection and does not become an implicit amplitude multiplier. Frequency is
temporal Hz, not an acoustic pitch or an authored tempo.

The canonical analysis, feature, CycleBank, observable adapter, selector,
projection, reconstruction and reference availability policy contribute to the
prepared recipe identity. The host additionally authenticates asset bytes and
includes the source binding and native engine in its cache key. Changing the
selector or time constant invalidates preparation; changing route depth or
bypass does not require audio analysis again.
The recent provider contributes its effective analysis and support recipe to
the identity. The legacy recipe hash remains unchanged, and cached evidence
from one profile cannot be installed as the other.

Existing v1–v6 documents migrate without adopting this provider or changing
their authored curves, geometry, or `project-rms/2` arithmetic. A rhythmic
provider inserted into an older-version document is rejected before migration.
The prepared-media wrapper preserves the original RMS cache representation.

## Phase projection and continuous execution

For a selected phase, the target is `u = (1 + cos(phase)) / 2`. With no selection
or after EOF the target is zero. Raw evidence and execution are distinct:
`source_diagnostics` reports selection, observation and availability stamps,
the current target, executed value and EOF status. A nonzero release tail must
not be presented as a valid observed rhythm.

The reconstruction is four identical first-order stages:

\[
\tau\dot x_1=u-x_1,\qquad
\tau\dot x_j=x_{j-1}-x_j\quad(j=2,3,4),\qquad y=x_4.
\]

Each evidence delivery changes only `u`. The state remains continuous, so the
output and its first three time derivatives remain continuous at target
changes in exact arithmetic. Analytic propagation between events avoids a
render-rate integration step. The positive normalized impulse response and
initial zero state keep the output within [0,1] for targets in [0,1]. The same
state supplies the derivative used by sensitivity planning and moving-landmark
bounds. A conservative bound is `|dy/dt| <= 1/tau`.

The default time constant is one quarter of a canonical hop. Four stages have
low-frequency group delay `4*tau`, about 21.3 ms at the default. This is a
smoothing property, not an estimate of total detection or display latency.
The phase measurement is still at its observation time; no compensation or
forecast advances it to its delivery time.

## Clocks, preparation and seeking

Preparation executes `AnalysisTimebase`, `CanonicalAnalysisObservables` and the
semantic selector from the beginning of the recording. It consumes complete
canonical ticks; it does not invent a partial final analysis tick. EOF is a
separate reconstruction event.

The prepared source uses an explicit sample-synchronous reference availability
schedule with a conservative allowance for the native resampler. This permits
deterministic prepared/streamed comparison under the same availability clock,
independently of how PCM is split into host buffers. Actual delayed or batched
delivery belongs to the causal event API and may change output after delivery.
It cannot change an earlier executed prefix. A prepared reference is not a
claim of equivalence to every device buffer schedule.

Seeking performs indexed evaluation of the immutable prepared event/state
cache. It does not reset analysis or retrigger acquisition. Native preview,
parameter traces and export use the same compiled Rust source. Routes to
presentation controls, Scale/Twist and Shore permeability receive the same
prepared values and analytic derivatives.

Prepared caches have a separate 128 MiB read limit; authored documents retain
their 16 MiB limit. A tracking-rich rhythmic cache can exceed the document
limit on an ordinary long recording, so reusing the document cap would force
unnecessary analysis on each reopen. The event consumer keeps O(observations)
history for inspection and replay and is intended for an analysis worker. This
increment does not claim bounded audio-callback storage or a callback budget.

## Acceptance and remaining scope

Direct contracts cover availability, loss/reacquisition, causal reconstruction,
cache validation, native-rate chunking and future-prefix behavior. Project
integration covers save/reopen, arbitrary seek order, route depth/bypass,
missing preparation, cache invalidation, old-version migration and geometry
planning. The browser check creates and prepares a source from generated audio,
edits the selector, routes it, and saves/reopens the native document.

This is an experimental authoring source. It does not establish reliable mode
selection on arbitrary music, attach bass-band identity to a mode, calibrate
confidence as a perceptual probability, or implement live microphone capture
inside the native editor. Those require separate auditory and host evidence.

The subsequent [controlled characterization](326-rhythm-source-characterization.md)
exposes specific limitations: a currently observed ridge can persist from
retained filter state during zero PCM, old and new modes can obstruct broad
selection after a rate change, and selected frequency can lag a smooth ramp.
For that legacy profile, the explicit status contract is implemented, but
`Tracking` alone is not evidence of fresh acoustic support. The preserved
benchmark and compact capture remain the baseline for evaluating the recent
profile; reconstruction smoothness does not repair those evidence limitations.
