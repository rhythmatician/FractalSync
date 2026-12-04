//! Causal normalized rhythmic modulation for native projects (#299/#326).
//!
//! The persisted selector consumes the existing musical-observable contract.
//! An explicit normalized-cosine projection supplies a scalar target; confidence
//! gates selection and never becomes a gain. Four identical first-order stages
//! reconstruct that target. Their positive causal kernel preserves [0,1], and
//! the output has three continuous derivatives at every target change. Loss,
//! ambiguity, invalid evidence and EOF set the target to zero, while inspection
//! retains the evidence state. Release is asymptotic, with no invented phase.
//!
//! Prepared media uses a declared reference availability trace, not measured
//! live host delivery. The streaming consumer accepts actual availability
//! stamps and uses the same reconstruction. Changed delivery can change only
//! future output; equal observation AND delivery traces reproduce equal output.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::choreography_routing::SignalSample;
use crate::cycle_bank::{CycleBankConfig, CYCLE_BANK_VERSION};
use crate::features::FEATURE_VERSION;
use crate::musical_observables::{
    recent_temporal_recipe, CanonicalAnalysisObservables, ObservableFrame, SampleStamp,
    SelectionOutcome, TemporalModeSelector, TemporalSelectorConfig, CYCLES_SOURCE,
    MUSICAL_OBSERVABLES_VERSION, RECENT_CYCLES_SOURCE,
};
use crate::timebase::{
    AnalysisTick, AnalysisTimebase, ANALYSIS_PIPELINE_VERSION, CANONICAL_HOP_LENGTH,
    CANONICAL_SAMPLE_RATE,
};

pub const PROJECT_RHYTHM_VERSION: &str = "project-rhythm/1";
const MIN_SOURCE_RATE: u32 = 8_000;
const MAX_SOURCE_RATE: u32 = 384_000;
const REFERENCE_AVAILABILITY: &str = "hop-end-plus-ceil-two-source-samples/1";
// Integer stamps remain exact; arbitrary-time render evaluation uses f64
// seconds and therefore has ordinary floating-point time resolution. Reject
// indices beyond exact binary64 integer range instead of silently rounding.
const MAX_SAMPLE_INDEX: u64 = 1_u64 << 53;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RhythmProjection {
    NormalizedCosine,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RhythmSourceConfig {
    pub selector: TemporalSelectorConfig,
    pub projection: RhythmProjection,
    pub smoothing_time_constant_seconds: f64,
}

impl Default for RhythmSourceConfig {
    fn default() -> Self {
        Self {
            selector: TemporalSelectorConfig {
                source_id: CYCLES_SOURCE.into(),
                min_hz: 1.5,
                max_hz: 2.5,
                min_confidence: 0.2,
            },
            projection: RhythmProjection::NormalizedCosine,
            smoothing_time_constant_seconds: CANONICAL_HOP_LENGTH as f64
                / CANONICAL_SAMPLE_RATE as f64
                / 4.0,
        }
    }
}

impl RhythmSourceConfig {
    /// Opt into the recent-evidence provider for a newly authored source.
    /// Default and previously persisted source IDs retain the legacy recipe.
    pub fn recent() -> Self {
        let mut config = Self::default();
        config.selector.source_id = RECENT_CYCLES_SOURCE.into();
        config
    }

    pub fn validate(&self) -> Result<(), String> {
        TemporalModeSelector::new(self.selector.clone())?;
        let bank = CycleBankConfig::default();
        if ![CYCLES_SOURCE, RECENT_CYCLES_SOURCE].contains(&self.selector.source_id.as_str())
            || self.selector.min_hz < bank.f_min_hz
            || self.selector.max_hz > bank.f_max_hz
        {
            return Err("rhythm source requires a supported canonical temporal provider and frequency range".into());
        }
        if !self.smoothing_time_constant_seconds.is_finite()
            || self.smoothing_time_constant_seconds < 1.0 / CANONICAL_SAMPLE_RATE as f64
            || !(4.0 * self.smoothing_time_constant_seconds).is_finite()
        {
            return Err(
                "rhythm smoothing time constant must be finite and at least one canonical sample"
                    .into(),
            );
        }
        Ok(())
    }
}

/// Hash the complete fixed analysis and reconstruction recipe, separately from
/// asset authentication performed by the native project host.
pub fn recipe_identity(config: &RhythmSourceConfig) -> Result<String, String> {
    config.validate()?;
    let mut recipe = serde_json::json!({
        "version": PROJECT_RHYTHM_VERSION,
        "config": config,
        "analysis": ANALYSIS_PIPELINE_VERSION,
        "features": FEATURE_VERSION,
        "observables": MUSICAL_OBSERVABLES_VERSION,
        "cycle_bank": CYCLE_BANK_VERSION,
        "cycle_bank_config": CycleBankConfig::default(),
        "reference_availability": REFERENCE_AVAILABILITY,
        "reconstruction": "four-identical-continuous-one-poles/1",
        "loss": "zero-target-with-status-retained",
    });
    if config.selector.source_id == RECENT_CYCLES_SOURCE {
        // Keep the original recipe's serialized members unchanged for legacy
        // documents and caches. The new provider owns its effective bank and
        // support settings; do not mislabel them as CycleBank's default.
        let fields = recipe.as_object_mut().expect("recipe object");
        fields.remove("cycle_bank_config");
        fields.insert("temporal_provider_recipe".into(), recent_temporal_recipe());
    }
    Ok(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&recipe).map_err(|e| e.to_string())?)
    ))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RhythmInspection {
    pub selection: Option<SelectionOutcome>,
    pub observation: Option<SampleStamp>,
    pub available: Option<SampleStamp>,
    pub target: f64,
    pub value: f64,
    pub ended: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RhythmEvent {
    observation: Option<SampleStamp>,
    available: SampleStamp,
    selection: Option<SelectionOutcome>,
    target: f64,
    /// States immediately BEFORE this event changes the scalar target.
    state: [f64; 4],
    ended: bool,
}

fn stamp_time(stamp: SampleStamp) -> f64 {
    stamp.sample_index as f64 / stamp.sample_rate_hz as f64
}

fn canonical_stamp(stamp: SampleStamp) -> Result<(), String> {
    if stamp.sample_rate_hz != CANONICAL_SAMPLE_RATE as u32 || stamp.sample_index > MAX_SAMPLE_INDEX
    {
        return Err("rhythm reconstruction requires canonical sample stamps within the exact binary64 integer range".into());
    }
    Ok(())
}

fn selected_value(
    selection: &SelectionOutcome,
) -> Option<(
    &crate::musical_observables::ModeIdentity,
    &crate::musical_observables::Oscillation,
)> {
    match selection {
        SelectionOutcome::Acquired { identity, value }
        | SelectionOutcome::Tracking { identity, value }
        | SelectionOutcome::Reacquired { identity, value } => Some((identity, value)),
        _ => None,
    }
}

fn projection_target(
    selection: &SelectionOutcome,
    projection: RhythmProjection,
) -> Result<f64, String> {
    let Some((_, value)) = selected_value(selection) else {
        return Ok(0.0);
    };
    if !value.phase_radians.is_finite() {
        return Err("rhythm projection requires finite observed phase".into());
    }
    match projection {
        RhythmProjection::NormalizedCosine => Ok(0.5 * (1.0 + value.phase_radians.cos())),
    }
}

/// Exact constant-target propagation of the four-stage continuous cascade.
/// Compute small step responses as a positive exponential-series tail instead
/// of subtracting two nearly equal numbers, preserving its t^4 onset.
fn propagate(state: [f64; 4], target: f64, elapsed: f64, tau: f64) -> [f64; 4] {
    if elapsed == 0.0 {
        return state;
    }
    let u = elapsed / tau;
    if !u.is_finite() {
        return [target; 4];
    }
    let e = (-u).exp();
    if e == 0.0 {
        return [target; 4];
    }
    let mut weights = [e; 4];
    for j in 1..4 {
        weights[j] = weights[j - 1] * u / j as f64;
    }
    std::array::from_fn(|stage| {
        let target_mass = if u < 0.5 {
            let mut term = weights[stage] * u / (stage + 1) as f64;
            let mut sum = term;
            for j in (stage + 2)..64 {
                term *= u / j as f64;
                let next = sum + term;
                if next == sum {
                    break;
                }
                sum = next;
            }
            sum
        } else {
            (1.0 - weights[..=stage].iter().sum::<f64>()).max(0.0)
        };
        let value = target * target_mass
            + (0..=stage)
                .map(|j| weights[j] * state[stage - j])
                .sum::<f64>();
        // The positive kernel is bounded in exact arithmetic. Only remove
        // floating-point endpoint roundoff, as the existing RMS source does.
        value.clamp(0.0, 1.0)
    })
}

fn event_state(
    events: &[RhythmEvent],
    available: SampleStamp,
    tau: f64,
) -> Result<[f64; 4], String> {
    let Some(previous) = events.last() else {
        return Ok([0.0; 4]);
    };
    if available.stream_epoch != previous.available.stream_epoch
        || available.sample_index < previous.available.sample_index
    {
        return Err(
            "rhythm availability must not rewind or change epoch; start a new source".into(),
        );
    }
    // The native trajectory is evaluated in f64 song seconds. Use exactly
    // the same elapsed-time arithmetic as sample_state, so a retarget copies
    // the executed jet rather than a microscopically different sample-delta
    // approximation. Integer stamps remain the evidence identities.
    let elapsed = stamp_time(available) - stamp_time(previous.available);
    if available.sample_index > previous.available.sample_index && elapsed <= 0.0 {
        return Err(
            "distinct rhythm delivery stamps collapse on the song-second evaluation clock".into(),
        );
    }
    Ok(propagate(previous.state, previous.target, elapsed, tau))
}

fn sample_state(
    events: &[RhythmEvent],
    time: f64,
    tau: f64,
) -> Result<([f64; 4], Option<&RhythmEvent>), String> {
    if !time.is_finite() || time < 0.0 {
        return Err("invalid rhythm evaluation time".into());
    }
    if !tau.is_finite() || tau < 1.0 / CANONICAL_SAMPLE_RATE as f64 || !(4.0 * tau).is_finite() {
        return Err("invalid rhythm smoothing time constant".into());
    }
    let index = events.partition_point(|event| stamp_time(event.available) <= time);
    let Some(event) = index.checked_sub(1).map(|i| &events[i]) else {
        return Ok(([0.0; 4], None));
    };
    Ok((
        propagate(
            event.state,
            event.target,
            time - stamp_time(event.available),
            tau,
        ),
        Some(event),
    ))
}

fn inspect(events: &[RhythmEvent], time: f64, tau: f64) -> Result<RhythmInspection, String> {
    let (state, event) = sample_state(events, time, tau)?;
    Ok(RhythmInspection {
        selection: event.and_then(|e| e.selection.clone()),
        observation: event.and_then(|e| e.observation),
        available: event.map(|e| e.available),
        target: event.map_or(0.0, |e| e.target),
        value: state[3],
        ended: event.is_some_and(|e| e.ended),
    })
}

fn evaluate(events: &[RhythmEvent], time: f64, tau: f64) -> SignalSample {
    match sample_state(events, time, tau) {
        Ok((state, _)) if state[3] == 0.0 => SignalSample::Silent,
        Ok((state, _)) => SignalSample::Valid { value: state[3] },
        Err(reason) => SignalSample::Invalid { reason },
    }
}

/// Causal event consumer for one continuous canonical epoch. It retains the
/// compact event log for deterministic inspection and replay. Storage is
/// O(observations), so this worker/reference API is not an audio callback API.
pub struct CausalRhythmSource {
    config: RhythmSourceConfig,
    selector: TemporalModeSelector,
    events: Vec<RhythmEvent>,
    ended: bool,
}

impl CausalRhythmSource {
    pub fn new(config: RhythmSourceConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            selector: TemporalModeSelector::new(config.selector.clone())?,
            config,
            events: Vec::new(),
            ended: false,
        })
    }

    pub fn observe(&mut self, frame: &ObservableFrame) -> Result<(), String> {
        if self.ended {
            return Err("rhythm source has ended".into());
        }
        canonical_stamp(frame.observation)?;
        canonical_stamp(frame.available)?;
        if self
            .events
            .last()
            .and_then(|e| e.observation)
            .is_some_and(|previous| {
                frame.observation.stream_epoch != previous.stream_epoch
                    || frame.observation.sample_index <= previous.sample_index
            })
        {
            return Err("rhythm observations must advance within one epoch; start a new source after a reset".into());
        }
        // Validate delivery and compute the unchanged current state BEFORE the
        // selector advances, making transport rejection atomic.
        let state = event_state(
            &self.events,
            frame.available,
            self.config.smoothing_time_constant_seconds,
        )?;
        let selection = self.selector.select(frame)?;
        let target = projection_target(&selection, self.config.projection)?;
        self.events.push(RhythmEvent {
            observation: Some(frame.observation),
            available: frame.available,
            selection: Some(selection),
            target,
            state,
            ended: false,
        });
        Ok(())
    }

    /// Release begins when EOF is known, never at a retroactively chosen time.
    pub fn finish(&mut self, available: SampleStamp) -> Result<(), String> {
        if self.ended {
            return Err("rhythm source has already ended".into());
        }
        canonical_stamp(available)?;
        let state = event_state(
            &self.events,
            available,
            self.config.smoothing_time_constant_seconds,
        )?;
        self.events.push(RhythmEvent {
            observation: None,
            available,
            selection: None,
            target: 0.0,
            state,
            ended: true,
        });
        self.ended = true;
        Ok(())
    }

    pub fn evaluate(&self, time: f64) -> SignalSample {
        evaluate(
            &self.events,
            time,
            self.config.smoothing_time_constant_seconds,
        )
    }

    pub fn inspection(&self, time: f64) -> Result<RhythmInspection, String> {
        inspect(
            &self.events,
            time,
            self.config.smoothing_time_constant_seconds,
        )
    }

    /// Value and its first three time derivatives, including at retargets.
    pub fn value_and_derivatives(&self, time: f64) -> Result<[f64; 4], String> {
        derivatives(
            &self.events,
            time,
            self.config.smoothing_time_constant_seconds,
        )
    }
}

fn derivatives(events: &[RhythmEvent], time: f64, tau: f64) -> Result<[f64; 4], String> {
    let (s, _) = sample_state(events, time, tau)?;
    Ok([
        s[3],
        (s[2] - s[3]) / tau,
        ((s[1] - 2.0 * s[2] + s[3]) / tau) / tau,
        (((s[0] - 3.0 * s[1] + 3.0 * s[2] - s[3]) / tau) / tau) / tau,
    ])
}

/// Regenerable cache of reference-delivery selection events and scalar states.
/// Cached states are replay-validated under the current runtime before use.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedRhythm {
    version: String,
    recipe_identity: String,
    config: RhythmSourceConfig,
    source_sample_rate: u32,
    source_frame_count: u64,
    canonical_sample_count: u64,
    events: Vec<RhythmEvent>,
}

impl PreparedRhythm {
    pub fn config(&self) -> &RhythmSourceConfig {
        &self.config
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.version != PROJECT_RHYTHM_VERSION
            || self.recipe_identity != recipe_identity(&self.config)?
        {
            return Err("unsupported rhythm cache or recipe identity".into());
        }
        if !(MIN_SOURCE_RATE..=MAX_SOURCE_RATE).contains(&self.source_sample_rate)
            || self.source_frame_count == 0
            || self.canonical_sample_count == 0
            || self.canonical_sample_count > MAX_SAMPLE_INDEX
        {
            return Err("invalid rhythm cache source clock".into());
        }
        let expected = (self.source_frame_count as u128 * CANONICAL_SAMPLE_RATE as u128)
            .div_ceil(self.source_sample_rate as u128);
        if expected.abs_diff(self.canonical_sample_count as u128) > 1 {
            return Err("inconsistent rhythm cache sample counts".into());
        }
        let count = self.canonical_sample_count / CANONICAL_HOP_LENGTH as u64;
        if self.events.len() as u64 != count + 1 {
            return Err("rhythm cache needs every full hop and one EOF event".into());
        }
        let allowance = reference_allowance(self.source_sample_rate);
        for (index, event) in self.events.iter().enumerate() {
            canonical_stamp(event.available)?;
            if event.available.stream_epoch != 0
                || !event.target.is_finite()
                || !(0.0..=1.0).contains(&event.target)
                || event
                    .state
                    .iter()
                    .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
            {
                return Err("invalid rhythm event state or clock".into());
            }
            if index as u64 == count {
                if !event.ended
                    || event.observation.is_some()
                    || event.selection.is_some()
                    || event.target != 0.0
                    || event.available.sample_index
                        != eof_boundary(
                            self.source_frame_count,
                            self.source_sample_rate,
                            self.canonical_sample_count,
                        )?
                {
                    return Err("invalid rhythm EOF release".into());
                }
            } else {
                let sample_index = (index as u64 + 1) * CANONICAL_HOP_LENGTH as u64;
                let observed = SampleStamp {
                    sample_rate_hz: CANONICAL_SAMPLE_RATE as u32,
                    stream_epoch: 0,
                    sample_index,
                };
                if event.ended
                    || event.observation != Some(observed)
                    || event.available.sample_index
                        != sample_index
                            .checked_add(allowance)
                            .ok_or("rhythm clock overflow")?
                {
                    return Err(
                        "rhythm cache is off its reference observation/availability grid".into(),
                    );
                }
                let selection = event
                    .selection
                    .as_ref()
                    .ok_or("missing rhythm selection status")?;
                validate_selection(selection, &self.config)?;
                if event.target != projection_target(selection, self.config.projection)? {
                    return Err("rhythm cached target differs from its explicit projection".into());
                }
            }
            if event.state
                != event_state(
                    &self.events[..index],
                    event.available,
                    self.config.smoothing_time_constant_seconds,
                )?
            {
                return Err(
                    "rhythm cache state differs from causal reconstruction; regenerate it".into(),
                );
            }
        }
        Ok(())
    }

    pub fn duration_seconds(&self) -> f64 {
        self.source_frame_count as f64 / self.source_sample_rate as f64
    }
    pub fn sample_count(&self) -> usize {
        self.events.len().saturating_sub(1)
    }

    /// Actual reconstruction breakpoints, expressed in the media sample clock.
    pub fn observation_times(&self) -> impl Iterator<Item = f64> + '_ {
        self.events.iter().map(|e| stamp_time(e.available))
    }

    /// Low-frequency delay diagnostic: four-pole group delay plus reference
    /// availability. This is not a fixed phase correction or finite support.
    pub fn reconstruction_delay_seconds(&self) -> f64 {
        if self.source_sample_rate == 0 {
            return f64::NAN;
        }
        4.0 * self.config.smoothing_time_constant_seconds
            + reference_allowance(self.source_sample_rate) as f64 / CANONICAL_SAMPLE_RATE as f64
    }

    pub fn evaluate(&self, time: f64) -> SignalSample {
        if self.version != PROJECT_RHYTHM_VERSION {
            return SignalSample::Invalid {
                reason: "unsupported rhythm cache".into(),
            };
        }
        evaluate(
            &self.events,
            time,
            self.config.smoothing_time_constant_seconds,
        )
    }

    pub fn inspection(&self, time: f64) -> Result<RhythmInspection, String> {
        inspect(
            &self.events,
            time,
            self.config.smoothing_time_constant_seconds,
        )
    }

    pub fn value_and_rate(&self, time: f64) -> Result<[f64; 2], String> {
        let values = derivatives(
            &self.events,
            time,
            self.config.smoothing_time_constant_seconds,
        )?;
        Ok([values[0], values[1]])
    }

    /// Since adjacent stage values stay in [0,1], |dy/dt| <= 1/tau.
    pub(crate) fn maximum_physical_speed(&self) -> Result<f64, String> {
        self.config.validate()?;
        Ok(1.0 / self.config.smoothing_time_constant_seconds)
    }
}

fn validate_selection(
    selection: &SelectionOutcome,
    config: &RhythmSourceConfig,
) -> Result<(), String> {
    if let Some((identity, value)) = selected_value(selection) {
        if identity.stream_epoch != 0
            || identity.provider_generation != 0
            || identity.mode_id == 0
            || !value.phase_radians.is_finite()
            || !value.frequency_hz.is_finite()
            || !(config.selector.min_hz..=config.selector.max_hz).contains(&value.frequency_hz)
            || !value.strength.is_finite()
            || value.strength < 0.0
            || !value.confidence.is_finite()
            || !(config.selector.min_confidence..=1.0).contains(&value.confidence)
            || !value.channel_support.is_finite()
            || !(0.0..=1.0).contains(&value.channel_support)
        {
            return Err("invalid cached selected rhythm".into());
        }
    }
    if matches!(selection, SelectionOutcome::Ambiguous { eligible_count } if *eligible_count < 2) {
        return Err("invalid ambiguous rhythm count".into());
    }
    Ok(())
}

fn reference_allowance(rate: u32) -> u64 {
    (2 * CANONICAL_SAMPLE_RATE as u64).div_ceil(rate as u64)
}

fn eof_boundary(frames: u64, rate: u32, canonical: u64) -> Result<u64, String> {
    let media_end = (frames as u128 * CANONICAL_SAMPLE_RATE as u128).div_ceil(rate as u128);
    let media_end = u64::try_from(media_end).map_err(|_| "rhythm EOF clock overflow")?;
    canonical
        .max(media_end)
        .checked_add(reference_allowance(rate))
        .ok_or_else(|| "rhythm EOF clock overflow".into())
}

fn consume_reference(
    tick: &AnalysisTick,
    rate: u32,
    provider: &mut CanonicalAnalysisObservables,
    source: &mut CausalRhythmSource,
) -> Result<(), String> {
    let available = SampleStamp {
        sample_rate_hz: CANONICAL_SAMPLE_RATE as u32,
        stream_epoch: tick.stream_epoch,
        sample_index: tick
            .sample_index
            .checked_add(reference_allowance(rate))
            .ok_or("rhythm clock overflow")?,
    };
    source.observe(&provider.observe(tick, available)?)
}

pub fn prepare(
    pcm: &[f32],
    sample_rate: u32,
    config: &RhythmSourceConfig,
) -> Result<PreparedRhythm, String> {
    config.validate()?;
    if pcm.is_empty()
        || !(MIN_SOURCE_RATE..=MAX_SOURCE_RATE).contains(&sample_rate)
        || pcm.iter().any(|v| !v.is_finite())
    {
        return Err("rhythm preparation needs finite mono PCM at 8000..384000 Hz".into());
    }
    let mut timebase = AnalysisTimebase::new();
    let mut provider = CanonicalAnalysisObservables::for_source(&config.selector.source_id)?;
    let mut source = CausalRhythmSource::new(config.clone())?;
    let mut offset = 0_u64;
    for chunk in pcm.chunks(8192) {
        for tick in timebase
            .ingest(chunk, sample_rate as usize, offset)
            .map_err(|e| e.to_string())?
        {
            consume_reference(&tick, sample_rate, &mut provider, &mut source)?;
        }
        offset += chunk.len() as u64;
    }
    for tick in timebase.flush() {
        consume_reference(&tick, sample_rate, &mut provider, &mut source)?;
    }
    let canonical = timebase.diagnostics().canonical_sample_index;
    source.finish(SampleStamp {
        sample_rate_hz: CANONICAL_SAMPLE_RATE as u32,
        stream_epoch: 0,
        sample_index: eof_boundary(pcm.len() as u64, sample_rate, canonical)?,
    })?;
    let result = PreparedRhythm {
        version: PROJECT_RHYTHM_VERSION.into(),
        recipe_identity: recipe_identity(config)?,
        config: config.clone(),
        source_sample_rate: sample_rate,
        source_frame_count: pcm.len() as u64,
        canonical_sample_count: canonical,
        events: source.events,
    };
    result.validate()?;
    Ok(result)
}
