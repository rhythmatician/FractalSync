//! Experimental host-independent musical evidence (issues #299/#109).
//!
//! This adapter publishes existing Rust analysis; it is not a new detector,
//! AudioActivation packing, choreography reconstruction, or a forecast. Hosts
//! supply delivery timestamps on the same sample clock as the observations.
//! Numerical readiness and CycleBank's deterministic confidence are not a
//! calibrated probability of hearing a rhythm. Native project-rms/2 remains
//! a separate source with different filtering and normalization semantics.

use crate::cycle_bank::{CycleBank, CycleBankConfig, CycleMode, CYCLE_BANK_VERSION};
use crate::features::{BaseFeature, FEATURE_VERSION};
use crate::temporal_support::{
    temporal_support_recipe, TemporalSupport, TemporalSupportDiagnostic, TEMPORAL_SUPPORT_VERSION,
};
use crate::timebase::{
    cycle_observation_from_tick, AnalysisTick, ANALYSIS_PIPELINE_VERSION, CANONICAL_HOP_LENGTH,
    CANONICAL_SAMPLE_RATE,
};
use serde::{Deserialize, Serialize};

pub const MUSICAL_OBSERVABLES_VERSION: &str = "musical-observables/1";
pub const RMS_SOURCE: &str = "canonical.compressed-rms";
pub const CYCLES_SOURCE: &str = "canonical.temporal-modes";
/// Explicit opt-in profile; legacy authored selectors retain CYCLES_SOURCE.
pub const RECENT_CYCLES_SOURCE: &str = "canonical.recent-temporal-modes";
pub const RECENT_TEMPORAL_EVIDENCE_VERSION: &str = "recent-temporal-evidence/1";

fn recent_cycle_bank_config() -> CycleBankConfig {
    CycleBankConfig {
        q_cycles: 1.0,
        ..CycleBankConfig::default()
    }
}

/// Complete fixed provider policy, included only in this provider's cache recipe.
pub fn recent_temporal_recipe() -> serde_json::Value {
    let config = recent_cycle_bank_config();
    serde_json::json!({
        "version": RECENT_TEMPORAL_EVIDENCE_VERSION,
        "cycle_bank_version": CYCLE_BANK_VERSION,
        "cycle_bank_config": config,
        "temporal_support": temporal_support_recipe(&config),
        "zero_level_policy": "no current temporal evidence when the canonical RMS window is exactly zero",
    })
}

/// An exclusive sample boundary, local to an explicitly identified epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SampleStamp {
    pub sample_rate_hz: u32,
    pub stream_epoch: u64,
    pub sample_index: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservableType {
    /// Nonnegative features/2 RMS compression, not bounded above by one.
    CompressedRmsLevel,
    /// Circular radians, temporal Hz, and separate strength and confidence.
    TemporalOscillation,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderVersion {
    pub component: String,
    pub version: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceDescriptor {
    pub id: String,
    pub value_type: ObservableType,
    pub sample_rate_hz: u32,
    pub support: String,
    pub normalization: String,
    pub provenance: Vec<ProviderVersion>,
}

/// Identity is local to one provider instance; never persist this as a selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModeIdentity {
    pub stream_epoch: u64,
    pub provider_generation: u64,
    pub mode_id: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Oscillation {
    pub phase_radians: f64,
    pub frequency_hz: f64,
    pub strength: f64,
    pub confidence: f64,
    pub channel_support: f64,
}

impl Oscillation {
    fn valid(&self) -> bool {
        self.phase_radians.is_finite()
            && self.frequency_hz.is_finite()
            && self.frequency_hz > 0.0
            && self.strength.is_finite()
            && self.strength >= 0.0
            && self.confidence.is_finite()
            && (0.0..=1.0).contains(&self.confidence)
            && self.channel_support.is_finite()
            && (0.0..=1.0).contains(&self.channel_support)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum MusicalValue {
    Level { value: f64 },
    Oscillation { value: Oscillation },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum ObservationState {
    Valid {
        value: MusicalValue,
    },
    /// Observed zero level. This state never supplies a phase or frequency.
    Silent,
    /// No currently qualified evidence. Retained/coasting modes and recent
    /// candidates without sufficient measured input support use this state.
    Missing,
    Invalid {
        reason: String,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MusicalObservation {
    pub source_id: String,
    pub mode_identity: Option<ModeIdentity>,
    pub state: ObservationState,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservableFrame {
    pub version: String,
    pub observation: SampleStamp,
    /// Host-reported delivery boundary, not filter group delay or a forecast.
    pub available: SampleStamp,
    pub provider_generation: u64,
    pub observations: Vec<MusicalObservation>,
}

/// One adapter owns one bank. Feed every canonical tick, including silent ones.
/// Errors in stamps/evidence are rejected before the bank advances.
pub struct CanonicalAnalysisObservables {
    bank: CycleBank,
    cycles_source_id: &'static str,
    recent_support: Option<TemporalSupport>,
    support_diagnostics: Vec<TemporalSupportDiagnostic>,
    last_observation: Option<SampleStamp>,
    last_available: Option<SampleStamp>,
}

impl CanonicalAnalysisObservables {
    pub fn new(config: CycleBankConfig) -> Result<Self, String> {
        Ok(Self {
            bank: CycleBank::try_new(config).map_err(|e| e.to_string())?,
            cycles_source_id: CYCLES_SOURCE,
            recent_support: None,
            support_diagnostics: Vec::new(),
            last_observation: None,
            last_available: None,
        })
    }

    /// Select a declared provider without reinterpreting existing source IDs.
    pub fn for_source(source_id: &str) -> Result<Self, String> {
        match source_id {
            CYCLES_SOURCE => Self::new(CycleBankConfig::default()),
            RECENT_CYCLES_SOURCE => {
                let mut provider = Self::new(recent_cycle_bank_config())?;
                provider.cycles_source_id = RECENT_CYCLES_SOURCE;
                provider.recent_support = Some(TemporalSupport::new(provider.config())?);
                Ok(provider)
            }
            _ => Err("unsupported canonical temporal source".into()),
        }
    }

    /// Persist these settings with the descriptors when preparing a replay.
    pub fn config(&self) -> &CycleBankConfig {
        self.bank.config()
    }

    /// Diagnostic support for the last accepted observation. Legacy providers
    /// leave this empty. A supported trailing window can still be vetoed by an
    /// exactly zero current RMS window; inspect the frame's RMS record as well.
    pub fn support_diagnostics(&self) -> &[TemporalSupportDiagnostic] {
        &self.support_diagnostics
    }

    pub fn descriptors(&self) -> Vec<SourceDescriptor> {
        let version = |component: &str, version: &str| ProviderVersion {
            component: component.into(),
            version: version.into(),
        };
        let provenance = vec![
            version("adapter", MUSICAL_OBSERVABLES_VERSION),
            version("analysis", ANALYSIS_PIPELINE_VERSION),
            version("features", FEATURE_VERSION),
        ];
        let mut cycles_provenance = provenance.clone();
        cycles_provenance.push(version("cycles", CYCLE_BANK_VERSION));
        if self.cycles_source_id == RECENT_CYCLES_SOURCE {
            cycles_provenance.push(version(
                "temporal_evidence",
                RECENT_TEMPORAL_EVIDENCE_VERSION,
            ));
            cycles_provenance.push(version("temporal_support", TEMPORAL_SUPPORT_VERSION));
        }
        vec![
            SourceDescriptor {
                id: RMS_SOURCE.into(),
                value_type: ObservableType::CompressedRmsLevel,
                sample_rate_hz: CANONICAL_SAMPLE_RATE as u32,
                support: format!("newest causal {}-sample RMS window; canonical startup zero padding", crate::controller::N_FFT),
                normalization: "unchanged features/2 log compression; zero maps to zero; no upper bound or recording normalization".into(),
                provenance,
            },
            SourceDescriptor {
                id: self.cycles_source_id.into(),
                value_type: ObservableType::TemporalOscillation,
                sample_rate_hz: CANONICAL_SAMPLE_RATE as u32,
                support: if self.cycles_source_id == RECENT_CYCLES_SOURCE {
                    "CycleBank q_cycles=1 with recursive history; three cycles of observed phase history fitted jointly to six canonical directional-rise channels; exact-zero current RMS veto; no per-mode acoustic-band attribution"
                } else {
                    "causal recursive history since reset; six canonical directional-rise channels; no per-mode acoustic-band attribution"
                }.into(),
                normalization: "unchanged CycleBank phase, temporal Hz and strength; confidence and channel_support are separate scores in [0,1]".into(),
                provenance: cycles_provenance,
            },
        ]
    }

    /// Clear analysis state and invalidate old mode identities. A fresh stream
    /// begins at its first canonical hop, even if its upstream epoch is reused.
    pub fn reset(&mut self) {
        self.bank.reset();
        if let Some(support) = &mut self.recent_support {
            support.reset();
        }
        self.support_diagnostics.clear();
        self.last_observation = None;
        self.last_available = None;
    }

    pub fn observe(
        &mut self,
        tick: &AnalysisTick,
        available: SampleStamp,
    ) -> Result<ObservableFrame, String> {
        let observation = SampleStamp {
            sample_rate_hz: CANONICAL_SAMPLE_RATE as u32,
            stream_epoch: tick.stream_epoch,
            sample_index: tick.sample_index,
        };
        validate_stamps(observation, available)?;
        let hop = CANONICAL_HOP_LENGTH as u64;
        let expected = match self.last_observation {
            Some(previous) if previous.stream_epoch == observation.stream_epoch => previous
                .sample_index
                .checked_add(hop)
                .ok_or("observation sample index overflow")?,
            Some(previous) if previous.stream_epoch > observation.stream_epoch => {
                return Err("observation epoch moved backwards".into());
            }
            _ => hop,
        };
        if observation.sample_index != expected
            || tick.dt_seconds != CANONICAL_HOP_LENGTH as f64 / CANONICAL_SAMPLE_RATE as f64
            || tick.time_seconds != tick.sample_index as f64 / CANONICAL_SAMPLE_RATE as f64
        {
            return Err(
                "expected the next canonical tick, starting at the first hop of an epoch".into(),
            );
        }
        if self.last_available.is_some_and(|previous| {
            previous.stream_epoch == available.stream_epoch
                && previous.sample_index > available.sample_index
        }) {
            return Err("availability moved backwards within the epoch".into());
        }
        let rms = tick
            .newest_base_feature(BaseFeature::RmsEnergy)
            .filter(|value| value.is_finite() && *value >= 0.0)
            .ok_or("missing or invalid canonical RMS feature")?;
        let evidence =
            cycle_observation_from_tick(tick).ok_or("invalid canonical cycle evidence")?;
        self.bank.observe(&evidence).map_err(|e| e.to_string())?;
        let modes = self.bank.modes();
        if let Some(support) = &mut self.recent_support {
            if self
                .last_observation
                .is_some_and(|previous| previous.stream_epoch != observation.stream_epoch)
            {
                support.reset();
            }
            let channels: Vec<_> = evidence
                .channels
                .iter()
                .map(|channel| channel.value)
                .collect();
            self.support_diagnostics = support.observe(tick.sample_index, &channels, &modes)?;
        }
        let generation = self
            .bank
            .binding_generation()
            .ok_or("bank has no observation")?;
        let mut observations = vec![MusicalObservation {
            source_id: RMS_SOURCE.into(),
            mode_identity: None,
            state: if rms == 0.0 {
                ObservationState::Silent
            } else {
                ObservationState::Valid {
                    value: MusicalValue::Level { value: rms },
                }
            },
        }];
        if modes.is_empty() {
            observations.push(MusicalObservation {
                source_id: self.cycles_source_id.into(),
                mode_identity: None,
                state: ObservationState::Missing,
            });
        }
        observations.extend(modes.into_iter().map(|mode| {
            let has_recent_support = self
                .support_diagnostics
                .iter()
                .any(|diagnostic| diagnostic.mode_id == mode.id && diagnostic.is_supported());
            let mut record =
                mode_observation(mode, tick.stream_epoch, generation, self.cycles_source_id);
            if self.cycles_source_id == RECENT_CYCLES_SOURCE
                && (rms == 0.0 || !has_recent_support)
                && matches!(record.state, ObservationState::Valid { .. })
            {
                record.state = ObservationState::Missing;
            }
            record
        }));
        self.last_observation = Some(observation);
        self.last_available = Some(available);
        Ok(ObservableFrame {
            version: MUSICAL_OBSERVABLES_VERSION.into(),
            observation,
            available,
            provider_generation: generation,
            observations,
        })
    }
}

fn validate_stamps(observation: SampleStamp, available: SampleStamp) -> Result<(), String> {
    if observation.sample_rate_hz == 0
        || available.sample_rate_hz != observation.sample_rate_hz
        || available.stream_epoch != observation.stream_epoch
        || available.sample_index < observation.sample_index
    {
        Err(
            "availability must be at or after observation on the same sample clock and epoch"
                .into(),
        )
    } else {
        Ok(())
    }
}

fn mode_observation(
    mode: CycleMode,
    stream_epoch: u64,
    generation: u64,
    source_id: &str,
) -> MusicalObservation {
    let value = Oscillation {
        phase_radians: mode.phase,
        frequency_hz: mode.frequency_hz,
        strength: mode.strength,
        confidence: mode.confidence,
        channel_support: mode.channel_support,
    };
    let state = if !value.valid() {
        ObservationState::Invalid {
            reason: "invalid CycleBank mode values".into(),
        }
    } else if mode.missing_observations > 0 {
        ObservationState::Missing
    } else {
        ObservationState::Valid {
            value: MusicalValue::Oscillation { value },
        }
    };
    MusicalObservation {
        source_id: source_id.into(),
        mode_identity: Some(ModeIdentity {
            stream_epoch,
            provider_generation: generation,
            mode_id: mode.id,
        }),
        state,
    }
}

/// Persistent criteria, not a persisted tracker ID. Ambiguity/loss abstains;
/// reacquisition publishes the new observed phase without stitching or coasting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalSelectorConfig {
    pub source_id: String,
    pub min_hz: f64,
    pub max_hz: f64,
    pub min_confidence: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum SelectionOutcome {
    Missing,
    Ambiguous {
        eligible_count: usize,
    },
    Invalid {
        reason: String,
    },
    Acquired {
        identity: ModeIdentity,
        value: Oscillation,
    },
    Tracking {
        identity: ModeIdentity,
        value: Oscillation,
    },
    Reacquired {
        identity: ModeIdentity,
        value: Oscillation,
    },
}

pub struct TemporalModeSelector {
    config: TemporalSelectorConfig,
    selected: Option<ModeIdentity>,
    ever_selected: bool,
    last_frame: Option<(u64, SampleStamp)>,
    last_available: Option<SampleStamp>,
}

impl TemporalModeSelector {
    pub fn new(config: TemporalSelectorConfig) -> Result<Self, String> {
        if config.source_id.trim().is_empty()
            || !config.min_hz.is_finite()
            || !config.max_hz.is_finite()
            || config.min_hz <= 0.0
            || config.max_hz < config.min_hz
            || !config.min_confidence.is_finite()
            || !(0.0..=1.0).contains(&config.min_confidence)
        {
            return Err("invalid temporal selector configuration".into());
        }
        Ok(Self {
            config,
            selected: None,
            ever_selected: false,
            last_frame: None,
            last_available: None,
        })
    }

    pub fn config(&self) -> &TemporalSelectorConfig {
        &self.config
    }

    pub fn select(&mut self, frame: &ObservableFrame) -> Result<SelectionOutcome, String> {
        if frame.version != MUSICAL_OBSERVABLES_VERSION {
            return Err("unsupported musical observable version".into());
        }
        validate_stamps(frame.observation, frame.available)?;
        if let Some((generation, previous)) = self.last_frame {
            if frame.provider_generation < generation
                || (frame.provider_generation == generation
                    && (frame.observation.stream_epoch < previous.stream_epoch
                        || (frame.observation.stream_epoch == previous.stream_epoch
                            && (frame.observation.sample_index <= previous.sample_index
                                || frame.observation.sample_rate_hz != previous.sample_rate_hz))))
            {
                return Err("selector requires ordered frames from one provider instance".into());
            }
            // Reset generations establish a fresh local stream, matching the
            // canonical adapter's reset contract even when the epoch is reused.
            if frame.provider_generation == generation
                && frame.observation.stream_epoch == previous.stream_epoch
                && self
                    .last_available
                    .is_some_and(|available| frame.available.sample_index < available.sample_index)
            {
                return Err(
                    "selector availability moved backwards within the generation and epoch".into(),
                );
            }
        }
        let mut eligible = Vec::new();
        let mut invalid = None;
        for observation in frame
            .observations
            .iter()
            .filter(|o| o.source_id == self.config.source_id)
        {
            match &observation.state {
                ObservationState::Valid {
                    value: MusicalValue::Oscillation { value },
                } => {
                    let identity = observation.mode_identity.filter(|id| {
                        id.stream_epoch == frame.observation.stream_epoch
                            && id.provider_generation == frame.provider_generation
                    });
                    if !value.valid() || identity.is_none() {
                        invalid = Some("invalid oscillation or identity".to_owned());
                    } else if (self.config.min_hz..=self.config.max_hz)
                        .contains(&value.frequency_hz)
                        && value.confidence >= self.config.min_confidence
                    {
                        eligible.push((identity.unwrap(), value.clone()));
                    }
                }
                ObservationState::Invalid { reason } => invalid = Some(reason.clone()),
                ObservationState::Valid { .. } | ObservationState::Silent => {
                    invalid = Some("temporal selector requires oscillatory evidence".into());
                }
                ObservationState::Missing => {}
            }
        }
        self.last_frame = Some((frame.provider_generation, frame.observation));
        self.last_available = Some(frame.available);
        let outcome = if let Some(reason) = invalid {
            SelectionOutcome::Invalid { reason }
        } else if eligible.is_empty() {
            SelectionOutcome::Missing
        } else if eligible.len() > 1 {
            SelectionOutcome::Ambiguous {
                eligible_count: eligible.len(),
            }
        } else {
            let (identity, value) = eligible.pop().unwrap();
            let outcome = if self.selected == Some(identity) {
                SelectionOutcome::Tracking { identity, value }
            } else if self.ever_selected {
                SelectionOutcome::Reacquired { identity, value }
            } else {
                SelectionOutcome::Acquired { identity, value }
            };
            self.selected = Some(identity);
            self.ever_selected = true;
            return Ok(outcome);
        };
        self.selected = None;
        Ok(outcome)
    }
}
