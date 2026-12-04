//! Opt-in bank of acoustic bands and parallel squared-envelope children.
//!
//! All public output positions use the root PCM clock. A child starts at the
//! first history-ready acoustic output, then consumes every power sample,
//! including zero/weak evidence. Thus its warmup contains only eligible
//! upstream history. No resampling, invented zero history or generic graph is
//! hidden in this composition. Numeric validity does not certify anti-alias
//! protection before/after the nonlinear squared-envelope operation.

use crate::analytic_band::{
    AnalyticBand, AnalyticBandConfig, AnalyticBandDiagnostics, AnalyticBandError,
    AnalyticBandSample,
};
use serde::{Deserialize, Serialize};

pub const ANALYTIC_BANK_VERSION: &str = "analytic-bank/2";

/// V1 configuration used one optional child. Accept that input without
/// changing its numerical meaning; always serialize the canonical V2 array.
fn deserialize_modulation<'de, D>(deserializer: D) -> Result<Vec<AnalyticBandConfig>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Children {
        Many(Vec<AnalyticBandConfig>),
        Legacy(Option<AnalyticBandConfig>),
    }
    Ok(match Children::deserialize(deserializer)? {
        Children::Many(children) => children,
        Children::Legacy(child) => child.into_iter().collect(),
    })
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalyticBankChannelConfig {
    pub acoustic: AnalyticBandConfig,
    /// Ordered parallel children, all consuming the same ready power stream.
    /// Legacy object/null input is accepted as one/zero children.
    #[serde(default, deserialize_with = "deserialize_modulation")]
    pub modulation: Vec<AnalyticBandConfig>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalyticBankConfig {
    pub source_sample_rate: u32,
    /// Stable channel order; reconfiguration starts a new epoch.
    pub channels: Vec<AnalyticBankChannelConfig>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AnalyticBankChannelOutput {
    pub acoustic: Vec<AnalyticBandSample>,
    /// Availability and phase-origin indices are mapped to the ROOT clock.
    /// Child order matches the configuration, even when samples are empty.
    pub modulation: Vec<Vec<AnalyticBandSample>>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AnalyticBankOutput {
    pub stream_epoch: u64,
    pub channels: Vec<AnalyticBankChannelOutput>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AnalyticBankChannelDiagnostics {
    pub acoustic: AnalyticBandDiagnostics,
    /// Debug state in acoustic-output ordinals, NOT root sample positions.
    /// Its internal epoch is not a separate externally supplied stream epoch.
    pub modulation_on_envelope_clock: Vec<AnalyticBandDiagnostics>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AnalyticBankDiagnostics {
    pub version: &'static str,
    pub source_sample_rate: u32,
    pub stream_epoch: u64,
    pub phase_origin_source_frame: Option<u64>,
    pub next_source_frame: Option<u64>,
    pub faulted: bool,
    pub channels: Vec<AnalyticBankChannelDiagnostics>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnalyticBankError {
    InvalidConfig(String),
    Input(AnalyticBandError),
    Processing { channel: usize, message: String },
    AllocationFailed,
    Faulted,
}

impl std::fmt::Display for AnalyticBankError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid analytic-bank config: {message}"),
            Self::Input(error) => error.fmt(f),
            Self::Processing { channel, message } => {
                write!(
                    f,
                    "analytic bank channel {channel}: {message}; reset required"
                )
            }
            Self::AllocationFailed => write!(f, "analytic-bank buffer allocation failed"),
            Self::Faulted => write!(f, "analytic bank is faulted; reset or reconfigure required"),
        }
    }
}

impl std::error::Error for AnalyticBankError {}

struct ChannelState {
    acoustic: AnalyticBand,
    modulation: Vec<AnalyticBand>,
}

/// One root input block advances all channels. Validation errors are atomic.
/// Errors after processing starts discard the entire block's outputs and latch
/// a bank-wide fault; reset/reconfiguration clears all stages before reuse.
pub struct AnalyticBank {
    config: AnalyticBankConfig,
    channels: Vec<ChannelState>,
    stream_epoch: u64,
    origin: Option<u64>,
    next_source_frame: Option<u64>,
    faulted: bool,
}

impl AnalyticBank {
    pub fn new(config: AnalyticBankConfig) -> Result<Self, AnalyticBankError> {
        if config.source_sample_rate == 0 || config.channels.is_empty() {
            return Err(AnalyticBankError::InvalidConfig(
                "positive root rate and at least one channel are required".into(),
            ));
        }
        let mut channels = Vec::new();
        channels
            .try_reserve_exact(config.channels.len())
            .map_err(|_| AnalyticBankError::AllocationFailed)?;
        for (index, channel) in config.channels.iter().enumerate() {
            if channel.acoustic.source_sample_rate != config.source_sample_rate {
                return Err(AnalyticBankError::InvalidConfig(format!(
                    "channel {index} acoustic rate differs from root rate"
                )));
            }
            let acoustic = AnalyticBand::new(channel.acoustic.clone()).map_err(|error| {
                AnalyticBankError::InvalidConfig(format!("channel {index} acoustic: {error}"))
            })?;
            let mut modulation = Vec::new();
            modulation
                .try_reserve_exact(channel.modulation.len())
                .map_err(|_| AnalyticBankError::AllocationFailed)?;
            for (child_index, child) in channel.modulation.iter().enumerate() {
                let divisor = channel.acoustic.decimation;
                if config.source_sample_rate % divisor != 0 {
                    return Err(AnalyticBankError::InvalidConfig(format!(
                        "channel {index} needs an integral acoustic output rate for modulation"
                    )));
                }
                if child.source_sample_rate != config.source_sample_rate / divisor {
                    return Err(AnalyticBankError::InvalidConfig(format!(
                        "channel {index} modulation {child_index} rate differs from acoustic output rate"
                    )));
                }
                modulation.push(AnalyticBand::new(child.clone()).map_err(|error| {
                    AnalyticBankError::InvalidConfig(format!(
                        "channel {index} modulation {child_index}: {error}"
                    ))
                })?);
            }
            channels.push(ChannelState {
                acoustic,
                modulation,
            });
        }
        Ok(Self {
            config,
            channels,
            stream_epoch: 0,
            origin: None,
            next_source_frame: None,
            faulted: false,
        })
    }

    pub fn config(&self) -> &AnalyticBankConfig {
        &self.config
    }

    pub fn diagnostics(&self) -> AnalyticBankDiagnostics {
        AnalyticBankDiagnostics {
            version: ANALYTIC_BANK_VERSION,
            source_sample_rate: self.config.source_sample_rate,
            stream_epoch: self.stream_epoch,
            phase_origin_source_frame: self.origin,
            next_source_frame: self.next_source_frame,
            faulted: self.faulted,
            channels: self
                .channels
                .iter()
                .map(|channel| AnalyticBankChannelDiagnostics {
                    acoustic: channel.acoustic.diagnostics(),
                    modulation_on_envelope_clock: channel
                        .modulation
                        .iter()
                        .map(AnalyticBand::diagnostics)
                        .collect(),
                })
                .collect(),
        }
    }

    pub fn reset(&mut self) -> Result<(), AnalyticBankError> {
        let epoch = self
            .stream_epoch
            .checked_add(1)
            .ok_or(AnalyticBankError::Input(AnalyticBandError::EpochOverflow))?;
        for (index, channel) in self.channels.iter_mut().enumerate() {
            let cleared = channel.acoustic.reset().and_then(|()| {
                for child in &mut channel.modulation {
                    child.reset()?;
                }
                Ok(())
            });
            if let Err(error) = cleared {
                self.faulted = true;
                return Err(AnalyticBankError::Processing {
                    channel: index,
                    message: error.to_string(),
                });
            }
        }
        self.stream_epoch = epoch;
        self.origin = None;
        self.next_source_frame = None;
        self.faulted = false;
        Ok(())
    }

    pub fn reconfigure(&mut self, config: AnalyticBankConfig) -> Result<(), AnalyticBankError> {
        let mut replacement = Self::new(config)?;
        replacement.stream_epoch = self
            .stream_epoch
            .checked_add(1)
            .ok_or(AnalyticBankError::Input(AnalyticBandError::EpochOverflow))?;
        *self = replacement;
        Ok(())
    }

    fn empty_output(&self) -> Result<AnalyticBankOutput, AnalyticBankError> {
        let mut channels = Vec::new();
        channels
            .try_reserve_exact(self.channels.len())
            .map_err(|_| AnalyticBankError::AllocationFailed)?;
        for channel in &self.channels {
            let mut modulation = Vec::new();
            modulation
                .try_reserve_exact(channel.modulation.len())
                .map_err(|_| AnalyticBankError::AllocationFailed)?;
            modulation.resize_with(channel.modulation.len(), Vec::new);
            channels.push(AnalyticBankChannelOutput {
                acoustic: Vec::new(),
                modulation,
            });
        }
        Ok(AnalyticBankOutput {
            stream_epoch: self.stream_epoch,
            channels,
        })
    }

    pub fn ingest(
        &mut self,
        samples: &[f64],
        source_sample_rate: u32,
        source_start_frame: u64,
    ) -> Result<AnalyticBankOutput, AnalyticBankError> {
        if samples.is_empty() {
            return self.empty_output();
        }
        if self.faulted {
            return Err(AnalyticBankError::Faulted);
        }
        if source_sample_rate != self.config.source_sample_rate {
            return Err(AnalyticBankError::Input(AnalyticBandError::RateMismatch {
                expected: self.config.source_sample_rate,
                actual: source_sample_rate,
            }));
        }
        let count = u64::try_from(samples.len())
            .map_err(|_| AnalyticBankError::Input(AnalyticBandError::SourceIndexOverflow))?;
        let end = source_start_frame
            .checked_add(count)
            .ok_or(AnalyticBankError::Input(
                AnalyticBandError::SourceIndexOverflow,
            ))?;
        let gap = match self.next_source_frame {
            Some(expected) if source_start_frame < expected => {
                return Err(AnalyticBankError::Input(AnalyticBandError::Overlap {
                    start: source_start_frame,
                    expected,
                }));
            }
            Some(expected) => source_start_frame > expected,
            None => false,
        };
        if gap && self.stream_epoch == u64::MAX {
            return Err(AnalyticBankError::Input(AnalyticBandError::EpochOverflow));
        }
        if let Some(offset) = samples.iter().position(|sample| !sample.is_finite()) {
            return Err(AnalyticBankError::Input(
                AnalyticBandError::NonFiniteInput {
                    source_sample_index: source_start_frame + offset as u64,
                },
            ));
        }
        // Allocate the public shape before any discontinuity/state mutation.
        let mut output = self.empty_output()?;
        if gap {
            self.reset()?;
        }
        let origin = *self.origin.get_or_insert(source_start_frame);
        output.stream_epoch = self.stream_epoch;
        for (index, (channel, destination)) in self
            .channels
            .iter_mut()
            .zip(&mut output.channels)
            .enumerate()
        {
            let result = Self::process_channel(
                channel,
                samples,
                source_sample_rate,
                source_start_frame,
                origin,
                self.stream_epoch,
            );
            match result {
                Ok(value) => *destination = value,
                Err(message) => {
                    self.faulted = true;
                    return Err(AnalyticBankError::Processing {
                        channel: index,
                        message,
                    });
                }
            }
        }
        self.next_source_frame = Some(end);
        Ok(output)
    }

    fn process_channel(
        channel: &mut ChannelState,
        samples: &[f64],
        source_sample_rate: u32,
        source_start_frame: u64,
        origin: u64,
        epoch: u64,
    ) -> Result<AnalyticBankChannelOutput, String> {
        let mut acoustic = channel
            .acoustic
            .ingest(samples, source_sample_rate, source_start_frame)
            .map_err(|error| error.to_string())?;
        for sample in &mut acoustic {
            sample.stream_epoch = epoch;
        }
        let mut modulation = Vec::new();
        modulation
            .try_reserve_exact(channel.modulation.len())
            .map_err(|_| "child output allocation failed")?;
        modulation.resize_with(channel.modulation.len(), Vec::new);
        if !channel.modulation.is_empty() {
            if let Some(first_ready) = acoustic.iter().position(|sample| sample.history_ready) {
                let eligible = &acoustic[first_ready..];
                let divisor = u64::from(channel.acoustic.config().decimation);
                let phase = u64::from(channel.acoustic.config().decimation_phase);
                let offset = eligible[0]
                    .source_sample_index
                    .checked_sub(origin)
                    .and_then(|value| value.checked_sub(phase))
                    .ok_or("invalid acoustic output identity")?;
                if offset % divisor != 0 {
                    return Err("acoustic output is off its declared grid".into());
                }
                let first_ordinal = offset / divisor;
                let mut powers = Vec::new();
                powers
                    .try_reserve_exact(eligible.len())
                    .map_err(|_| "power buffer allocation failed")?;
                for sample in eligible {
                    if !sample.history_ready {
                        return Err("upstream readiness interrupted inside a segment".into());
                    }
                    // Undefined carrier phase does not invalidate a known zero power.
                    let power = sample.re * sample.re + sample.im * sample.im;
                    if !power.is_finite() {
                        return Err("squared envelope is non-finite".into());
                    }
                    powers.push(power);
                }
                let root_index = |ordinal: u64| -> Result<u64, String> {
                    ordinal
                        .checked_mul(divisor)
                        .and_then(|value| value.checked_add(phase))
                        .and_then(|value| value.checked_add(origin))
                        .ok_or_else(|| "nested source identity overflow".into())
                };
                for (child_index, (child, destination)) in channel
                    .modulation
                    .iter_mut()
                    .zip(&mut modulation)
                    .enumerate()
                {
                    *destination = child
                        .ingest(&powers, child.config().source_sample_rate, first_ordinal)
                        .map_err(|error| format!("modulation {child_index}: {error}"))?;
                    for sample in destination {
                        sample.source_sample_index = root_index(sample.source_sample_index)?;
                        sample.phase_origin_source_frame =
                            root_index(sample.phase_origin_source_frame)?;
                        sample.stream_epoch = epoch;
                    }
                }
            }
        }
        Ok(AnalyticBankChannelOutput {
            acoustic,
            modulation,
        })
    }
}
