//! Finite, causal input support for already observed CycleBank candidates.
//!
//! This helper does not find frequencies or choose a winning mode. It qualifies
//! each current candidate against recent directional-rise input, using only the
//! phases that candidate actually supplied at past observations. Retained
//! recursive state alone therefore cannot supply the measured input support.
//! The partial fit is a deterministic model diagnostic, not a probability.

use crate::cycle_bank::{CycleBankConfig, CycleMode};
use crate::timebase::{CANONICAL_HOP_LENGTH, CANONICAL_SAMPLE_RATE};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;

pub const TEMPORAL_SUPPORT_VERSION: &str = "temporal-support/1";
pub const TEMPORAL_SUPPORT_WINDOW_CYCLES: f64 = 3.0;
pub const TEMPORAL_SUPPORT_MIN_PARTIAL_FIT: f64 = 0.25;
pub const TEMPORAL_SUPPORT_MAX_MODES: usize = 8;
pub const TEMPORAL_SUPPORT_MAX_CHANNELS: usize = 6;
pub const TEMPORAL_SUPPORT_MAX_HISTORY: usize = 4096;

// Columns are individually normalized before rank-revealing pivoted MGS.
// These are conditioning policies, not audio levels or statistical confidence.
const NUISANCE_RANK_FLOOR: f64 = 1e-6;
const TARGET_IDENTIFIABILITY_FLOOR: f64 = 0.01;
const MIN_RESIDUAL_DOF: usize = 2;
const MIN_REDUCED_ENERGY: f64 = 1e-30;
const DT: f64 = CANONICAL_HOP_LENGTH as f64 / CANONICAL_SAMPLE_RATE as f64;

/// Complete policy for cache identity and reproducible characterization.
pub fn temporal_support_recipe(config: &CycleBankConfig) -> Value {
    json!({
        "version": TEMPORAL_SUPPORT_VERSION,
        "window_cycles": TEMPORAL_SUPPORT_WINDOW_CYCLES,
        "window_samples": "ceil(window_cycles / (current_frequency_hz * canonical_hop_seconds))",
        "window_bounds": "exclusive start boundary through inclusive end boundary; one input per canonical hop",
        "canonical_sample_rate_hz": CANONICAL_SAMPLE_RATE,
        "canonical_hop_samples": CANONICAL_HOP_LENGTH,
        "phase_basis": "cos/sin of past observed phases for the same mode ID; no backward extrapolation or future refit",
        "missing_phase_policy": "target unavailable; nuisance mode omitted unless its complete requested history is observed",
        "nuisance_basis": "DC plus complete-history current candidate phase pairs",
        "nuisance_factorization": "column-normalized pivoted modified Gram-Schmidt with two-pass reorthogonalization",
        "nuisance_normalized_residual_norm_floor": NUISANCE_RANK_FLOOR,
        "target_min_singular_value_over_sqrt_half_samples": TARGET_IDENTIFIABILITY_FLOOR,
        "minimum_residual_degrees_of_freedom": MIN_RESIDUAL_DOF,
        "minimum_reduced_residual_energy": MIN_REDUCED_ENERGY,
        "amplitude_units": "unchanged canonical directional-rise units",
        "minimum_component_amplitude": 2.0 * config.weak_threshold,
        "minimum_partial_r_squared": TEMPORAL_SUPPORT_MIN_PARTIAL_FIT,
        "partial_fit": "(RSS_without_target - RSS_with_target) / RSS_without_target, per channel",
        "channel_policy": "at least one channel independently passes both amplitude and partial fit",
        "maximum_modes": TEMPORAL_SUPPORT_MAX_MODES,
        "maximum_channels": TEMPORAL_SUPPORT_MAX_CHANNELS,
        "maximum_history_hops": TEMPORAL_SUPPORT_MAX_HISTORY,
        "configured_maximum_modes": config.max_modes,
        "configured_minimum_frequency_hz": config.f_min_hz,
        "configured_maximum_frequency_hz": config.f_max_hz,
        "not_statistical_probability": true,
        "exact_zero_rms_veto": "adapter-owned; this helper receives temporal input only",
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporalSupportStatus {
    Supported,
    BelowEvidenceThreshold,
    MissingObservation,
    InsufficientInputHistory,
    InsufficientPhaseHistory,
    InsufficientDegreesOfFreedom,
    UnidentifiableTarget,
    NumericalFailure,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalChannelSupport {
    pub channel_index: usize,
    /// Amplitude of the fitted real cosine/sine pair, in rise-input units.
    pub amplitude: f64,
    /// Conditional improvement after removing all retained nuisance columns.
    pub partial_r_squared: f64,
    pub supported: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemporalSupportDiagnostic {
    pub mode_id: u64,
    pub status: TemporalSupportStatus,
    /// Actual input samples present in this requested window.
    pub sample_count: usize,
    pub required_sample_count: usize,
    /// Exclusive boundary preceding the first included input sample.
    pub window_start_sample: Option<u64>,
    pub window_end_sample: u64,
    pub observed_phase_sample_count: usize,
    pub nuisance_mode_ids: Vec<u64>,
    pub nuisance_rank: Option<usize>,
    pub residual_dof: Option<usize>,
    /// Smallest residualized target singular value / sqrt(sample_count / 2).
    pub target_identifiability: Option<f64>,
    pub target_condition: Option<f64>,
    pub channels: Vec<TemporalChannelSupport>,
}

impl TemporalSupportDiagnostic {
    pub fn is_supported(&self) -> bool {
        self.status == TemporalSupportStatus::Supported
    }
}

struct SupportFrame {
    sample_index: u64,
    channels: Vec<f64>,
    // Missing/free-running modes deliberately do not enter this history.
    phases: Vec<(u64, f64)>,
}

impl SupportFrame {
    fn phase(&self, mode_id: u64) -> Option<f64> {
        self.phases
            .iter()
            .find(|(id, _)| *id == mode_id)
            .map(|(_, phase)| *phase)
    }
}

/// Bounded history for one canonical stream epoch and provider generation.
///
/// The caller resets this helper on either identity boundary. First input may
/// use any sample boundary >= one hop, including clocks above 2^53. Subsequent
/// inputs must be exactly one integer canonical hop apart. Invalid input is
/// rejected before mutation. The adapter owns the separate exact-zero RMS veto.
///
/// At most 4096 input hops, six scalar channels and eight observed phase/ID
/// pairs per hop are retained (2250 hops for the default minimum frequency).
/// Each of at most eight targets factors no more than fifteen nuisance columns
/// on its own finite window. With N window samples, M modes and C channels,
/// storage is O(N * (M + C)) and a full observation costs O(N * M^3 + N * M^2 * C).
/// These are resource bounds; they do not promise a live processing deadline.
pub struct TemporalSupport {
    f_min_hz: f64,
    f_max_hz: f64,
    max_modes: usize,
    min_amplitude: f64,
    history_limit: usize,
    history: VecDeque<SupportFrame>,
    channel_count: Option<usize>,
}

impl TemporalSupport {
    pub fn new(config: &CycleBankConfig) -> Result<Self, String> {
        if !config.f_min_hz.is_finite()
            || !config.f_max_hz.is_finite()
            || config.f_min_hz <= 0.0
            || config.f_max_hz < config.f_min_hz
            || config.f_max_hz >= 0.5 / DT
        {
            return Err(
                "temporal support requires a finite positive frequency range below hop Nyquist"
                    .into(),
            );
        }
        if config.max_modes == 0 || config.max_modes > TEMPORAL_SUPPORT_MAX_MODES {
            return Err(
                "temporal support supports one through eight simultaneous candidates".into(),
            );
        }
        let min_amplitude = 2.0 * config.weak_threshold;
        if !min_amplitude.is_finite() || min_amplitude <= 0.0 {
            return Err("temporal support requires a finite positive weak threshold".into());
        }
        let required = window_count(config.f_min_hz);
        if required > TEMPORAL_SUPPORT_MAX_HISTORY {
            return Err(
                "temporal support frequency range exceeds its 4096-hop history bound".into(),
            );
        }
        Ok(Self {
            f_min_hz: config.f_min_hz,
            f_max_hz: config.f_max_hz,
            max_modes: config.max_modes,
            min_amplitude,
            history_limit: required,
            history: VecDeque::with_capacity(required),
            channel_count: None,
        })
    }

    pub fn reset(&mut self) {
        self.history.clear();
        self.channel_count = None;
    }

    pub fn observe(
        &mut self,
        sample_index: u64,
        channels: &[f64],
        modes: &[CycleMode],
    ) -> Result<Vec<TemporalSupportDiagnostic>, String> {
        self.validate(sample_index, channels, modes)?;
        self.channel_count = Some(channels.len());
        self.history.push_back(SupportFrame {
            sample_index,
            channels: channels.to_vec(),
            phases: modes
                .iter()
                .filter(|mode| mode.missing_observations == 0)
                .map(|mode| (mode.id, mode.phase))
                .collect(),
        });
        if self.history.len() > self.history_limit {
            self.history.pop_front();
        }
        Ok(modes.iter().map(|mode| self.qualify(mode, modes)).collect())
    }

    fn validate(
        &self,
        sample_index: u64,
        channels: &[f64],
        modes: &[CycleMode],
    ) -> Result<(), String> {
        let hop = CANONICAL_HOP_LENGTH as u64;
        if sample_index < hop
            || self
                .history
                .back()
                .is_some_and(|last| last.sample_index.checked_add(hop) != Some(sample_index))
        {
            return Err("temporal support requires contiguous integer canonical hop boundaries; reset on epoch changes".into());
        }
        if channels.is_empty()
            || channels.len() > TEMPORAL_SUPPORT_MAX_CHANNELS
            || self
                .channel_count
                .is_some_and(|count| count != channels.len())
            || channels
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err("temporal support requires one through six finite nonnegative channels with a stable schema".into());
        }
        if modes.len() > self.max_modes {
            return Err("temporal support candidate count exceeds the configured maximum".into());
        }
        for (index, mode) in modes.iter().enumerate() {
            if !mode.frequency_hz.is_finite()
                || !(self.f_min_hz..=self.f_max_hz).contains(&mode.frequency_hz)
                || !mode.phase.is_finite()
                || modes[..index].iter().any(|other| other.id == mode.id)
            {
                return Err("temporal support requires unique mode IDs, finite observed phases and frequencies inside its configured range".into());
            }
        }
        Ok(())
    }

    fn qualify(&self, mode: &CycleMode, modes: &[CycleMode]) -> TemporalSupportDiagnostic {
        let required = window_count(mode.frequency_hz);
        let skip = self.history.len().saturating_sub(required);
        let frames: Vec<_> = self.history.iter().skip(skip).collect();
        let mut diagnostic = TemporalSupportDiagnostic {
            mode_id: mode.id,
            status: TemporalSupportStatus::InsufficientInputHistory,
            sample_count: frames.len(),
            required_sample_count: required,
            window_start_sample: frames
                .first()
                .and_then(|frame| frame.sample_index.checked_sub(CANONICAL_HOP_LENGTH as u64)),
            window_end_sample: self
                .history
                .back()
                .expect("observe stored a frame")
                .sample_index,
            observed_phase_sample_count: frames
                .iter()
                .filter(|frame| frame.phase(mode.id).is_some())
                .count(),
            nuisance_mode_ids: Vec::new(),
            nuisance_rank: None,
            residual_dof: None,
            target_identifiability: None,
            target_condition: None,
            channels: Vec::new(),
        };
        if mode.missing_observations > 0 {
            diagnostic.status = TemporalSupportStatus::MissingObservation;
            return diagnostic;
        }
        if frames.len() < required {
            return diagnostic;
        }
        if diagnostic.observed_phase_sample_count < required {
            diagnostic.status = TemporalSupportStatus::InsufficientPhaseHistory;
            return diagnostic;
        }

        let mut nuisance_columns = vec![vec![1.0; required]];
        for other in modes
            .iter()
            .filter(|other| other.id != mode.id && other.missing_observations == 0)
        {
            let phases: Option<Vec<f64>> =
                frames.iter().map(|frame| frame.phase(other.id)).collect();
            if let Some(phases) = phases {
                diagnostic.nuisance_mode_ids.push(other.id);
                nuisance_columns.push(phases.iter().map(|phase| phase.cos()).collect());
                nuisance_columns.push(phases.iter().map(|phase| phase.sin()).collect());
            }
        }
        let basis = nuisance_span(nuisance_columns);
        diagnostic.nuisance_rank = Some(basis.len());
        let dof = required.saturating_sub(basis.len() + 2);
        diagnostic.residual_dof = Some(dof);
        if dof < MIN_RESIDUAL_DOF {
            diagnostic.status = TemporalSupportStatus::InsufficientDegreesOfFreedom;
            return diagnostic;
        }
        let phases: Vec<_> = frames
            .iter()
            .map(|frame| {
                frame
                    .phase(mode.id)
                    .expect("complete phase history checked")
            })
            .collect();
        let mut cosine: Vec<_> = phases.iter().map(|phase| phase.cos()).collect();
        let mut sine: Vec<_> = phases.iter().map(|phase| phase.sin()).collect();
        residualize(&mut cosine, &basis);
        residualize(&mut sine, &basis);
        let cc = dot(&cosine, &cosine);
        let cs = dot(&cosine, &sine);
        let ss = dot(&sine, &sine);
        let largest = 0.5 * (cc + ss + (cc - ss).hypot(2.0 * cs));
        let determinant = cc.mul_add(ss, -cs * cs).max(0.0);
        let smallest = if largest > 0.0 {
            determinant / largest
        } else {
            0.0
        };
        let identifiability = (smallest / (0.5 * required as f64)).sqrt();
        diagnostic.target_identifiability = Some(identifiability);
        diagnostic.target_condition = (smallest > 0.0)
            .then(|| (largest / smallest).sqrt())
            .filter(|condition| condition.is_finite());
        if !identifiability.is_finite() || identifiability < TARGET_IDENTIFIABILITY_FLOOR {
            diagnostic.status = TemporalSupportStatus::UnidentifiableTarget;
            return diagnostic;
        }

        for channel in 0..self
            .channel_count
            .expect("observe established channel schema")
        {
            let mut residual: Vec<_> = frames.iter().map(|frame| frame.channels[channel]).collect();
            residualize(&mut residual, &basis);
            let reduced_energy = dot(&residual, &residual);
            let yc = dot(&residual, &cosine);
            let ys = dot(&residual, &sine);
            let cosine_coefficient = (ss * yc - cs * ys) / determinant;
            let sine_coefficient = (cc * ys - cs * yc) / determinant;
            let amplitude = cosine_coefficient.hypot(sine_coefficient);
            for ((value, c), s) in residual.iter_mut().zip(&cosine).zip(&sine) {
                *value -= cosine_coefficient * c + sine_coefficient * s;
            }
            let full_energy = dot(&residual, &residual);
            let partial = if reduced_energy > MIN_REDUCED_ENERGY {
                ((reduced_energy - full_energy) / reduced_energy).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if !amplitude.is_finite()
                || !reduced_energy.is_finite()
                || !full_energy.is_finite()
                || !partial.is_finite()
            {
                diagnostic.status = TemporalSupportStatus::NumericalFailure;
                diagnostic.channels.clear();
                return diagnostic;
            }
            diagnostic.channels.push(TemporalChannelSupport {
                channel_index: channel,
                amplitude,
                partial_r_squared: partial,
                supported: amplitude >= self.min_amplitude
                    && partial >= TEMPORAL_SUPPORT_MIN_PARTIAL_FIT,
            });
        }
        diagnostic.status = if diagnostic.channels.iter().any(|channel| channel.supported) {
            TemporalSupportStatus::Supported
        } else {
            TemporalSupportStatus::BelowEvidenceThreshold
        };
        diagnostic
    }
}

fn window_count(frequency_hz: f64) -> usize {
    (TEMPORAL_SUPPORT_WINDOW_CYCLES / (frequency_hz * DT)).ceil() as usize
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn residualize(vector: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for column in basis {
            let projection = dot(vector, column);
            for (value, coordinate) in vector.iter_mut().zip(column) {
                *value -= projection * coordinate;
            }
        }
    }
}

/// Only the nuisance span is needed. Near-dependent nuisance identities do not
/// cause a global failure: target identifiability is checked after projection.
fn nuisance_span(mut columns: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    for column in &mut columns {
        let norm = dot(column, column).sqrt();
        if norm > 0.0 {
            for value in column {
                *value /= norm;
            }
        }
    }
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(columns.len());
    while !columns.is_empty() {
        let (pivot, norm_squared) = columns
            .iter()
            .enumerate()
            .map(|(index, column)| (index, dot(column, column)))
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .expect("nonempty columns");
        if norm_squared.sqrt() <= NUISANCE_RANK_FLOOR {
            break;
        }
        let mut column = columns.remove(pivot);
        residualize(&mut column, &basis);
        let norm = dot(&column, &column).sqrt();
        if norm <= NUISANCE_RANK_FLOOR {
            continue;
        }
        for value in &mut column {
            *value /= norm;
        }
        for remaining in &mut columns {
            // Reorthogonalization against the new vector prevents tiny
            // dependent columns being mistaken for independent evidence.
            for _ in 0..2 {
                let projection = dot(remaining, &column);
                for (value, coordinate) in remaining.iter_mut().zip(&column) {
                    *value -= projection * coordinate;
                }
            }
        }
        basis.push(column);
    }
    basis
}
