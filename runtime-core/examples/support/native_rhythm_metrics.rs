//! Evaluation-only scoring. No fixture truth enters the runtime selector.
use std::collections::BTreeSet;

use runtime_core::musical_observables::{ModeIdentity, Oscillation, SampleStamp, SelectionOutcome};
use runtime_core::project_musical::RhythmSourceConfig;
use runtime_core::timebase::{CANONICAL_HOP_LENGTH, CANONICAL_SAMPLE_RATE};
use serde::Serialize;

pub const CALIBRATION_START_SECONDS: f64 = 6.0;
pub const CALIBRATION_END_SECONDS: f64 = 12.0;
pub const MIN_CALIBRATION_COUNT: usize = 32;
/// Numerical degeneracy guard, not a perceptual confidence threshold.
pub const MIN_CALIBRATION_RESULTANT: f64 = 1e-6;
pub const CORRECT_FREQUENCY_RELATIVE_TOLERANCE: f64 = 0.05;
pub const SUSTAINED_SECONDS: f64 = 0.5;

#[derive(Clone, Debug, Serialize)]
pub struct TruthComponent {
    pub label: String,
    pub frequency_hz: f64,
    pub phase_radians: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ScoringTick {
    pub observation: SampleStamp,
    pub available: SampleStamp,
    pub selection: SelectionOutcome,
    /// None means unknown truth (external PCM), Some([]) means a controlled
    /// fixture with no active amplitude modulation at this observation time.
    pub truth: Option<Vec<TruthComponent>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ScoringWindow {
    pub label: String,
    pub start_seconds: f64,
    pub end_seconds: f64,
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryCriterion {
    FrequencyCorrect,
    MissingSelection,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecoveryMarker {
    pub label: String,
    pub change_time_seconds: f64,
    pub end_seconds: f64,
    pub criterion: RecoveryCriterion,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct StatusCounts {
    pub selected: usize,
    pub acquired: usize,
    pub tracking: usize,
    pub reacquired: usize,
    pub missing: usize,
    pub ambiguous: usize,
    pub invalid: usize,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct DeliveryOccupancy {
    pub selected_seconds: f64,
    pub missing_seconds: f64,
    pub ambiguous_seconds: f64,
    pub invalid_seconds: f64,
    pub unavailable_seconds: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ErrorSummary {
    pub count: usize,
    pub mean_signed: Option<f64>,
    pub mean_absolute: Option<f64>,
    pub rmse: Option<f64>,
    pub maximum_absolute: Option<f64>,
}

#[derive(Default)]
struct ErrorAccumulator {
    count: usize,
    sum: f64,
    absolute: f64,
    squares: f64,
    maximum: f64,
}
impl ErrorAccumulator {
    fn add(&mut self, error: f64) {
        self.count += 1;
        self.sum += error;
        self.absolute += error.abs();
        self.squares += error * error;
        self.maximum = self.maximum.max(error.abs());
    }
    fn summary(&self) -> ErrorSummary {
        ErrorSummary {
            count: self.count,
            mean_signed: (self.count > 0).then(|| self.sum / self.count as f64),
            mean_absolute: (self.count > 0).then(|| self.absolute / self.count as f64),
            rmse: (self.count > 0).then(|| (self.squares / self.count as f64).sqrt()),
            maximum_absolute: (self.count > 0).then_some(self.maximum),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct PhaseSummary {
    pub count: usize,
    pub wrapped_rmse_radians: Option<f64>,
    pub mean_absolute_wrapped_radians: Option<f64>,
    pub circular_mean_radians: Option<f64>,
    pub resultant_length: Option<f64>,
}

#[derive(Default)]
struct PhaseAccumulator {
    error: ErrorAccumulator,
    cosine: f64,
    sine: f64,
}
impl PhaseAccumulator {
    fn add(&mut self, error: f64) {
        let wrapped = wrap_phase(error);
        self.error.add(wrapped);
        self.cosine += wrapped.cos();
        self.sine += wrapped.sin();
    }
    fn summary(&self) -> PhaseSummary {
        let count = self.error.count;
        let r = (count > 0).then(|| self.cosine.hypot(self.sine) / count as f64);
        PhaseSummary {
            count,
            wrapped_rmse_radians: self.error.summary().rmse,
            mean_absolute_wrapped_radians: self.error.summary().mean_absolute,
            circular_mean_radians: r
                .filter(|r| *r >= MIN_CALIBRATION_RESULTANT)
                .map(|_| self.sine.atan2(self.cosine)),
            resultant_length: r,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Calibration {
    pub start_seconds: f64,
    pub freeze_seconds: f64,
    pub count: usize,
    pub distinct_identity_count: usize,
    pub resultant_length: Option<f64>,
    pub offset_radians: Option<f64>,
    pub unavailable_reason: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct WindowMetrics {
    pub window: ScoringWindow,
    pub opportunities: usize,
    pub status_counts: StatusCounts,
    pub selected_fraction: Option<f64>,
    pub delivery_occupancy: DeliveryOccupancy,
    pub unique_truth_opportunities: usize,
    pub multiple_truth_opportunities: usize,
    /// Known active components exist, but all lie outside the authored range.
    pub no_truth_in_selector_opportunities: usize,
    pub no_active_modulation_opportunities: usize,
    pub unknown_truth_opportunities: usize,
    pub selected_without_active_fixture_modulation: usize,
    pub frequency_correct_selected: usize,
    pub frequency_correct_fraction_of_unique_truth: Option<f64>,
    pub identity_changes: usize,
    pub adjacent_identity_changes: usize,
    pub frequency_error_hz: ErrorSummary,
    pub relative_frequency_error: ErrorSummary,
    pub raw_am_phase_difference: PhaseSummary,
    pub frozen_convention_phase_error: PhaseSummary,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecoveryResult {
    pub marker: RecoveryMarker,
    /// False explicitly means no qualifying confirmation inside the window.
    pub confirmed: bool,
    pub outcome: String,
    pub run_start_observation: Option<SampleStamp>,
    pub run_start_available: Option<SampleStamp>,
    pub confirmation_observation: Option<SampleStamp>,
    pub confirmation_available: Option<SampleStamp>,
    pub confirmation_latency_seconds: Option<f64>,
    /// Identity at confirmation; qualifying frequency selections can change ID.
    pub confirmation_identity: Option<ModeIdentity>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CaseMetrics {
    pub calibration: Calibration,
    pub windows: Vec<WindowMetrics>,
    pub recovery: Vec<RecoveryResult>,
}

pub fn stamp_seconds(stamp: SampleStamp) -> f64 {
    stamp.sample_index as f64 / stamp.sample_rate_hz as f64
}

pub fn wrap_phase(value: f64) -> f64 {
    value.sin().atan2(value.cos())
}

pub fn selected(selection: &SelectionOutcome) -> Option<(ModeIdentity, &Oscillation)> {
    match selection {
        SelectionOutcome::Acquired { identity, value }
        | SelectionOutcome::Tracking { identity, value }
        | SelectionOutcome::Reacquired { identity, value } => Some((*identity, value)),
        _ => None,
    }
}

pub fn unique_truth<'a>(
    tick: &'a ScoringTick,
    config: &RhythmSourceConfig,
) -> Option<&'a TruthComponent> {
    let mut eligible = tick.truth.as_ref()?.iter().filter(|truth| {
        (config.selector.min_hz..=config.selector.max_hz).contains(&truth.frequency_hz)
    });
    let first = eligible.next()?;
    eligible.next().is_none().then_some(first)
}

fn frequency_correct(tick: &ScoringTick, config: &RhythmSourceConfig) -> bool {
    match (selected(&tick.selection), unique_truth(tick, config)) {
        (Some((_, value)), Some(truth)) => {
            (value.frequency_hz / truth.frequency_hz - 1.0).abs()
                <= CORRECT_FREQUENCY_RELATIVE_TOLERANCE
        }
        _ => false,
    }
}

fn calibrate(ticks: &[ScoringTick], config: &RhythmSourceConfig) -> Calibration {
    let mut phase = PhaseAccumulator::default();
    let mut identities = BTreeSet::new();
    for tick in ticks {
        let time = stamp_seconds(tick.observation);
        if !(CALIBRATION_START_SECONDS..CALIBRATION_END_SECONDS).contains(&time)
            || stamp_seconds(tick.available) >= CALIBRATION_END_SECONDS
        {
            continue;
        }
        if let (Some((identity, value)), Some(truth)) =
            (selected(&tick.selection), unique_truth(tick, config))
        {
            phase.add(value.phase_radians - truth.phase_radians);
            identities.insert((
                identity.stream_epoch,
                identity.provider_generation,
                identity.mode_id,
            ));
        }
    }
    let summary = phase.summary();
    let reason = if summary.count < MIN_CALIBRATION_COUNT {
        Some("insufficient_prefix_samples".to_owned())
    } else if summary
        .resultant_length
        .is_none_or(|r| r < MIN_CALIBRATION_RESULTANT)
    {
        Some("degenerate_prefix_resultant".to_owned())
    } else {
        None
    };
    Calibration {
        start_seconds: CALIBRATION_START_SECONDS,
        freeze_seconds: CALIBRATION_END_SECONDS,
        count: summary.count,
        distinct_identity_count: identities.len(),
        resultant_length: summary.resultant_length,
        offset_radians: reason
            .is_none()
            .then_some(summary.circular_mean_radians)
            .flatten(),
        unavailable_reason: reason,
    }
}

/// Integrate the last delivered state, including state delivered before the
/// window. Several records at one availability instant have zero-duration
/// intermediate states; the last one owns the following interval.
pub fn delivery_occupancy(ticks: &[ScoringTick], window: &ScoringWindow) -> DeliveryOccupancy {
    let mut out = DeliveryOccupancy::default();
    let first = ticks
        .first()
        .map_or(window.end_seconds, |tick| stamp_seconds(tick.available));
    out.unavailable_seconds = (first.min(window.end_seconds) - window.start_seconds).max(0.0);
    for (index, tick) in ticks.iter().enumerate() {
        let start = stamp_seconds(tick.available).max(window.start_seconds);
        let end = ticks
            .get(index + 1)
            .map_or(window.end_seconds, |next| stamp_seconds(next.available))
            .min(window.end_seconds);
        let duration = (end - start).max(0.0);
        match &tick.selection {
            SelectionOutcome::Acquired { .. }
            | SelectionOutcome::Tracking { .. }
            | SelectionOutcome::Reacquired { .. } => out.selected_seconds += duration,
            SelectionOutcome::Missing => out.missing_seconds += duration,
            SelectionOutcome::Ambiguous { .. } => out.ambiguous_seconds += duration,
            SelectionOutcome::Invalid { .. } => out.invalid_seconds += duration,
        }
    }
    out
}

fn window_metrics(
    ticks: &[ScoringTick],
    config: &RhythmSourceConfig,
    window: &ScoringWindow,
    calibration: &Calibration,
) -> WindowMetrics {
    let mut counts = StatusCounts::default();
    let mut opportunities = 0;
    let mut unique = 0;
    let mut multiple = 0;
    let mut outside_selector = 0;
    let mut none = 0;
    let mut unknown = 0;
    let mut selected_without = 0;
    let mut correct = 0;
    let mut identity_changes = 0;
    let mut adjacent_changes = 0;
    let mut previous_selected = None;
    let mut previous_tick_selected = None;
    let mut frequency = ErrorAccumulator::default();
    let mut relative_frequency = ErrorAccumulator::default();
    let mut raw_phase = PhaseAccumulator::default();
    let mut frozen_phase = PhaseAccumulator::default();
    for tick in ticks.iter().filter(|tick| {
        (window.start_seconds..window.end_seconds).contains(&stamp_seconds(tick.observation))
    }) {
        opportunities += 1;
        match &tick.selection {
            SelectionOutcome::Acquired { .. } => counts.acquired += 1,
            SelectionOutcome::Tracking { .. } => counts.tracking += 1,
            SelectionOutcome::Reacquired { .. } => counts.reacquired += 1,
            SelectionOutcome::Missing => counts.missing += 1,
            SelectionOutcome::Ambiguous { .. } => counts.ambiguous += 1,
            SelectionOutcome::Invalid { .. } => counts.invalid += 1,
        }
        let current = selected(&tick.selection);
        if let Some((identity, _)) = current {
            counts.selected += 1;
            if previous_selected.is_some_and(|previous| previous != identity) {
                identity_changes += 1;
            }
            if previous_tick_selected.is_some_and(|previous| previous != identity) {
                adjacent_changes += 1;
            }
            previous_selected = Some(identity);
        }
        previous_tick_selected = current.map(|(identity, _)| identity);
        match &tick.truth {
            None => unknown += 1,
            Some(components) if components.is_empty() => {
                none += 1;
                selected_without += usize::from(current.is_some());
            }
            Some(components) => {
                let eligible = components
                    .iter()
                    .filter(|truth| {
                        (config.selector.min_hz..=config.selector.max_hz)
                            .contains(&truth.frequency_hz)
                    })
                    .count();
                if eligible == 1 {
                    unique += 1;
                } else if eligible > 1 {
                    multiple += 1;
                } else {
                    outside_selector += 1;
                }
            }
        }
        if let (Some((_, value)), Some(truth)) = (current, unique_truth(tick, config)) {
            frequency.add(value.frequency_hz - truth.frequency_hz);
            relative_frequency.add(value.frequency_hz / truth.frequency_hz - 1.0);
            raw_phase.add(value.phase_radians - truth.phase_radians);
            correct += usize::from(frequency_correct(tick, config));
            if stamp_seconds(tick.observation) >= CALIBRATION_END_SECONDS {
                if let Some(offset) = calibration.offset_radians {
                    frozen_phase.add(value.phase_radians - truth.phase_radians - offset);
                }
            }
        }
    }
    WindowMetrics {
        window: window.clone(),
        opportunities,
        selected_fraction: (opportunities > 0)
            .then(|| counts.selected as f64 / opportunities as f64),
        status_counts: counts,
        delivery_occupancy: delivery_occupancy(ticks, window),
        unique_truth_opportunities: unique,
        multiple_truth_opportunities: multiple,
        no_truth_in_selector_opportunities: outside_selector,
        no_active_modulation_opportunities: none,
        unknown_truth_opportunities: unknown,
        selected_without_active_fixture_modulation: selected_without,
        frequency_correct_selected: correct,
        frequency_correct_fraction_of_unique_truth: (unique > 0)
            .then(|| correct as f64 / unique as f64),
        identity_changes,
        adjacent_identity_changes: adjacent_changes,
        frequency_error_hz: frequency.summary(),
        relative_frequency_error: relative_frequency.summary(),
        raw_am_phase_difference: raw_phase.summary(),
        frozen_convention_phase_error: frozen_phase.summary(),
    }
}

fn recovery(
    ticks: &[ScoringTick],
    config: &RhythmSourceConfig,
    marker: &RecoveryMarker,
) -> RecoveryResult {
    let mut out = RecoveryResult {
        marker: marker.clone(),
        confirmed: false,
        outcome: "not_observed_in_window".into(),
        run_start_observation: None,
        run_start_available: None,
        confirmation_observation: None,
        confirmation_available: None,
        confirmation_latency_seconds: None,
        confirmation_identity: None,
    };
    let mut run_start: Option<&ScoringTick> = None;
    let mut previous: Option<&ScoringTick> = None;
    for tick in ticks {
        let time = stamp_seconds(tick.observation);
        if time < marker.change_time_seconds {
            continue;
        }
        if time >= marker.end_seconds || stamp_seconds(tick.available) >= marker.end_seconds {
            break;
        }
        let qualifies = match marker.criterion {
            RecoveryCriterion::FrequencyCorrect => frequency_correct(tick, config),
            RecoveryCriterion::MissingSelection => {
                matches!(tick.selection, SelectionOutcome::Missing)
            }
        };
        let identity = selected(&tick.selection).map(|(id, _)| id);
        let continuous = previous.is_some_and(|last| {
            tick.observation.stream_epoch == last.observation.stream_epoch
                && tick
                    .observation
                    .sample_index
                    .checked_sub(last.observation.sample_index)
                    == Some(CANONICAL_HOP_LENGTH as u64)
        });
        if !qualifies {
            run_start = None;
            previous = None;
            continue;
        }
        if !continuous || run_start.is_none() {
            run_start = Some(tick);
        }
        let first = run_start.unwrap();
        // Integer observation distance defines persistence; confirmation uses
        // the actual final delivery stamp. No pre-change observation qualifies.
        if (tick.observation.sample_index - first.observation.sample_index) as f64
            / CANONICAL_SAMPLE_RATE as f64
            >= SUSTAINED_SECONDS
        {
            out.confirmed = true;
            out.outcome = "confirmed".into();
            out.run_start_observation = Some(first.observation);
            out.run_start_available = Some(first.available);
            out.confirmation_observation = Some(tick.observation);
            out.confirmation_available = Some(tick.available);
            out.confirmation_latency_seconds =
                Some(stamp_seconds(tick.available) - marker.change_time_seconds);
            out.confirmation_identity = identity;
            return out;
        }
        previous = Some(tick);
    }
    out
}

pub fn evaluate_metrics(
    ticks: &[ScoringTick],
    config: &RhythmSourceConfig,
    windows: &[ScoringWindow],
    markers: &[RecoveryMarker],
) -> Result<CaseMetrics, String> {
    config.validate()?;
    for window in windows {
        if !window.start_seconds.is_finite()
            || !window.end_seconds.is_finite()
            || window.start_seconds < 0.0
            || window.end_seconds <= window.start_seconds
        {
            return Err("invalid scoring window".into());
        }
    }
    for marker in markers {
        if !marker.change_time_seconds.is_finite()
            || !marker.end_seconds.is_finite()
            || marker.change_time_seconds < 0.0
            || marker.end_seconds <= marker.change_time_seconds
        {
            return Err("invalid recovery window".into());
        }
    }
    for (index, tick) in ticks.iter().enumerate() {
        if tick.observation.sample_rate_hz != CANONICAL_SAMPLE_RATE as u32
            || tick.available.sample_rate_hz != tick.observation.sample_rate_hz
            || tick.available.stream_epoch != tick.observation.stream_epoch
            || tick.available.sample_index < tick.observation.sample_index
        {
            return Err("invalid metric clocks".into());
        }
        if let Some(previous) = index.checked_sub(1).map(|i| &ticks[i]) {
            if tick.observation.stream_epoch != previous.observation.stream_epoch
                || tick.observation.sample_index <= previous.observation.sample_index
                || tick.available.sample_index < previous.available.sample_index
            {
                return Err(
                    "metric trace must preserve one ordered observation/delivery epoch".into(),
                );
            }
        }
        if tick.truth.as_ref().is_some_and(|components| {
            components.iter().any(|truth| {
                truth.label.is_empty()
                    || !truth.frequency_hz.is_finite()
                    || truth.frequency_hz <= 0.0
                    || !truth.phase_radians.is_finite()
            })
        }) {
            return Err("invalid fixture truth".into());
        }
        if selected(&tick.selection).is_some_and(|(identity, value)| {
            identity.stream_epoch != tick.observation.stream_epoch
                || !value.phase_radians.is_finite()
                || !value.frequency_hz.is_finite()
                || value.frequency_hz <= 0.0
        }) {
            return Err("invalid selected metric value".into());
        }
    }
    let calibration = calibrate(ticks, config);
    Ok(CaseMetrics {
        windows: windows
            .iter()
            .map(|window| window_metrics(ticks, config, window, &calibration))
            .collect(),
        recovery: markers
            .iter()
            .map(|marker| recovery(ticks, config, marker))
            .collect(),
        calibration,
    })
}
