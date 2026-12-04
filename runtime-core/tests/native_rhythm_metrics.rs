//! Analytic scoring oracles for the native rhythmic-source characterization.
//! These exercise metric semantics without tuning or replaying the DSP.

#[path = "../examples/support/native_rhythm_metrics.rs"]
mod evaluation;

use evaluation::{
    delivery_occupancy, evaluate_metrics, wrap_phase, RecoveryCriterion, RecoveryMarker,
    ScoringTick, ScoringWindow, TruthComponent,
};
use runtime_core::musical_observables::{ModeIdentity, Oscillation, SampleStamp, SelectionOutcome};
use runtime_core::project_musical::RhythmSourceConfig;
use runtime_core::timebase::{CANONICAL_HOP_LENGTH, CANONICAL_SAMPLE_RATE};
use std::f64::consts::{PI, TAU};

const HOP: u64 = CANONICAL_HOP_LENGTH as u64;

fn seconds(hop: u64) -> f64 {
    (hop * HOP) as f64 / CANONICAL_SAMPLE_RATE as f64
}

fn stamp(hop: u64) -> SampleStamp {
    SampleStamp {
        sample_rate_hz: CANONICAL_SAMPLE_RATE as u32,
        stream_epoch: 0,
        sample_index: hop * HOP,
    }
}

fn config() -> RhythmSourceConfig {
    let mut config = RhythmSourceConfig::default();
    config.selector.min_hz = 1.5;
    config.selector.max_hz = 3.5;
    config
}

fn truth(hop: u64, hz: f64, label: &str) -> TruthComponent {
    TruthComponent {
        label: label.into(),
        frequency_hz: hz,
        phase_radians: TAU * hz * seconds(hop),
    }
}

fn sample(
    hop: u64,
    delay_hops: u64,
    identity: u64,
    frequency_hz: f64,
    phase_offset: f64,
    confidence: f64,
) -> ScoringTick {
    let reference = truth(hop, 2.0, "two_hz");
    ScoringTick {
        observation: stamp(hop),
        available: stamp(hop + delay_hops),
        selection: SelectionOutcome::Tracking {
            identity: ModeIdentity {
                stream_epoch: 0,
                provider_generation: 0,
                mode_id: identity,
            },
            value: Oscillation {
                phase_radians: wrap_phase(reference.phase_radians + phase_offset),
                frequency_hz,
                strength: 0.1,
                confidence,
                channel_support: 1.0 / 6.0,
            },
        },
        truth: Some(vec![reference]),
    }
}

fn prefix(offset: impl Fn(u64) -> f64) -> Vec<ScoringTick> {
    // 280 evenly weighted canonical observations strictly inside [6,12).
    (282..562)
        .map(|hop| sample(hop, 0, 1, 2.0, offset(hop), 0.8))
        .collect()
}

fn window(label: &str, start: u64, end: u64) -> ScoringWindow {
    ScoringWindow {
        label: label.into(),
        start_seconds: seconds(start),
        end_seconds: seconds(end),
    }
}

fn marker(start: u64, end: u64, criterion: RecoveryCriterion) -> RecoveryMarker {
    RecoveryMarker {
        label: "known_change".into(),
        change_time_seconds: seconds(start),
        end_seconds: seconds(end),
        criterion,
    }
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1.0e-11,
        "expected {expected:.16}, got {actual:.16}"
    );
}

#[test]
fn wrapped_phase_retains_small_errors_across_the_branch_cut() {
    close(wrap_phase(PI + 0.125), -PI + 0.125);
    close(wrap_phase(-PI - 0.125), PI - 0.125);
    close(wrap_phase(6.0 * TAU + 0.375), 0.375);
    close(wrap_phase(-8.0 * TAU - 0.625), -0.625);
    close(wrap_phase((PI - 0.02) - (-PI + 0.03)), -0.05);
    close(wrap_phase((-PI + 0.02) - (PI - 0.03)), 0.05);
}

#[test]
fn prefix_uses_equal_circular_weights_and_never_refits_to_held_out_phase() {
    let mut ticks: Vec<_> = (282..562)
        .map(|hop| {
            if hop % 2 == 0 {
                sample(hop, 0, 1, 2.0, 0.0, 1.0)
            } else {
                sample(hop, 0, 2, 2.0, PI / 2.0, 0.2)
            }
        })
        .collect();
    let original = evaluate_metrics(&ticks, &config(), &[], &[]).unwrap();
    assert_eq!(original.calibration.count, 280);
    assert_eq!(original.calibration.distinct_identity_count, 2);
    close(original.calibration.offset_radians.unwrap(), PI / 4.0);
    close(
        original.calibration.resultant_length.unwrap(),
        1.0 / 2.0_f64.sqrt(),
    );

    ticks.extend((600..650).map(|hop| sample(hop, 0, 9, 2.0, -PI / 2.0, 1.0)));
    let extended =
        evaluate_metrics(&ticks, &config(), &[window("held_out", 600, 650)], &[]).unwrap();
    assert_eq!(
        serde_json::to_value(original.calibration).unwrap(),
        serde_json::to_value(&extended.calibration).unwrap()
    );
    let held_out = &extended.windows[0];
    assert_eq!(held_out.frozen_convention_phase_error.count, 50);
    close(
        held_out
            .frozen_convention_phase_error
            .wrapped_rmse_radians
            .unwrap(),
        3.0 * PI / 4.0,
    );
}

#[test]
fn late_delivered_prefix_evidence_is_excluded_even_when_observed_before_freeze() {
    let mut ticks = prefix(|_| 0.0);
    let late = ticks.last_mut().unwrap();
    late.available = stamp(570); // Observation 11.968s, delivery 12.16s.
    if let SelectionOutcome::Tracking { value, .. } = &mut late.selection {
        value.phase_radians = wrap_phase(value.phase_radians + PI / 2.0);
    }
    ticks.push(sample(600, 0, 2, 2.0, PI, 0.8));
    let result = evaluate_metrics(&ticks, &config(), &[], &[]).unwrap();
    assert_eq!(result.calibration.count, 279);
    assert_eq!(result.calibration.distinct_identity_count, 1);
    close(result.calibration.offset_radians.unwrap(), 0.0);
}

#[test]
fn circular_prefix_handles_the_branch_cut_and_rejects_antipodal_degeneracy() {
    let branch = prefix(|hop| if hop % 2 == 0 { PI - 0.1 } else { -PI + 0.1 });
    let calibrated = evaluate_metrics(&branch, &config(), &[], &[]).unwrap();
    close(calibrated.calibration.offset_radians.unwrap().abs(), PI);
    close(
        calibrated.calibration.resultant_length.unwrap(),
        0.1_f64.cos(),
    );

    let mut degenerate = prefix(|hop| if hop % 2 == 0 { 0.0 } else { PI });
    degenerate.push(sample(600, 0, 1, 3.0, 0.0, 0.8));
    let result =
        evaluate_metrics(&degenerate, &config(), &[window("test", 600, 601)], &[]).unwrap();
    assert!(result.calibration.offset_radians.is_none());
    assert_eq!(
        result.calibration.unavailable_reason.as_deref(),
        Some("degenerate_prefix_resultant")
    );
    assert_eq!(result.windows[0].frequency_error_hz.count, 1);
    close(result.windows[0].frequency_error_hz.rmse.unwrap(), 1.0);
    assert_eq!(result.windows[0].frozen_convention_phase_error.count, 0);
    assert!(result.windows[0]
        .frozen_convention_phase_error
        .wrapped_rmse_radians
        .is_none());
}

#[test]
fn coverage_keeps_abstentions_and_error_scores_keep_incorrect_selected_values() {
    let mut ticks: Vec<_> = (600..606)
        .map(|hop| sample(hop, 0, 1, 2.0, 0.0, 0.8))
        .collect();
    let SelectionOutcome::Tracking { identity, value } = ticks[0].selection.clone() else {
        unreachable!()
    };
    ticks[0].selection = SelectionOutcome::Acquired { identity, value };
    if let SelectionOutcome::Tracking { value, .. } = &mut ticks[1].selection {
        value.frequency_hz = 3.0;
        value.confidence = 0.2;
    }
    let SelectionOutcome::Tracking {
        identity,
        mut value,
    } = ticks[2].selection.clone()
    else {
        unreachable!()
    };
    value.frequency_hz = 2.5;
    ticks[2].selection = SelectionOutcome::Reacquired { identity, value };
    ticks[3].selection = SelectionOutcome::Missing;
    ticks[4].selection = SelectionOutcome::Ambiguous { eligible_count: 2 };
    ticks[5].selection = SelectionOutcome::Invalid {
        reason: "controlled invalid evidence".into(),
    };
    let result = evaluate_metrics(&ticks, &config(), &[window("all", 600, 606)], &[]).unwrap();
    let scored = &result.windows[0];
    assert_eq!(scored.opportunities, 6);
    assert_eq!(scored.unique_truth_opportunities, 6);
    assert_eq!(scored.status_counts.selected, 3);
    assert_eq!(scored.status_counts.acquired, 1);
    assert_eq!(scored.status_counts.tracking, 1);
    assert_eq!(scored.status_counts.reacquired, 1);
    assert_eq!(scored.status_counts.missing, 1);
    assert_eq!(scored.status_counts.ambiguous, 1);
    assert_eq!(scored.status_counts.invalid, 1);
    close(scored.selected_fraction.unwrap(), 0.5);
    assert_eq!(scored.frequency_correct_selected, 1);
    close(
        scored.frequency_correct_fraction_of_unique_truth.unwrap(),
        1.0 / 6.0,
    );
    assert_eq!(scored.frequency_error_hz.count, 3);
    close(
        scored.frequency_error_hz.rmse.unwrap(),
        (1.25_f64 / 3.0).sqrt(),
    );
    close(
        scored.relative_frequency_error.rmse.unwrap(),
        (0.3125_f64 / 3.0).sqrt(),
    );
}

#[test]
fn broad_two_component_truth_has_no_arbitrary_nearest_phase_or_frequency_target() {
    let mut tick = sample(600, 0, 1, 2.0, 0.0, 0.8);
    tick.truth
        .as_mut()
        .unwrap()
        .push(truth(600, 3.0, "three_hz"));
    let broad =
        evaluate_metrics(&[tick.clone()], &config(), &[window("both", 600, 601)], &[]).unwrap();
    let scored = &broad.windows[0];
    assert_eq!(scored.opportunities, 1);
    assert_eq!(scored.status_counts.selected, 1);
    assert_eq!(scored.multiple_truth_opportunities, 1);
    assert_eq!(scored.unique_truth_opportunities, 0);
    assert_eq!(scored.frequency_error_hz.count, 0);
    assert!(scored.frequency_error_hz.rmse.is_none());
    assert_eq!(scored.raw_am_phase_difference.count, 0);

    let narrow = evaluate_metrics(
        &[tick],
        &RhythmSourceConfig::default(),
        &[window("low_only", 600, 601)],
        &[],
    )
    .unwrap();
    assert_eq!(narrow.windows[0].unique_truth_opportunities, 1);
    assert_eq!(narrow.windows[0].frequency_error_hz.count, 1);
    close(narrow.windows[0].frequency_error_hz.rmse.unwrap(), 0.0);
}

#[test]
fn unknown_truth_and_controlled_absence_remain_distinct() {
    let mut absent = sample(600, 0, 1, 2.0, 0.0, 0.8);
    absent.truth = Some(vec![]);
    let mut unknown = sample(601, 0, 1, 2.0, 0.0, 0.8);
    unknown.truth = None;
    let result = evaluate_metrics(
        &[absent, unknown],
        &config(),
        &[window("absence_and_unknown", 600, 602)],
        &[],
    )
    .unwrap();
    let scored = &result.windows[0];
    assert_eq!(scored.opportunities, 2);
    assert_eq!(scored.status_counts.selected, 2);
    assert_eq!(scored.no_active_modulation_opportunities, 1);
    assert_eq!(scored.selected_without_active_fixture_modulation, 1);
    assert_eq!(scored.unknown_truth_opportunities, 1);
    assert_eq!(scored.frequency_error_hz.count, 0);
    assert_eq!(scored.raw_am_phase_difference.count, 0);
}

#[test]
fn known_active_truth_outside_selector_has_its_own_accounting_category() {
    let mut tick = sample(600, 0, 1, 2.0, 0.0, 0.8);
    tick.truth = Some(vec![truth(600, 3.0, "outside_selector")]);
    let result = evaluate_metrics(
        &[tick],
        &RhythmSourceConfig::default(),
        &[window("outside_selector", 600, 601)],
        &[],
    )
    .unwrap();
    let scored = &result.windows[0];
    assert_eq!(scored.no_truth_in_selector_opportunities, 1);
    assert_eq!(scored.no_active_modulation_opportunities, 0);
    assert_eq!(scored.unknown_truth_opportunities, 0);
    assert_eq!(scored.selected_without_active_fixture_modulation, 0);
    assert_eq!(scored.frequency_error_hz.count, 0);
    assert_eq!(
        scored.unique_truth_opportunities
            + scored.multiple_truth_opportunities
            + scored.no_truth_in_selector_opportunities
            + scored.no_active_modulation_opportunities
            + scored.unknown_truth_opportunities,
        scored.opportunities
    );
}

#[test]
fn recovery_excludes_pre_change_observations_and_reports_actual_delivery_confirmation() {
    let ticks: Vec<_> = (90..140)
        .map(|hop| sample(hop, 12, 1, 2.0, 0.0, 0.8))
        .collect();
    let result = evaluate_metrics(
        &ticks,
        &config(),
        &[],
        &[marker(100, 160, RecoveryCriterion::FrequencyCorrect)],
    )
    .unwrap();
    let recovery = &result.recovery[0];
    assert!(recovery.confirmed);
    assert_eq!(recovery.run_start_observation, Some(stamp(100)));
    assert_eq!(recovery.run_start_available, Some(stamp(112)));
    // 24 canonical intervals span 0.512s; 23 span only 0.490666...s.
    assert_eq!(recovery.confirmation_observation, Some(stamp(124)));
    assert_eq!(recovery.confirmation_available, Some(stamp(136)));
    close(recovery.confirmation_latency_seconds.unwrap(), seconds(36));
}

#[test]
fn correct_frequency_identity_churn_does_not_reset_frequency_recovery() {
    let ticks: Vec<_> = (100..125)
        .map(|hop| sample(hop, 2, 1 + hop % 2, 2.0, 0.0, 0.8))
        .collect();
    let result = evaluate_metrics(
        &ticks,
        &config(),
        &[window("changing_ids", 100, 125)],
        &[marker(100, 140, RecoveryCriterion::FrequencyCorrect)],
    )
    .unwrap();
    assert!(result.recovery[0].confirmed);
    assert_eq!(result.recovery[0].confirmation_available, Some(stamp(126)));
    assert_eq!(result.windows[0].adjacent_identity_changes, 24);
}

#[test]
fn missing_ambiguity_incorrect_frequency_and_missing_hop_each_break_recovery() {
    for interruption in 0..4 {
        let mut ticks: Vec<_> = (100..150)
            .map(|hop| sample(hop, 3, 1, 2.0, 0.0, 0.8))
            .collect();
        match interruption {
            0 => ticks[24].selection = SelectionOutcome::Missing,
            1 => ticks[24].selection = SelectionOutcome::Ambiguous { eligible_count: 2 },
            2 => {
                if let SelectionOutcome::Tracking { value, .. } = &mut ticks[24].selection {
                    value.frequency_hz = 2.11; // Exceeds the declared 5% tolerance.
                }
            }
            _ => {
                ticks.remove(24);
            }
        }
        let result = evaluate_metrics(
            &ticks,
            &config(),
            &[],
            &[marker(100, 170, RecoveryCriterion::FrequencyCorrect)],
        )
        .unwrap();
        let recovery = &result.recovery[0];
        assert!(recovery.confirmed, "interruption {interruption}");
        assert_eq!(recovery.run_start_observation, Some(stamp(125)));
        assert_eq!(recovery.confirmation_observation, Some(stamp(149)));
        assert_eq!(recovery.confirmation_available, Some(stamp(152)));
    }
}

#[test]
fn unconfirmed_recovery_and_ambiguous_loss_are_reported_as_unobserved() {
    let short: Vec<_> = (100..124)
        .map(|hop| sample(hop, 0, 1, 2.0, 0.0, 0.8))
        .collect();
    let result = evaluate_metrics(
        &short,
        &config(),
        &[],
        &[marker(100, 130, RecoveryCriterion::FrequencyCorrect)],
    )
    .unwrap();
    let recovery = &result.recovery[0];
    assert!(!recovery.confirmed);
    assert!(recovery.confirmation_latency_seconds.is_none());
    assert!(recovery.confirmation_available.is_none());

    let mut ambiguity: Vec<_> = (100..130)
        .map(|hop| sample(hop, 0, 1, 2.0, 0.0, 0.8))
        .collect();
    for tick in &mut ambiguity {
        tick.selection = SelectionOutcome::Ambiguous { eligible_count: 2 };
    }
    let missing = evaluate_metrics(
        &ambiguity,
        &config(),
        &[],
        &[marker(100, 140, RecoveryCriterion::MissingSelection)],
    )
    .unwrap();
    assert!(!missing.recovery[0].confirmed);
}

#[test]
fn off_interval_occupancy_integrates_held_delivery_state_before_window_start() {
    let mut ticks: Vec<_> = (99..106)
        .map(|hop| sample(hop, 1, 1, 2.0, 0.0, 0.8))
        .collect();
    // Delivery100..103 selected;103..105 missing;105..106 selected.
    for index in [3, 4, 6] {
        ticks[index].selection = SelectionOutcome::Missing;
    }
    for tick in &mut ticks {
        tick.truth = Some(vec![]);
    }
    let result = evaluate_metrics(
        &ticks,
        &config(),
        &[window("zero_pcm_interval", 101, 106)],
        &[],
    )
    .unwrap();
    let scored = &result.windows[0];
    // The selected delivery at100 is already held when the interval begins.
    close(scored.delivery_occupancy.selected_seconds, seconds(3));
    close(scored.delivery_occupancy.missing_seconds, seconds(2));
    close(scored.delivery_occupancy.unavailable_seconds, 0.0);
    close(scored.delivery_occupancy.selected_seconds / seconds(5), 0.6);
    // Observation-count coverage is a different clock and is not occupancy.
    assert_eq!(scored.opportunities, 5);
    assert_eq!(scored.selected_without_active_fixture_modulation, 2);
    close(scored.selected_fraction.unwrap(), 0.4);
}

#[test]
fn simultaneous_deliveries_have_zero_duration_until_the_last_state() {
    let mut first = sample(1, 9, 1, 2.0, 0.0, 0.8);
    first.selection = SelectionOutcome::Acquired {
        identity: ModeIdentity {
            stream_epoch: 0,
            provider_generation: 0,
            mode_id: 1,
        },
        value: Oscillation {
            phase_radians: 0.0,
            frequency_hz: 2.0,
            strength: 0.1,
            confidence: 0.8,
            channel_support: 1.0 / 6.0,
        },
    };
    let mut same_time = sample(2, 8, 1, 2.0, 0.0, 0.8);
    same_time.selection = SelectionOutcome::Missing;
    let mut later = sample(3, 9, 1, 2.0, 0.0, 0.8);
    later.selection = SelectionOutcome::Ambiguous { eligible_count: 2 };
    let occupancy =
        delivery_occupancy(&[first, same_time, later], &window("delivery_batch", 9, 13));
    close(occupancy.unavailable_seconds, seconds(1));
    close(occupancy.selected_seconds, 0.0);
    close(occupancy.missing_seconds, seconds(2));
    close(occupancy.ambiguous_seconds, seconds(1));
}
