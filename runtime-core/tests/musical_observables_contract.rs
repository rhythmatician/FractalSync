//! Contracts for the experimental observable adapter; DSP is the real existing
//! AnalysisTimebase and CycleBank, not a second implementation.
use runtime_core::cycle_bank::{CycleBank, CycleBankConfig, CYCLE_BANK_VERSION};
use runtime_core::features::{BaseFeature, FEATURE_VERSION};
use runtime_core::musical_observables::*;
use runtime_core::timebase::{
    cycle_observation_from_tick, AnalysisTick, AnalysisTimebase, ResetReason, CANONICAL_HOP_LENGTH,
    CANONICAL_SAMPLE_RATE,
};

fn config() -> CycleBankConfig {
    CycleBankConfig {
        f_min_hz: 1.0,
        f_max_hz: 9.0,
        q_cycles: 0.5,
        birth_persistence: 2,
        ..Default::default()
    }
}

fn pcm(seconds: f64) -> Vec<f32> {
    (0..(seconds * CANONICAL_SAMPLE_RATE as f64) as usize)
        .map(|n| {
            let t = n as f64 / CANONICAL_SAMPLE_RATE as f64;
            ((0.3 + 0.15 * (std::f64::consts::TAU * 3.0 * t).cos())
                * (std::f64::consts::TAU * 1500.0 * t).cos()) as f32
        })
        .collect()
}

fn stamp(tick: &AnalysisTick, sample_index: u64) -> SampleStamp {
    SampleStamp {
        sample_rate_hz: CANONICAL_SAMPLE_RATE as u32,
        stream_epoch: tick.stream_epoch,
        sample_index,
    }
}

fn collect(input: &[f32], chunks: &[usize]) -> Vec<(AnalysisTick, SampleStamp)> {
    let mut tb = AnalysisTimebase::new();
    let mut result = Vec::new();
    let mut start = 0;
    for &size in chunks.iter().cycle() {
        let end = (start + size).min(input.len());
        let ticks = tb
            .ingest(&input[start..end], CANONICAL_SAMPLE_RATE, start as u64)
            .unwrap();
        let delivered = tb.diagnostics().canonical_sample_index;
        result.extend(ticks.into_iter().map(|tick| {
            let available = stamp(&tick, delivered);
            (tick, available)
        }));
        start = end;
        if start == input.len() {
            break;
        }
    }
    result
}

fn replay(input: &[f32], chunks: &[usize]) -> Vec<ObservableFrame> {
    let mut provider = CanonicalAnalysisObservables::new(config()).unwrap();
    collect(input, chunks)
        .into_iter()
        .map(|(tick, available)| provider.observe(&tick, available).unwrap())
        .collect()
}

fn assert_evidence_equal(a: &ObservableFrame, b: &ObservableFrame) {
    assert_eq!(a.version, b.version);
    assert_eq!(a.observation, b.observation);
    assert_eq!(a.provider_generation, b.provider_generation);
    assert_eq!(a.observations, b.observations);
}

#[test]
fn adapter_publishes_exact_existing_rms_and_current_modes() {
    let mut provider = CanonicalAnalysisObservables::new(config()).unwrap();
    let mut oracle = CycleBank::new(config());
    let mut current_count = 0;
    let mut missing_count = 0;
    let mut input = pcm(2.5);
    input.resize(input.len() + CANONICAL_SAMPLE_RATE * 3, 0.0);
    for (tick, available) in collect(&input, &[128, 511, 1024]) {
        oracle
            .observe(&cycle_observation_from_tick(&tick).unwrap())
            .unwrap();
        let frame = provider.observe(&tick, available).unwrap();
        let rms = tick.newest_base_feature(BaseFeature::RmsEnergy).unwrap();
        let expected = if rms == 0.0 {
            ObservationState::Silent
        } else {
            ObservationState::Valid {
                value: MusicalValue::Level { value: rms },
            }
        };
        assert_eq!(frame.observations[0].state, expected);
        assert_eq!(frame.available, available);
        for mode in oracle.modes() {
            let record = frame
                .observations
                .iter()
                .find(|o| o.mode_identity.is_some_and(|id| id.mode_id == mode.id))
                .unwrap();
            if mode.missing_observations > 0 {
                missing_count += 1;
                assert_eq!(record.state, ObservationState::Missing);
            } else {
                current_count += 1;
                assert_eq!(
                    record.state,
                    ObservationState::Valid {
                        value: MusicalValue::Oscillation {
                            value: Oscillation {
                                phase_radians: mode.phase,
                                frequency_hz: mode.frequency_hz,
                                strength: mode.strength,
                                confidence: mode.confidence,
                                channel_support: mode.channel_support,
                            }
                        },
                    }
                );
            }
        }
    }
    assert!(
        current_count > 0,
        "fixture must exercise current oscillatory evidence"
    );
    assert!(
        missing_count > 0,
        "fixture must exercise retained coasting modes"
    );
    let descriptors = provider.descriptors();
    assert_eq!(
        descriptors[0].value_type,
        ObservableType::CompressedRmsLevel
    );
    assert!(descriptors[0]
        .provenance
        .iter()
        .any(|p| p.version == FEATURE_VERSION));
    assert!(descriptors[1]
        .provenance
        .iter()
        .any(|p| p.version == CYCLE_BANK_VERSION));
}

#[test]
fn pcm_chunking_changes_delivery_but_never_observed_values() {
    let input = pcm(1.25);
    let small = replay(&input, &[128]);
    let batched = replay(&input, &[7000, 333, 1, 2048]);
    assert_eq!(small.len(), batched.len());
    assert!(small
        .iter()
        .zip(&batched)
        .any(|(a, b)| a.available != b.available));
    for (a, b) in small.iter().zip(&batched) {
        assert_evidence_equal(a, b);
    }
}

#[test]
fn changed_future_and_partial_terminal_block_cannot_change_prefix() {
    let mut input = pcm(1.5);
    let split = 37_321;
    let prefix = replay(&input[..split], &[777]);
    input[split..].fill(-0.8);
    let full = replay(&input, &[128, 4096]);
    for (a, b) in prefix.iter().zip(&full) {
        assert_evidence_equal(a, b);
    }
}

#[test]
fn silence_is_observed_zero_and_absent_cycles_are_missing() {
    let frames = replay(&vec![0.0; CANONICAL_HOP_LENGTH * 5], &[512]);
    let mut selector = TemporalModeSelector::new(selector_config(CYCLES_SOURCE)).unwrap();
    for frame in frames {
        assert_eq!(frame.observations[0].state, ObservationState::Silent);
        assert!(frame
            .observations
            .iter()
            .filter(|o| o.source_id == CYCLES_SOURCE)
            .all(|o| o.state == ObservationState::Missing));
        assert_eq!(selector.select(&frame).unwrap(), SelectionOutcome::Missing);
    }
}

#[test]
fn rejected_stamps_and_ticks_do_not_advance_the_provider() {
    let ticks = collect(&pcm(0.12), &[1024]);
    let mut provider = CanonicalAnalysisObservables::new(config()).unwrap();
    let (tick, available) = &ticks[0];
    for bad in [
        SampleStamp {
            sample_index: tick.sample_index - 1,
            ..*available
        },
        SampleStamp {
            sample_rate_hz: 44_100,
            ..*available
        },
        SampleStamp {
            stream_epoch: available.stream_epoch + 1,
            ..*available
        },
    ] {
        assert!(provider.observe(tick, bad).is_err());
    }
    let mut invalid_tick = tick.clone();
    invalid_tick.cycle_envelopes[0] = f64::NAN;
    assert!(provider.observe(&invalid_tick, *available).is_err());
    let good = provider.observe(tick, *available).unwrap();
    let mut fresh = CanonicalAnalysisObservables::new(config()).unwrap();
    assert_eq!(good, fresh.observe(tick, *available).unwrap());
    assert!(provider.observe(tick, *available).is_err());
    assert!(provider.observe(&ticks[2].0, ticks[2].1).is_err());
    provider.observe(&ticks[1].0, ticks[1].1).unwrap();
}

#[test]
fn provider_reset_and_source_epoch_invalidate_mode_identity_generation() {
    let input = pcm(1.1);
    let ticks = collect(&input, &[1024]);
    let mut provider = CanonicalAnalysisObservables::new(config()).unwrap();
    let first: Vec<_> = ticks
        .iter()
        .map(|(t, a)| provider.observe(t, *a).unwrap())
        .collect();
    provider.reset();
    let repeated: Vec<_> = ticks
        .iter()
        .map(|(t, a)| provider.observe(t, *a).unwrap())
        .collect();
    assert!(repeated[0].provider_generation > first[0].provider_generation);
    let old_ids: Vec<_> = first
        .iter()
        .flat_map(|f| &f.observations)
        .filter_map(|o| o.mode_identity)
        .collect();
    let new_ids: Vec<_> = repeated
        .iter()
        .flat_map(|f| &f.observations)
        .filter_map(|o| o.mode_identity)
        .collect();
    assert!(!old_ids.is_empty());
    assert_eq!(
        old_ids.iter().map(|i| i.mode_id).collect::<Vec<_>>(),
        new_ids.iter().map(|i| i.mode_id).collect::<Vec<_>>()
    );
    assert!(old_ids.iter().zip(&new_ids).all(|(a, b)| a != b));
    let mut tb = AnalysisTimebase::new();
    tb.reset(ResetReason::SourceReplacement);
    let tick = tb
        .ingest(&input[..1024], CANONICAL_SAMPLE_RATE, 0)
        .unwrap()
        .remove(0);
    let frame = provider
        .observe(&tick, stamp(&tick, tick.sample_index))
        .unwrap();
    assert_eq!(frame.observation.stream_epoch, 1);
    assert!(frame.provider_generation > repeated[0].provider_generation);
}

fn selector_config(source: &str) -> TemporalSelectorConfig {
    TemporalSelectorConfig {
        source_id: source.into(),
        min_hz: 1.5,
        max_hz: 3.5,
        min_confidence: 0.5,
    }
}

fn oscillator(id: u64, hz: f64, phase: f64) -> MusicalObservation {
    MusicalObservation {
        source_id: "independent-provider.rhythm".into(),
        mode_identity: Some(ModeIdentity {
            stream_epoch: 0,
            provider_generation: 0,
            mode_id: id,
        }),
        state: ObservationState::Valid {
            value: MusicalValue::Oscillation {
                value: Oscillation {
                    phase_radians: phase,
                    frequency_hz: hz,
                    strength: 0.2,
                    confidence: 0.9,
                    channel_support: 0.5,
                },
            },
        },
    }
}

fn frame(index: u64, observations: Vec<MusicalObservation>) -> ObservableFrame {
    let stamp = SampleStamp {
        sample_rate_hz: 1000,
        stream_epoch: 0,
        sample_index: index,
    };
    ObservableFrame {
        version: MUSICAL_OBSERVABLES_VERSION.into(),
        observation: stamp,
        available: stamp,
        provider_generation: 0,
        observations,
    }
}

#[test]
fn semantic_selector_abstains_on_ambiguity_and_loss_then_marks_reacquisition() {
    let config = selector_config("independent-provider.rhythm");
    let saved = serde_json::to_string(&config).unwrap();
    assert!(!saved.contains("mode_id"));
    let mut selector = TemporalModeSelector::new(serde_json::from_str(&saved).unwrap()).unwrap();
    assert!(matches!(
        selector
            .select(&frame(1, vec![oscillator(4, 2.0, 0.1)]))
            .unwrap(),
        SelectionOutcome::Acquired { .. }
    ));
    assert!(matches!(
        selector
            .select(&frame(2, vec![oscillator(4, 2.0, 0.2)]))
            .unwrap(),
        SelectionOutcome::Tracking { .. }
    ));
    assert_eq!(
        selector
            .select(&frame(
                3,
                vec![oscillator(4, 2.0, 0.3), oscillator(8, 3.0, -0.4)]
            ))
            .unwrap(),
        SelectionOutcome::Ambiguous { eligible_count: 2 }
    );
    assert_eq!(
        selector.select(&frame(4, vec![])).unwrap(),
        SelectionOutcome::Missing
    );
    match selector
        .select(&frame(5, vec![oscillator(9, 2.0, -2.8)]))
        .unwrap()
    {
        SelectionOutcome::Reacquired { identity, value } => {
            assert_eq!(identity.mode_id, 9);
            assert_eq!(value.phase_radians, -2.8, "no invented phase stitching");
            assert_eq!(value.strength, 0.2, "confidence is not a gain");
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(
        selector
            .select(&frame(6, vec![oscillator(9, 6.0, 0.4)]))
            .unwrap(),
        SelectionOutcome::Missing
    );
}

#[test]
fn selector_rejects_scalar_sources_invalid_values_and_stale_identities() {
    let mut selector =
        TemporalModeSelector::new(selector_config("independent-provider.rhythm")).unwrap();
    let mut scalar = oscillator(4, 2.0, 0.0);
    scalar.state = ObservationState::Valid {
        value: MusicalValue::Level { value: 0.4 },
    };
    assert!(matches!(
        selector.select(&frame(1, vec![scalar])).unwrap(),
        SelectionOutcome::Invalid { .. }
    ));
    let mut stale = frame(2, vec![oscillator(4, 2.0, 0.0)]);
    stale.provider_generation = 1;
    assert!(matches!(
        selector.select(&stale).unwrap(),
        SelectionOutcome::Invalid { .. }
    ));
    let mut invalid = oscillator(4, 2.0, f64::NAN);
    invalid.mode_identity.as_mut().unwrap().provider_generation = 1;
    let mut next = frame(3, vec![invalid]);
    next.provider_generation = 1;
    assert!(matches!(
        selector.select(&next).unwrap(),
        SelectionOutcome::Invalid { .. }
    ));
    assert!(selector.select(&next).is_err());
}

#[test]
fn selector_rejects_regressing_delivery_without_advancing_selection_or_observation() {
    let mut selector =
        TemporalModeSelector::new(selector_config("independent-provider.rhythm")).unwrap();
    let mut original = frame(10, vec![oscillator(4, 2.0, 0.5)]);
    original.available.sample_index = 100;
    assert!(matches!(
        selector.select(&original).unwrap(),
        SelectionOutcome::Acquired { .. }
    ));
    let regressed = frame(11, vec![oscillator(8, 2.0, -1.0)]);
    assert!(selector.select(&regressed).is_err());

    // The rejected observation has not consumed index 11 or replaced mode 4.
    let mut corrected = frame(11, vec![oscillator(4, 2.0, 0.7)]);
    corrected.available.sample_index = 100;
    assert!(matches!(
        selector.select(&corrected).unwrap(),
        SelectionOutcome::Tracking { identity, .. } if identity.mode_id == 4
    ));
}

#[test]
fn generation_change_reacquires_reused_id_instead_of_continuing_old_phase() {
    let mut selector =
        TemporalModeSelector::new(selector_config("independent-provider.rhythm")).unwrap();
    let mut original = frame(10, vec![oscillator(1, 2.0, 0.5)]);
    original.available.sample_index = 100;
    selector.select(&original).unwrap();
    let mut restarted = frame(1, vec![oscillator(1, 2.0, -1.7)]);
    restarted.provider_generation = 1;
    restarted.observations[0]
        .mode_identity
        .as_mut()
        .unwrap()
        .provider_generation = 1;
    assert!(matches!(
        selector.select(&restarted).unwrap(),
        SelectionOutcome::Reacquired { .. }
    ));
    assert!(selector.select(&original).is_err());
}

#[test]
fn typed_records_round_trip_without_clipping_large_compressed_rms() {
    let frames = replay(&vec![4.0; CANONICAL_HOP_LENGTH * 5], &[1024]);
    let last = frames.last().unwrap();
    match last.observations[0].state {
        ObservationState::Valid {
            value: MusicalValue::Level { value },
        } => assert!(value > 1.0),
        ref other => panic!("unexpected {other:?}"),
    }
    let encoded = serde_json::to_string(last).unwrap();
    assert_eq!(
        *last,
        serde_json::from_str::<ObservableFrame>(&encoded).unwrap()
    );
}
