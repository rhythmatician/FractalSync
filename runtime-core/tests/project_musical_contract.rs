//! Direct causal timing, C3 reconstruction, and cache contracts. Native project
//! routing/save/export integration is exercised separately in project_rhythm.
use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

use runtime_core::choreography_routing::SignalSample;
use runtime_core::musical_observables::{
    CanonicalAnalysisObservables, ModeIdentity, MusicalObservation, MusicalValue, ObservableFrame,
    ObservationState, Oscillation, SampleStamp, SelectionOutcome, CYCLES_SOURCE,
    MUSICAL_OBSERVABLES_VERSION, RECENT_CYCLES_SOURCE,
};
use runtime_core::project_musical::{
    prepare, recipe_identity, CausalRhythmSource, PreparedRhythm, RhythmSourceConfig,
};
use runtime_core::timebase::{AnalysisTimebase, CANONICAL_HOP_LENGTH, CANONICAL_SAMPLE_RATE};

const RATE: u32 = CANONICAL_SAMPLE_RATE as u32;

fn config() -> RhythmSourceConfig {
    let mut result = RhythmSourceConfig::default();
    result.selector.min_hz = 2.7;
    result.selector.max_hz = 3.3;
    result
}

fn stamp(index: u64) -> SampleStamp {
    SampleStamp {
        sample_rate_hz: RATE,
        stream_epoch: 0,
        sample_index: index,
    }
}

fn frame(observation: u64, available: u64, modes: &[(u64, f64)]) -> ObservableFrame {
    ObservableFrame {
        version: MUSICAL_OBSERVABLES_VERSION.into(),
        observation: stamp(observation),
        available: stamp(available),
        provider_generation: 0,
        observations: modes
            .iter()
            .map(|&(id, phase)| MusicalObservation {
                source_id: CYCLES_SOURCE.into(),
                mode_identity: Some(ModeIdentity {
                    stream_epoch: 0,
                    provider_generation: 0,
                    mode_id: id,
                }),
                state: ObservationState::Valid {
                    value: MusicalValue::Oscillation {
                        value: Oscillation {
                            phase_radians: phase,
                            frequency_hz: 3.0,
                            strength: 0.3,
                            confidence: 0.9,
                            channel_support: 0.5,
                        },
                    },
                },
            })
            .collect(),
    }
}

fn scalar(sample: SignalSample) -> f64 {
    match sample {
        SignalSample::Valid { value } => value,
        SignalSample::Silent => 0.0,
        SignalSample::Invalid { reason } => panic!("{reason}"),
    }
}

fn pcm(rate: u32, seconds: f64) -> Vec<f32> {
    (0..(rate as f64 * seconds) as usize)
        .map(|n| {
            let t = n as f64 / rate as f64;
            ((0.3 + 0.15 * (TAU * 3.0 * t).cos()) * (TAU * 1500.0 * t).cos()) as f32
        })
        .collect()
}

fn fixture() -> &'static (Vec<f32>, PreparedRhythm) {
    static FIXTURE: OnceLock<(Vec<f32>, PreparedRhythm)> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let input = pcm(RATE, 8.0);
        let prepared = prepare(&input, RATE, &config()).unwrap();
        (input, prepared)
    })
}

/// Independent transport partition, same explicitly prescribed reference
/// delivery trace. This does not pretend delivery at block return is invariant.
fn streaming_reference(input: &[f32], rate: u32, chunks: &[usize]) -> CausalRhythmSource {
    streaming_reference_with_config(input, rate, chunks, &config())
}

fn streaming_reference_with_config(
    input: &[f32],
    rate: u32,
    chunks: &[usize],
    config: &RhythmSourceConfig,
) -> CausalRhythmSource {
    let mut timebase = AnalysisTimebase::new();
    let mut provider =
        CanonicalAnalysisObservables::for_source(&config.selector.source_id).unwrap();
    let mut source = CausalRhythmSource::new(config.clone()).unwrap();
    let allowance = (2 * RATE as u64).div_ceil(rate as u64);
    let mut start = 0;
    for &size in chunks.iter().cycle() {
        let end = (start + size).min(input.len());
        for tick in timebase
            .ingest(&input[start..end], rate as usize, start as u64)
            .unwrap()
        {
            let available = stamp(tick.sample_index + allowance);
            source
                .observe(&provider.observe(&tick, available).unwrap())
                .unwrap();
        }
        start = end;
        if start == input.len() {
            break;
        }
    }
    for tick in timebase.flush() {
        let available = stamp(tick.sample_index + allowance);
        source
            .observe(&provider.observe(&tick, available).unwrap())
            .unwrap();
    }
    let media_end = (input.len() as u64 * RATE as u64).div_ceil(rate as u64);
    let canonical = timebase.diagnostics().canonical_sample_index;
    source
        .finish(stamp(canonical.max(media_end) + allowance))
        .unwrap();
    source
}

#[test]
fn normalized_step_matches_the_four_pole_solution_and_preserves_t4_onset() {
    let mut cfg = config();
    cfg.smoothing_time_constant_seconds = 0.125;
    let mut source = CausalRhythmSource::new(cfg).unwrap();
    source.observe(&frame(1024, 6000, &[(1, 0.0)])).unwrap();
    assert_eq!(scalar(source.evaluate(0.125)), 0.0);
    assert_eq!(source.value_and_derivatives(0.125).unwrap(), [0.0; 4]);
    for u in [0.1_f64, 0.5, 1.0, 2.0, 8.0, 40.0] {
        let expected = 1.0 - (-u).exp() * (1.0 + u + u * u / 2.0 + u.powi(3) / 6.0);
        let value = scalar(source.evaluate(0.125 + u * 0.125));
        assert!(
            (value - expected).abs() < 3e-15,
            "u={u}, value={value}, expected={expected}"
        );
    }
    let u = 1e-4_f64;
    let tiny = scalar(source.evaluate(0.125 + u * 0.125));
    assert!(tiny > 0.0, "small C3 onset must not cancel to zero");
    assert!((tiny / (u.powi(4) / 24.0) - 1.0).abs() < 1e-4);
}

#[test]
fn loss_ambiguity_reacquisition_and_eof_preserve_all_four_jets() {
    let mut source = CausalRhythmSource::new(config()).unwrap();
    source.observe(&frame(1024, 6000, &[(1, 0.0)])).unwrap();
    let steps = [
        (2048, 12000, vec![], "missing"),
        (3072, 18000, vec![(2, PI / 2.0)], "reacquired"),
        (4096, 24000, vec![(2, 0.0), (3, PI)], "ambiguous"),
        (5120, 30000, vec![(3, 0.0)], "reacquired"),
    ];
    for (observed, available, modes, expected_status) in steps {
        let time = available as f64 / RATE as f64;
        let before = source.value_and_derivatives(time).unwrap();
        source.observe(&frame(observed, available, &modes)).unwrap();
        let after = source.value_and_derivatives(time).unwrap();
        assert_eq!(before, after, "C3 retarget at {time}");
        let inspection = source.inspection(time).unwrap();
        let status = serde_json::to_value(inspection.selection.unwrap()).unwrap();
        assert_eq!(status["status"], expected_status);
        if expected_status != "reacquired" {
            assert_eq!(inspection.target, 0.0);
        }
    }
    let before = source.value_and_derivatives(0.75).unwrap();
    source.finish(stamp(36000)).unwrap();
    assert_eq!(before, source.value_and_derivatives(0.75).unwrap());
    let ended = source.inspection(0.75).unwrap();
    assert!(ended.ended);
    assert_eq!(ended.target, 0.0);
    assert!(scalar(source.evaluate(1.0)) < scalar(source.evaluate(0.75)));
}

#[test]
fn non_binary_exact_delivery_times_copy_the_executed_jet_without_a_jump() {
    let mut source = CausalRhythmSource::new(config()).unwrap();
    source.observe(&frame(1024, 6001, &[(1, 0.0)])).unwrap();
    for (observed, available, phase) in [(2048, 6739, PI), (3072, 8003, 0.7)] {
        let time = available as f64 / RATE as f64;
        let before = source.value_and_derivatives(time).unwrap();
        source
            .observe(&frame(observed, available, &[(1, phase)]))
            .unwrap();
        assert_eq!(before, source.value_and_derivatives(time).unwrap());
    }

    // Integer evidence identities can remain exact when f64 seconds no
    // longer distinguish neighboring sample times. Refuse such a transition.
    let maximum = 1_u64 << 53;
    let index = ((maximum - 32)..maximum)
        .find(|&n| n as f64 / RATE as f64 == (n + 1) as f64 / RATE as f64)
        .unwrap();
    let mut source = CausalRhythmSource::new(config()).unwrap();
    source.observe(&frame(1024, index, &[(1, 0.0)])).unwrap();
    assert!(source.observe(&frame(2048, index + 1, &[(1, PI)])).is_err());
}

#[test]
fn arbitrary_target_switching_remains_bounded_without_confidence_gain() {
    let cfg = config();
    let tau = cfg.smoothing_time_constant_seconds;
    let mut source = CausalRhythmSource::new(cfg).unwrap();
    for n in 1..80_u64 {
        let availability = 6000 + n * 1536 + (n % 3) * 128;
        let mut input = frame(n * 1024, availability, &[(1, n as f64 * 1.3)]);
        if let ObservationState::Valid {
            value: MusicalValue::Oscillation { value },
        } = &mut input.observations[0].state
        {
            value.confidence = 0.21 + (n % 7) as f64 * 0.1;
        }
        source.observe(&input).unwrap();
        let inspection = source
            .inspection(availability as f64 / RATE as f64)
            .unwrap();
        assert_eq!(inspection.target, 0.5 * (1.0 + (n as f64 * 1.3).cos()));
    }
    for n in 0..1500 {
        let jet = source.value_and_derivatives(n as f64 / 500.0).unwrap();
        assert!(jet.iter().all(|v| v.is_finite()));
        assert!((0.0..=1.0).contains(&jet[0]));
        assert!(jet[1].abs() <= 1.0 / tau);
    }
}

#[test]
fn delayed_and_same_time_delivery_never_rewrite_the_past() {
    let mut source = CausalRhythmSource::new(config()).unwrap();
    source.observe(&frame(1024, 6000, &[(1, 0.0)])).unwrap();
    let times: Vec<_> = (0..128).map(|i| i as f64 / 512.0).collect();
    let prefix: Vec<_> = times
        .iter()
        .map(|&t| source.value_and_derivatives(t).unwrap())
        .collect();
    source.observe(&frame(2048, 12000, &[(1, PI)])).unwrap();
    source
        .observe(&frame(3072, 12000, &[(1, PI / 2.0)]))
        .unwrap();
    for (&t, expected) in times.iter().zip(prefix) {
        assert_eq!(source.value_and_derivatives(t).unwrap(), expected);
    }
    assert_eq!(
        source.inspection(0.25).unwrap().observation,
        Some(stamp(3072))
    );
    assert!((source.inspection(0.25).unwrap().target - 0.5).abs() < 1e-15);
}

#[test]
fn invalid_transport_is_atomic_and_ended_source_cannot_restart() {
    let mut source = CausalRhythmSource::new(config()).unwrap();
    source.observe(&frame(1024, 6000, &[(1, 0.0)])).unwrap();
    let expected = source.inspection(0.2).unwrap();
    assert!(source.observe(&frame(2048, 5999, &[(8, PI)])).is_err());
    assert_eq!(source.inspection(0.2).unwrap(), expected);
    source.observe(&frame(2048, 12000, &[(1, 0.0)])).unwrap();
    assert!(matches!(
        source.inspection(0.25).unwrap().selection,
        Some(SelectionOutcome::Tracking { .. })
    ));
    let mut other_epoch = frame(3072, 14000, &[(1, 0.0)]);
    other_epoch.observation.stream_epoch = 1;
    other_epoch.available.stream_epoch = 1;
    assert!(source.observe(&other_epoch).is_err());
    assert!(source.finish(stamp(11999)).is_err());
    source.finish(stamp(14000)).unwrap();
    assert!(source.finish(stamp(15000)).is_err());
    assert!(source.observe(&frame(3072, 15000, &[(1, 0.0)])).is_err());
    assert!(source.inspection(f64::NAN).is_err());
}

#[test]
fn prepared_media_and_different_pcm_partitions_match_the_same_delivery_trace() {
    let (input, prepared) = fixture();
    let streamed = streaming_reference(input, RATE, &[128, 333, 8192, 1, 4096]);
    let mut selected = 0;
    for n in 0..2600 {
        let t = n as f64 / 300.0;
        assert_eq!(prepared.evaluate(t), streamed.evaluate(t), "time {t}");
        assert_eq!(
            prepared.inspection(t).unwrap(),
            streamed.inspection(t).unwrap()
        );
        if matches!(
            prepared.inspection(t).unwrap().selection,
            Some(SelectionOutcome::Tracking { .. })
        ) {
            selected += 1;
        }
    }
    assert!(selected > 0, "the real PCM fixture must acquire a rhythm");
    assert_eq!(prepared.sample_count(), input.len() / CANONICAL_HOP_LENGTH);
    assert!(prepared.reconstruction_delay_seconds().is_finite());
}

#[test]
fn prepared_prefix_is_independent_of_later_audio_and_terminal_partial_hop() {
    let (input, _) = fixture();
    let split = RATE as usize * 3 + 321;
    let prefix = prepare(&input[..split], RATE, &config()).unwrap();
    let mut changed = input[..split + 1000].to_vec();
    changed[split..].fill(-0.9);
    let full = prepare(&changed, RATE, &config()).unwrap();
    for n in 0..1000 {
        let t = (split as f64 / RATE as f64) * n as f64 / 1000.0;
        assert_eq!(prefix.evaluate(t), full.evaluate(t), "time {t}");
    }
    assert_eq!(prefix.sample_count(), split / CANONICAL_HOP_LENGTH);
}

#[test]
fn resampling_rates_and_sub_hop_recordings_have_no_fabricated_observation() {
    for rate in [8_000, 44_100, 48_000, 96_000, 384_000] {
        let input = pcm(rate, 0.12);
        let prepared = prepare(&input, rate, &config()).unwrap();
        let streamed = streaming_reference(&input, rate, &[1, 313, 2048]);
        for n in 0..180 {
            let t = n as f64 / 1000.0;
            assert_eq!(
                prepared.evaluate(t),
                streamed.evaluate(t),
                "rate {rate}, time {t}"
            );
        }
        let short = prepare(&input[..1], rate, &config()).unwrap();
        assert_eq!(short.sample_count(), 0);
        assert!(short.inspection(0.5).unwrap().ended);
        assert_eq!(short.evaluate(0.5), SignalSample::Silent);
    }
}

#[test]
fn real_cache_round_trip_is_seek_order_independent_and_tampering_is_rejected() {
    let (_, prepared) = fixture();
    let encoded = serde_json::to_string(prepared).unwrap();
    let recovered: PreparedRhythm = serde_json::from_str(&encoded).unwrap();
    recovered.validate().unwrap();
    for n in (0..500).rev() {
        let t = n as f64 / 50.0;
        assert_eq!(
            prepared.value_and_rate(t).unwrap(),
            recovered.value_and_rate(t).unwrap()
        );
    }
    let raw = serde_json::to_value(prepared).unwrap();
    let selected = raw["events"]
        .as_array()
        .unwrap()
        .iter()
        .position(|event| {
            matches!(
                event["selection"]["status"].as_str(),
                Some("acquired" | "tracking" | "reacquired")
            )
        })
        .expect("fixture must contain a selected mode");
    for field in ["frequency_hz", "confidence", "strength", "channel_support"] {
        let mut bad = raw.clone();
        bad["events"][selected]["selection"]["value"][field] = serde_json::json!(-1.0);
        assert!(
            serde_json::from_value::<PreparedRhythm>(bad)
                .unwrap()
                .validate()
                .is_err(),
            "field {field}"
        );
    }
    for field in ["stream_epoch", "provider_generation", "mode_id"] {
        let mut bad = raw.clone();
        bad["events"][selected]["selection"]["identity"][field] =
            serde_json::json!(if field == "mode_id" { 0 } else { 1 });
        assert!(
            serde_json::from_value::<PreparedRhythm>(bad)
                .unwrap()
                .validate()
                .is_err(),
            "field {field}"
        );
    }
    let mut bad = raw.clone();
    bad["events"][selected]["state"][3] = serde_json::json!(0.731);
    assert!(serde_json::from_value::<PreparedRhythm>(bad)
        .unwrap()
        .validate()
        .is_err());
    let mut bad = raw.clone();
    bad["events"][0]["available"]["sample_index"] = serde_json::json!(1024);
    assert!(serde_json::from_value::<PreparedRhythm>(bad)
        .unwrap()
        .validate()
        .is_err());
    let mut bad = raw;
    bad["config"]["smoothing_time_constant_seconds"] = serde_json::json!(0.1);
    assert!(serde_json::from_value::<PreparedRhythm>(bad)
        .unwrap()
        .validate()
        .is_err());
}

#[test]
fn config_and_recipe_reject_unsupported_sources_and_unrepresentable_delay() {
    let original = config();
    let mut changed = original.clone();
    changed.smoothing_time_constant_seconds *= 2.0;
    assert_ne!(
        recipe_identity(&original).unwrap(),
        recipe_identity(&changed).unwrap()
    );
    for invalid in [0.0, f64::NAN, f64::INFINITY, f64::MAX] {
        changed.smoothing_time_constant_seconds = invalid;
        assert!(changed.validate().is_err());
    }
    changed = original.clone();
    changed.selector.source_id = "canonical.compressed-rms".into();
    assert!(changed.validate().is_err());
    changed = original;
    changed.selector.max_hz = 12.0;
    assert!(changed.validate().is_err());
    assert!(prepare(&[], RATE, &config()).is_err());
    assert!(prepare(&[f32::NAN], RATE, &config()).is_err());
    assert!(prepare(&[0.0], 0, &config()).is_err());
}

#[test]
fn recent_profile_is_explicit_and_legacy_recipe_identity_is_preserved() {
    let legacy = RhythmSourceConfig::default();
    assert_eq!(legacy.selector.source_id, CYCLES_SOURCE);
    // Captured before the recent provider existed, in the preserved nine-case
    // baseline. This protects old prepared-cache semantics, not DSP quality.
    assert_eq!(
        recipe_identity(&legacy).unwrap(),
        "2a8a683b6952490f3dd1417200958318ec62f3cf5b1cee74e2909c4081147bc8"
    );
    let original_json = serde_json::to_string(&legacy).unwrap();
    let restored: RhythmSourceConfig = serde_json::from_str(&original_json).unwrap();
    assert_eq!(restored, legacy);
    assert_eq!(serde_json::to_string(&restored).unwrap(), original_json);

    let recent = RhythmSourceConfig::recent();
    assert_eq!(recent.selector.source_id, RECENT_CYCLES_SOURCE);
    recent.validate().unwrap();
    let mut expected = legacy.clone();
    expected.selector.source_id = RECENT_CYCLES_SOURCE.into();
    assert_eq!(recent, expected);
    assert_ne!(
        recipe_identity(&recent).unwrap(),
        recipe_identity(&legacy).unwrap()
    );
    assert_eq!(
        serde_json::from_str::<RhythmSourceConfig>(&serde_json::to_string(&recent).unwrap())
            .unwrap(),
        recent
    );
}

#[test]
fn recent_preparation_uses_its_provider_with_the_same_causal_delivery_contract() {
    let mut recent = config();
    recent.selector.source_id = RECENT_CYCLES_SOURCE.into();
    let input = pcm(RATE, 4.0);
    let prepared = prepare(&input, RATE, &recent).unwrap();
    let streamed = streaming_reference_with_config(&input, RATE, &[97, 4096, 333, 2048], &recent);
    let restored: PreparedRhythm =
        serde_json::from_str(&serde_json::to_string(&prepared).unwrap()).unwrap();
    restored.validate().unwrap();
    let mut selected = false;
    for n in 0..1250 {
        let time = n as f64 / 300.0;
        let inspection = prepared.inspection(time).unwrap();
        assert_eq!(
            inspection,
            streamed.inspection(time).unwrap(),
            "time {time}"
        );
        assert_eq!(inspection, restored.inspection(time).unwrap());
        assert_eq!(prepared.evaluate(time), streamed.evaluate(time));
        selected |= matches!(
            inspection.selection,
            Some(SelectionOutcome::Tracking { .. })
        );
    }
    assert!(
        selected,
        "recent source must consume its own observed modes"
    );
    let mut stale = serde_json::to_value(&prepared).unwrap();
    stale["config"]["selector"]["source_id"] = serde_json::json!(CYCLES_SOURCE);
    assert!(serde_json::from_value::<PreparedRhythm>(stale)
        .unwrap()
        .validate()
        .is_err());
}
