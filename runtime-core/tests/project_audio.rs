use std::collections::BTreeMap;

use runtime_core::choreography_routing::{Authored, Bounds, Interpolation, Key, SignalSample};
use runtime_core::project::{Band, CompiledAuthored, DspAutomation, SourceProvider};
use runtime_core::project_audio::{
    prepare, prepare_for_project, PreparedAudio, PROJECT_AUDIO_VERSION,
};
use runtime_core::project_spline::{EndpointContinuation, JetNode, Spline, SplineCoordinate};
use runtime_core::project_transport::{AutomationClock, CompiledTransport, ProjectTransport};
use runtime_core::timebase::{CANONICAL_HOP_LENGTH, CANONICAL_SAMPLE_RATE};

fn provider(band: Band) -> SourceProvider {
    SourceProvider::AudioRms {
        asset_id: "test-audio".into(),
        band,
        low_hz: 180.0,
        high_hz: 1_600.0,
        rms_window_seconds: 0.045,
        normalization_gain: 2.0,
        automation: BTreeMap::new(),
    }
}

fn tone(rate: u32, seconds: f64, hz: f64) -> Vec<f32> {
    (0..(rate as f64 * seconds) as usize)
        .map(|i| (0.3 * (std::f64::consts::TAU * hz * i as f64 / rate as f64).sin()) as f32)
        .collect()
}

fn value(sample: SignalSample) -> f64 {
    match sample {
        SignalSample::Valid { value } => value,
        SignalSample::Silent => 0.0,
        SignalSample::Invalid { reason } => panic!("unexpected invalid audio: {reason}"),
    }
}

fn transport() -> CompiledTransport {
    CompiledTransport::compile(&ProjectTransport::default()).unwrap()
}

fn automate(source: &mut SourceProvider, key: &str, control: DspAutomation) {
    let SourceProvider::AudioRms { automation, .. } = source else {
        panic!("expected RMS")
    };
    automation.insert(key.into(), control);
}

fn control(min: f64, max: f64, values: &[(f64, f64)]) -> DspAutomation {
    DspAutomation {
        bounds: Bounds { min, max },
        authored: Authored::Envelope {
            interpolation: Interpolation::Septic,
            keys: values
                .iter()
                .enumerate()
                .map(|(i, &(time, value))| Key {
                    id: format!("control-{i}"),
                    time,
                    value,
                })
                .collect(),
            fallback: None,
        },
    }
}

#[test]
fn silence_and_eof_are_finite_and_explicit() {
    let silence = prepare(&vec![0.0; 48_001], 48_000, &provider(Band::Low)).unwrap();
    assert_eq!(silence.duration_seconds(), 48_001.0 / 48_000.0);
    for t in [0.0, 0.01, 0.5, 1.0, 1.1, 1_000.0] {
        assert_eq!(silence.evaluate(t), SignalSample::Silent);
    }
    assert!(matches!(
        silence.evaluate(f64::NAN),
        SignalSample::Invalid { .. }
    ));
    assert!(matches!(
        silence.evaluate(-0.1),
        SignalSample::Invalid { .. }
    ));

    let voiced = prepare(&tone(48_000, 1.0, 80.0), 48_000, &provider(Band::Low)).unwrap();
    assert!(value(voiced.evaluate(0.5)) > 0.1);
    assert_eq!(voiced.evaluate(1.1), SignalSample::Silent);
    assert_eq!(voiced.evaluate(5.0), SignalSample::Silent);
}

#[test]
fn native_rate_crossover_separates_bands_without_recording_normalization() {
    let low_pcm = tone(44_100, 1.0, 80.0);
    let high_pcm = tone(44_100, 1.0, 3_200.0);
    let low_low = prepare(&low_pcm, 44_100, &provider(Band::Low)).unwrap();
    let low_high = prepare(&low_pcm, 44_100, &provider(Band::High)).unwrap();
    let high_low = prepare(&high_pcm, 44_100, &provider(Band::Low)).unwrap();
    let high_high = prepare(&high_pcm, 44_100, &provider(Band::High)).unwrap();
    assert!(value(low_low.evaluate(0.8)) > 20.0 * value(low_high.evaluate(0.8)));
    assert!(value(high_high.evaluate(0.8)) > 20.0 * value(high_low.evaluate(0.8)));
    for cache in [&low_low, &low_high, &high_low, &high_high] {
        assert!(cache.sample_count() < 50);
        cache.validate().unwrap();
    }
}

#[test]
fn prepared_prefix_does_not_depend_on_future_audio_or_terminal_flush() {
    for rate in [8_000, 44_100, 48_000, 96_000] {
        let mut full = tone(rate, 0.6, 110.0);
        // A changed, much louder suffix must not renormalize the quiet prefix.
        let split = (rate as f64 * 0.277) as usize;
        for sample in &mut full[split..] {
            *sample *= 10.0;
        }
        let prefix = prepare(&full[..split], rate, &provider(Band::Low)).unwrap();
        let whole = prepare(&full, rate, &provider(Band::Low)).unwrap();
        let end = split as f64 / rate as f64;
        for i in 0..=300 {
            let t = end * i as f64 / 300.0;
            assert_eq!(prefix.evaluate(t), whole.evaluate(t), "rate {rate}, t={t}");
        }
    }
}

#[test]
fn observation_cannot_affect_the_previous_hop() {
    let hop = CANONICAL_HOP_LENGTH as f64 / CANONICAL_SAMPLE_RATE as f64;
    let pcm = vec![0.5_f32; CANONICAL_HOP_LENGTH * 4];
    let prepared = prepare(&pcm, CANONICAL_SAMPLE_RATE as u32, &provider(Band::Low)).unwrap();
    let first_available = hop + 2.0 / CANONICAL_SAMPLE_RATE as f64;
    assert_eq!(prepared.evaluate(0.0), SignalSample::Silent);
    assert_eq!(prepared.evaluate(first_available), SignalSample::Silent);
    assert!(value(prepared.evaluate(first_available + hop / 2.0)) > 0.0);
    assert_eq!(prepared.reconstruction_delay_seconds(), first_available);
}

#[test]
fn caches_round_trip_and_seek_order_cannot_change_values() {
    let original = prepare(&tone(44_100, 0.7, 700.0), 44_100, &provider(Band::Mid)).unwrap();
    let text = serde_json::to_string(&original).unwrap();
    assert!(text.contains(PROJECT_AUDIO_VERSION));
    let restored: PreparedAudio = serde_json::from_str(&text).unwrap();
    restored.validate().unwrap();
    assert_eq!(original, restored);
    for t in [0.6, 0.1, 0.3, 0.0, 0.69, 0.2, 1.0] {
        assert_eq!(original.evaluate(t), restored.evaluate(t));
    }
    let mut invalid: serde_json::Value = serde_json::from_str(&text).unwrap();
    invalid["version"] = "project-rms/999".into();
    let invalid: PreparedAudio = serde_json::from_value(invalid).unwrap();
    assert!(invalid.validate().is_err());
}

#[test]
fn invalid_pcm_and_settings_are_refused() {
    let source = provider(Band::Low);
    assert!(prepare(&[], 48_000, &source).is_err());
    assert!(prepare(&[f32::NAN], 48_000, &source).is_err());
    assert!(prepare(&[0.1], 0, &source).is_err());
    assert!(prepare(&[0.1], 500_000, &source).is_err());
    assert!(prepare(
        &[0.1],
        48_000,
        &SourceProvider::Authored {
            value: Authored::Constant { value: 0.5 }
        }
    )
    .is_err());
    let mut invalid = source;
    if let SourceProvider::AudioRms {
        normalization_gain, ..
    } = &mut invalid
    {
        *normalization_gain = -1.0;
    }
    assert!(prepare(&[0.1], 48_000, &invalid).is_err());
}

#[test]
fn constant_recipe_controls_match_static_preparation_exactly() {
    let original = provider(Band::Mid);
    let mut automated = original.clone();
    for (key, value, min, max) in [
        ("low_hz", 180.0, 100.0, 300.0),
        ("high_hz", 1600.0, 1000.0, 3000.0),
        ("normalization_gain", 2.0, 0.0, 4.0),
    ] {
        automate(
            &mut automated,
            key,
            DspAutomation {
                bounds: Bounds { min, max },
                authored: Authored::Constant { value },
            },
        );
    }
    let pcm = tone(44_100, 0.6, 700.0);
    let expected = prepare(&pcm, 44_100, &original).unwrap();
    let actual = prepare_for_project(&pcm, 44_100, &automated, &transport(), 1.0).unwrap();
    assert_eq!(expected, actual);
    assert!(prepare(&pcm, 44_100, &automated)
        .unwrap_err()
        .contains("transport"));
}

#[test]
fn calibration_uses_observation_time_before_causal_reconstruction() {
    let mut baseline = provider(Band::Low);
    if let SourceProvider::AudioRms {
        normalization_gain, ..
    } = &mut baseline
    {
        *normalization_gain = 1.0;
    }
    let gain = control(0.0, 2.0, &[(0.0, 0.0), (0.3, 0.0), (0.7, 2.0), (1.0, 2.0)]);
    let mut automated = baseline.clone();
    automate(&mut automated, "normalization_gain", gain.clone());
    let pcm = tone(48_000, 1.0, 80.0);
    let clock = transport();
    let reference = prepare(&pcm, 48_000, &baseline).unwrap();
    let prepared = prepare_for_project(&pcm, 48_000, &automated, &clock, 1.0).unwrap();
    let authored = CompiledAuthored::compile(&gain.authored, &gain.bounds, 1.0, &clock).unwrap();
    let hop = CANONICAL_HOP_LENGTH as f64 / CANONICAL_SAMPLE_RATE as f64;
    let allowance = 2.0 / 48_000.0;
    for observation in [5, 20, 25, 40] {
        let observed_at = observation as f64 * hop;
        let target_reached_at = observed_at + allowance + hop;
        let calibrated_once = value(reference.evaluate(target_reached_at));
        let g = authored.evaluate(observed_at, &clock).unwrap();
        // Invert the gain-1 bounded response, then apply the expected gain.
        let expected = 1.0 - (1.0 - calibrated_once).powf(g);
        let actual = value(prepared.evaluate(target_reached_at));
        assert!(
            (actual - expected).abs() < 1e-12,
            "observation {observation}"
        );
    }
    assert_eq!(prepared.evaluate(0.25), SignalSample::Silent);
    assert!(value(prepared.evaluate(0.8)) > value(reference.evaluate(0.8)));
}

#[test]
fn cutoff_automation_changes_the_filter_and_keeps_prefix_and_seek_deterministic() {
    let mut source = provider(Band::Low);
    if let SourceProvider::AudioRms { low_hz, .. } = &mut source {
        *low_hz = 80.0;
    }
    let static_source = source.clone();
    automate(
        &mut source,
        "low_hz",
        control(
            80.0,
            1200.0,
            &[(0.0, 80.0), (0.2, 80.0), (1.0, 1200.0), (2.0, 1200.0)],
        ),
    );
    let mut pcm = tone(44_100, 2.0, 600.0);
    let split = (0.735 * 44_100.0) as usize;
    let clock = transport();
    let prefix = prepare_for_project(&pcm[..split], 44_100, &source, &clock, 2.0).unwrap();
    for sample in &mut pcm[split..] {
        *sample *= 1.5;
    }
    let whole = prepare_for_project(&pcm, 44_100, &source, &clock, 2.0).unwrap();
    for t in [0.1, 0.7, 0.2, 0.6, 0.0, 0.72, 0.3] {
        assert_eq!(prefix.evaluate(t), whole.evaluate(t), "t={t}");
    }
    let static_filter = prepare(&pcm, 44_100, &static_source).unwrap();
    assert!(value(whole.evaluate(1.5)) > 20.0 * value(static_filter.evaluate(1.5)));
    let restored: PreparedAudio =
        serde_json::from_str(&serde_json::to_string(&whole).unwrap()).unwrap();
    restored.validate().unwrap();
    for t in [1.8, 0.1, 0.7, 1.2, 0.0] {
        assert_eq!(whole.evaluate(t), restored.evaluate(t));
    }
}

#[test]
fn score_authored_recipe_uses_the_project_tempo_without_changing_the_audio_clock() {
    let spline = Spline {
        time_coordinate: AutomationClock::ScoreQuarterNotes,
        coordinate: SplineCoordinate::Linear,
        continuation: EndpointContinuation::Hold,
        nodes: [(0.0, 0.0), (2.0, 2.0)]
            .into_iter()
            .enumerate()
            .map(|(index, (time, value))| JetNode {
                id: format!("gain-{index}"),
                time,
                value,
                velocity: 0.0,
                acceleration: 0.0,
                jerk: 0.0,
            })
            .collect(),
    };
    let mut source = provider(Band::Low);
    automate(
        &mut source,
        "normalization_gain",
        DspAutomation {
            bounds: Bounds { min: 0.0, max: 2.0 },
            authored: Authored::Spline {
                spline: spline.clone(),
            },
        },
    );
    let pcm = tone(48_000, 2.0, 80.0);
    let fast = prepare_for_project(&pcm, 48_000, &source, &transport(), 2.0).unwrap();
    let mut slow_map = ProjectTransport::default();
    slow_map.tempo_changes[0].quarter_notes_per_minute = 60.0;
    let slow_clock = CompiledTransport::compile(&slow_map).unwrap();
    let slow = prepare_for_project(&pcm, 48_000, &source, &slow_clock, 2.0).unwrap();
    assert!(value(fast.evaluate(0.8)) > 2.0 * value(slow.evaluate(0.8)));
    let mut equivalent = spline;
    equivalent.time_coordinate = AutomationClock::SongSeconds;
    for node in &mut equivalent.nodes {
        node.time /= 2.0;
    }
    automate(
        &mut source,
        "normalization_gain",
        DspAutomation {
            bounds: Bounds { min: 0.0, max: 2.0 },
            authored: Authored::Spline { spline: equivalent },
        },
    );
    let seconds = prepare_for_project(&pcm, 48_000, &source, &slow_clock, 2.0).unwrap();
    assert_eq!(fast.sample_count(), slow.sample_count());
    for t in [0.1, 0.3, 0.6, 0.9, 1.3, 1.7] {
        assert!((value(fast.evaluate(t)) - value(seconds.evaluate(t))).abs() < 1e-12);
    }
}

#[test]
fn media_after_project_end_holds_the_recipe_endpoint() {
    let mut source = provider(Band::Low);
    automate(
        &mut source,
        "normalization_gain",
        control(0.0, 2.0, &[(0.0, 0.0), (0.5, 2.0)]),
    );
    let pcm = tone(48_000, 1.0, 80.0);
    let automated = prepare_for_project(&pcm, 48_000, &source, &transport(), 0.5).unwrap();
    let constant = prepare(&pcm, 48_000, &provider(Band::Low)).unwrap();
    assert_eq!(automated.evaluate(0.8), constant.evaluate(0.8));
    assert!(value(automated.evaluate(0.2)) < value(constant.evaluate(0.2)));
}

#[test]
fn unsafe_or_static_recipe_automation_is_refused_before_preparation() {
    let clock = transport();
    let pcm = tone(48_000, 0.1, 80.0);
    let mut source = provider(Band::Low);
    automate(
        &mut source,
        "rms_window_seconds",
        control(0.01, 0.1, &[(0.0, 0.045)]),
    );
    assert!(prepare_for_project(&pcm, 48_000, &source, &clock, 1.0)
        .unwrap_err()
        .contains("static"));
    source = provider(Band::Low);
    // Both individual curves stay in range, but these declared ranges cannot
    // certify that the two cutoff trajectories never cross between samples.
    automate(
        &mut source,
        "low_hz",
        control(100.0, 1800.0, &[(0.0, 180.0)]),
    );
    assert!(prepare_for_project(&pcm, 48_000, &source, &clock, 1.0)
        .unwrap_err()
        .contains("upper bound"));
    source = provider(Band::Low);
    automate(
        &mut source,
        "normalization_gain",
        control(-0.1, 2.0, &[(0.0, 1.0)]),
    );
    assert!(prepare_for_project(&pcm, 48_000, &source, &clock, 1.0)
        .unwrap_err()
        .contains("nonnegative"));
    source = provider(Band::Low);
    automate(
        &mut source,
        "normalization_gain",
        control(0.0, 2.0, &[(0.0, 1.0), (2.0, 2.0)]),
    );
    assert!(prepare_for_project(&pcm, 48_000, &source, &clock, 1.0).is_err());
}
