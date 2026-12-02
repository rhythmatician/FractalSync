use runtime_core::choreography_routing::{Authored, SignalSample};
use runtime_core::project::{Band, SourceProvider};
use runtime_core::project_audio::{prepare, PreparedAudio, PROJECT_AUDIO_VERSION};
use runtime_core::timebase::{CANONICAL_HOP_LENGTH, CANONICAL_SAMPLE_RATE};

fn provider(band: Band) -> SourceProvider {
    SourceProvider::AudioRms {
        asset_id: "test-audio".into(),
        band,
        low_hz: 180.0,
        high_hz: 1_600.0,
        rms_window_seconds: 0.045,
        normalization_gain: 2.0,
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
