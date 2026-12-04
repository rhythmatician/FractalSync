//! Integration contracts for recent evidence on the real canonical PCM path.
use runtime_core::cycle_bank::CycleBank;
use runtime_core::features::BaseFeature;
use runtime_core::musical_observables::{
    CanonicalAnalysisObservables, MusicalValue, ObservationState, SampleStamp, RECENT_CYCLES_SOURCE,
};
use runtime_core::temporal_support::TemporalSupportDiagnostic;
use runtime_core::timebase::{
    cycle_observation_from_tick, AnalysisTick, AnalysisTimebase, CANONICAL_SAMPLE_RATE,
};

fn pcm(seconds: f64) -> Vec<f32> {
    (0..(seconds * CANONICAL_SAMPLE_RATE as f64) as usize)
        .map(|n| {
            let t = n as f64 / CANONICAL_SAMPLE_RATE as f64;
            ((0.3 + 0.15 * (std::f64::consts::TAU * 2.0 * t).cos())
                * (std::f64::consts::TAU * 1500.0 * t).cos()) as f32
        })
        .collect()
}

fn ticks(input: &[f32]) -> Vec<AnalysisTick> {
    AnalysisTimebase::new()
        .ingest(input, CANONICAL_SAMPLE_RATE, 0)
        .unwrap()
}

fn stamp(tick: &AnalysisTick) -> SampleStamp {
    SampleStamp {
        sample_rate_hz: CANONICAL_SAMPLE_RATE as u32,
        stream_epoch: tick.stream_epoch,
        sample_index: tick.sample_index,
    }
}

fn recent() -> CanonicalAnalysisObservables {
    CanonicalAnalysisObservables::for_source(RECENT_CYCLES_SOURCE).unwrap()
}

#[test]
fn exact_zero_current_rms_vetoes_a_still_supported_trailing_window() {
    let mut input = pcm(8.0);
    input.resize(input.len() + CANONICAL_SAMPLE_RATE * 2, 0.0);
    let mut provider = recent();
    let mut raw = CycleBank::new(provider.config().clone());
    let mut valid_count = 0;
    let mut vetoed_trailing_support = 0;
    for tick in ticks(&input) {
        raw.observe(&cycle_observation_from_tick(&tick).unwrap())
            .unwrap();
        let frame = provider.observe(&tick, stamp(&tick)).unwrap();
        let raw_modes = raw.modes();
        let zero = tick.newest_base_feature(BaseFeature::RmsEnergy) == Some(0.0);
        for observation in frame
            .observations
            .iter()
            .filter(|o| o.source_id == RECENT_CYCLES_SOURCE)
        {
            if zero {
                assert_eq!(observation.state, ObservationState::Missing);
                if observation.mode_identity.is_some_and(|identity| {
                    provider.support_diagnostics().iter().any(|diagnostic| {
                        diagnostic.mode_id == identity.mode_id && diagnostic.is_supported()
                    })
                }) {
                    vetoed_trailing_support += 1;
                }
            }
            if let ObservationState::Valid {
                value: MusicalValue::Oscillation { value },
            } = &observation.state
            {
                valid_count += 1;
                let identity = observation.mode_identity.unwrap();
                let raw_mode = raw_modes
                    .iter()
                    .find(|mode| mode.id == identity.mode_id)
                    .unwrap();
                assert_eq!(value.phase_radians, raw_mode.phase);
                assert_eq!(value.frequency_hz, raw_mode.frequency_hz);
                assert_eq!(value.strength, raw_mode.strength);
                assert_eq!(value.confidence, raw_mode.confidence);
                assert_eq!(value.channel_support, raw_mode.channel_support);
                let diagnostic = provider
                    .support_diagnostics()
                    .iter()
                    .find(|diagnostic| diagnostic.mode_id == identity.mode_id)
                    .unwrap();
                assert!(diagnostic.is_supported());
                assert_eq!(
                    diagnostic.observed_phase_sample_count,
                    diagnostic.required_sample_count
                );
            }
        }
    }
    assert!(
        valid_count > 100,
        "the fixture must exercise qualified real PCM modes"
    );
    assert!(
        vetoed_trailing_support > 0,
        "the current-window veto must act before the historical fit expires"
    );
}

#[test]
fn rejected_ticks_preserve_qualified_history_and_epoch_changes_clear_it() {
    let observed = ticks(&pcm(6.0));
    let mut provider = recent();
    let mut reference = recent();
    for tick in &observed[..observed.len() - 1] {
        provider.observe(tick, stamp(tick)).unwrap();
        reference.observe(tick, stamp(tick)).unwrap();
    }
    assert!(provider
        .support_diagnostics()
        .iter()
        .any(TemporalSupportDiagnostic::is_supported));
    let before = provider.support_diagnostics().to_vec();
    let next = observed.last().unwrap();
    let mut invalid = next.clone();
    invalid.cycle_envelopes[0] = f64::NAN;
    assert!(provider.observe(&invalid, stamp(next)).is_err());
    assert!(provider
        .observe(
            next,
            SampleStamp {
                sample_index: next.sample_index - 1,
                ..stamp(next)
            }
        )
        .is_err());
    assert_eq!(provider.support_diagnostics(), before);
    let last = provider.observe(next, stamp(next)).unwrap();
    assert_eq!(last, reference.observe(next, stamp(next)).unwrap());
    assert_eq!(
        provider.support_diagnostics(),
        reference.support_diagnostics()
    );

    let mut first = observed[0].clone();
    first.stream_epoch += 1;
    let frame = provider.observe(&first, stamp(&first)).unwrap();
    assert!(frame.provider_generation > last.provider_generation);
    assert!(provider
        .support_diagnostics()
        .iter()
        .all(|d| !d.is_supported() && d.sample_count == 1));
    let mut fresh = recent();
    let fresh_frame = fresh.observe(&first, stamp(&first)).unwrap();
    assert_eq!(
        frame
            .observations
            .iter()
            .map(|o| &o.state)
            .collect::<Vec<_>>(),
        fresh_frame
            .observations
            .iter()
            .map(|o| &o.state)
            .collect::<Vec<_>>()
    );
    assert_eq!(provider.support_diagnostics(), fresh.support_diagnostics());

    provider.reset();
    assert!(provider.support_diagnostics().is_empty());
    let frame = provider.observe(&observed[0], stamp(&observed[0])).unwrap();
    assert!(frame.provider_generation > last.provider_generation);
    assert!(provider
        .support_diagnostics()
        .iter()
        .all(|d| !d.is_supported() && d.sample_count == 1));
}

#[test]
fn future_pcm_and_delivery_chunking_cannot_rewrite_recent_support() {
    let input = pcm(8.0);
    let prefix_samples = 6 * CANONICAL_SAMPLE_RATE + 317;
    let prefix = ticks(&input[..prefix_samples]);
    let mut changed = input;
    changed[prefix_samples..].fill(-0.8);
    let mut timebase = AnalysisTimebase::new();
    let mut full = Vec::new();
    for (index, chunk) in changed.chunks(777).enumerate() {
        full.extend(
            timebase
                .ingest(chunk, CANONICAL_SAMPLE_RATE, (index * 777) as u64)
                .unwrap(),
        );
    }
    let mut a = recent();
    let mut b = recent();
    let mut qualified = 0;
    for (early, later) in prefix.iter().zip(&full) {
        assert_eq!(
            a.observe(early, stamp(early)).unwrap(),
            b.observe(later, stamp(later)).unwrap()
        );
        assert_eq!(a.support_diagnostics(), b.support_diagnostics());
        qualified += a
            .support_diagnostics()
            .iter()
            .filter(|d| d.is_supported())
            .count();
    }
    assert!(
        qualified > 0,
        "prefix comparison must exercise qualified history"
    );
}
