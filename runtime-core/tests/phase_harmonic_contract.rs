#![cfg(feature = "experimental-analytic-band")]

use num_complex::Complex64;
use runtime_core::analytic_band::{AnalyticBandConfig, AnalyticBandSample, AnalyticKernel};
use runtime_core::analytic_bank::{AnalyticBank, AnalyticBankChannelConfig, AnalyticBankConfig};
use runtime_core::phase_harmonic::{
    carrier_restored_coefficient, phase_harmonic, PhaseHarmonicAnalyzer, PhaseHarmonicConfig,
    PhaseHarmonicError,
};
use std::f64::consts::TAU;

fn sample(frame: u64, origin: u64, phase: f64, amplitude: f64) -> AnalyticBandSample {
    AnalyticBandSample {
        source_sample_index: frame,
        stream_epoch: 0,
        phase_origin_source_frame: origin,
        re: amplitude * phase.cos(),
        im: amplitude * phase.sin(),
        history_ready: true,
        phase_valid: amplitude > 0.0,
    }
}

fn config(first: f64, second: f64, count: usize) -> PhaseHarmonicConfig {
    PhaseHarmonicConfig {
        root_sample_rate: 48_000,
        first_center_hz: first,
        second_center_hz: second,
        first_order: 3,
        second_order: 2,
        window_observations: count,
        expected_step_frames: 48,
    }
}

#[test]
fn phase_harmonics_preserve_amplitude_conjugacy_and_zero() {
    let input = Complex64::from_polar(2.3, 0.37);
    for k in -32..=32 {
        let output = phase_harmonic(input, k).unwrap();
        let expected = Complex64::from_polar(2.3, f64::from(k) * 0.37);
        assert!((output - expected).norm() < 1e-13);
        assert!((output.norm() - 2.3).abs() < 1e-14);
        assert_eq!(
            phase_harmonic(Complex64::new(0.0, 0.0), k).unwrap(),
            Complex64::new(0.0, 0.0)
        );
    }
    assert!(phase_harmonic(input, 33).is_err());
    assert!(phase_harmonic(Complex64::new(f64::NAN, 1.0), 1).is_err());
}

#[test]
fn carrier_restoration_uses_origin_differences_at_large_root_indices() {
    for origin in [0, (1_u64 << 53) + 137, u64::MAX - 10_000] {
        for offset in [0, 1, 3, 47, 999, 9_999] {
            let value = sample(origin + offset, origin, 0.23, 0.7);
            let actual = carrier_restored_coefficient(&value, 187.5, 48_000)
                .unwrap()
                .unwrap();
            // Exactly representable 1/256 turns per sample, independent oracle.
            let expected = Complex64::from_polar(0.7, 0.23 + TAU * (offset % 256) as f64 / 256.0);
            assert!((actual - expected).norm() < 2e-15);
        }
    }
    let value = sample(u64::MAX - 3, 0, 0.23, 0.7);
    let actual = carrier_restored_coefficient(&value, 187.5, 48_000)
        .unwrap()
        .unwrap();
    let expected = Complex64::from_polar(0.7, 0.23 + TAU * ((u64::MAX - 3) % 256) as f64 / 256.0);
    assert!((actual - expected).norm() < 2e-15);
}

#[test]
fn acoustic_and_modulation_ratios_preserve_signed_phase() {
    for (first, second) in [(200.0, 300.0), (2.0, 3.0)] {
        let mut analyzer = PhaseHarmonicAnalyzer::new(config(first, second, 256)).unwrap();
        let origin = (1_u64 << 53) + 29;
        for n in 0..512 {
            let frame = origin + 48 * n;
            let result = analyzer
                .ingest(
                    &sample(frame, origin, 0.17, 0.3),
                    &sample(frame, origin, -0.23, 0.7),
                )
                .unwrap();
            assert_eq!(result.history_ready, n >= 255);
            assert_eq!(result.valid_pairs, (n as usize + 1).min(256));
            let moment = result.moment.unwrap();
            let expected = Complex64::from_polar(1.0, 3.0 * 0.17 - 2.0 * -0.23);
            assert!((Complex64::new(moment.re, moment.im) - expected).norm() < 3e-13);
        }
    }
}

#[test]
fn actual_pcm_bank_outputs_recover_the_known_harmonic_phase_relation() {
    // A 20ms moving average has exact zeros at the fixture's other mixed
    // frequencies (multiples of100Hz). It is an independent pure-tone oracle,
    // not a proposed auditory filter design.
    let channels = [200.0, 300.0].map(|center_hz| AnalyticBankChannelConfig {
        acoustic: AnalyticBandConfig {
            source_sample_rate: 48_000,
            center_hz,
            decimation: 48,
            decimation_phase: 0,
            min_magnitude: 1e-9,
            kernel: AnalyticKernel::Fir {
                taps: vec![1.0 / 960.0; 960],
            },
        },
        modulation: vec![],
    });
    let input: Vec<_> = (0..24_000)
        .map(|n| {
            let t = n as f64 / 48_000.0;
            0.3 * (TAU * 200.0 * t + 0.17).cos() + 0.7 * (TAU * 300.0 * t - 0.23).cos()
        })
        .collect();
    let origin = (1_u64 << 53) + 37;
    let mut bank = AnalyticBank::new(AnalyticBankConfig {
        source_sample_rate: 48_000,
        channels: channels.into(),
    })
    .unwrap();
    let output = bank.ingest(&input, 48_000, origin).unwrap();
    let mut analyzer = PhaseHarmonicAnalyzer::new(config(200.0, 300.0, 32)).unwrap();
    let expected = Complex64::from_polar(1.0, 3.0 * 0.17 - 2.0 * -0.23);
    let mut ready = 0;
    for (first, second) in output.channels[0]
        .acoustic
        .iter()
        .zip(&output.channels[1].acoustic)
    {
        let result = analyzer.ingest(first, second).unwrap();
        if result.history_ready {
            ready += 1;
            let moment = result.moment.unwrap();
            assert!((Complex64::new(moment.re, moment.im) - expected).norm() < 5e-11);
        }
    }
    assert!(ready > 400);
}

#[test]
fn constant_baseband_coefficients_do_not_imply_a_physical_harmonic_lock() {
    // Both coefficients are stationary in their own basebands. The physical
    // relation drifts at 3*200 - 2*300.5 = -1Hz; a 1s common window cancels.
    let mut analyzer = PhaseHarmonicAnalyzer::new(config(200.0, 300.5, 1000)).unwrap();
    let mut result = None;
    for n in 0..1000 {
        result = Some(
            analyzer
                .ingest(
                    &sample(n * 48, 0, 0.17, 1.0),
                    &sample(n * 48, 0, -0.23, 1.0),
                )
                .unwrap(),
        );
    }
    let result = result.unwrap();
    assert!(result.history_ready);
    let moment = result.moment.unwrap();
    assert!(moment.re.hypot(moment.im) < 1e-12);
}

#[test]
fn visibly_undersampled_carrier_relations_are_rejected() {
    // At a 1kHz pair rate, 3*200 - 2*800 = -1000Hz aliases to zero.
    // Isolated input carriers alone cannot make this a safe relation sample.
    assert!(PhaseHarmonicAnalyzer::new(config(200.0, 800.0, 16)).is_err());
    // The -500Hz boundary also has an ambiguous direction at this stride.
    assert!(PhaseHarmonicAnalyzer::new(config(200.0, 550.0, 16)).is_err());
    let mut finer = config(200.0, 800.0, 16);
    finer.expected_step_frames = 1;
    assert!(PhaseHarmonicAnalyzer::new(finer).is_ok());
}

#[test]
fn different_phase_origins_are_restored_before_relationships() {
    let mut analyzer = PhaseHarmonicAnalyzer::new(config(200.0, 300.0, 16)).unwrap();
    for n in 0..32 {
        let frame = 500 + 48 * n;
        let first = sample(frame, 13, 0.17 + TAU * 200.0 * 13.0 / 48_000.0, 1.0);
        let second = sample(frame, 137, -0.23 + TAU * 300.0 * 137.0 / 48_000.0, 1.0);
        let moment = analyzer.ingest(&first, &second).unwrap().moment.unwrap();
        let expected = Complex64::from_polar(1.0, 3.0 * 0.17 - 2.0 * -0.23);
        assert!((Complex64::new(moment.re, moment.im) - expected).norm() < 1e-13);
    }
}

#[test]
fn invalid_phase_gaps_and_epochs_require_fresh_support() {
    let mut analyzer = PhaseHarmonicAnalyzer::new(config(2.0, 3.0, 3)).unwrap();
    for n in 0..3 {
        analyzer
            .ingest(&sample(n * 48, 0, 0.0, 1.0), &sample(n * 48, 0, 0.0, 1.0))
            .unwrap();
    }
    let invalid = analyzer
        .ingest(&sample(144, 0, 0.0, 0.0), &sample(144, 0, 0.0, 1.0))
        .unwrap();
    assert_eq!(invalid.valid_pairs, 0);
    assert!(invalid.moment.is_none());
    assert!(invalid.support_start_source_frame.is_none());
    let resumed = analyzer
        .ingest(&sample(192, 0, 0.0, 1.0), &sample(192, 0, 0.0, 1.0))
        .unwrap();
    assert_eq!(resumed.valid_pairs, 1);
    let gap = analyzer
        .ingest(&sample(288, 0, 0.0, 1.0), &sample(288, 0, 0.0, 1.0))
        .unwrap();
    assert_eq!(gap.valid_pairs, 1);
    let mut restarted = sample(0, 0, 0.0, 1.0);
    restarted.stream_epoch = 1;
    let result = analyzer.ingest(&restarted, &restarted).unwrap();
    assert_eq!(result.valid_pairs, 1);
    assert_eq!(result.stream_epoch, 1);
}

#[test]
fn malformed_or_unaligned_samples_are_atomic() {
    let mut analyzer = PhaseHarmonicAnalyzer::new(config(2.0, 3.0, 3)).unwrap();
    analyzer
        .ingest(&sample(0, 0, 0.0, 1.0), &sample(0, 0, 0.0, 1.0))
        .unwrap();
    assert_eq!(
        analyzer
            .ingest(&sample(48, 0, 0.0, 1.0), &sample(49, 0, 0.0, 1.0))
            .unwrap_err(),
        PhaseHarmonicError::UnalignedSamples
    );
    assert_eq!(
        analyzer
            .ingest(&sample(0, 0, 0.0, 1.0), &sample(0, 0, 0.0, 1.0))
            .unwrap_err(),
        PhaseHarmonicError::NonmonotonicSample
    );
    let mut malformed = sample(48, 0, 0.0, 1.0);
    malformed.im = f64::NAN;
    assert!(analyzer
        .ingest(&malformed, &sample(48, 0, 0.0, 1.0))
        .is_err());
    let next = analyzer
        .ingest(&sample(48, 0, 0.0, 1.0), &sample(48, 0, 0.0, 1.0))
        .unwrap();
    assert_eq!(next.valid_pairs, 2);
}

#[test]
fn normalization_handles_large_finite_amplitudes_without_squaring_overflow() {
    let mut analyzer = PhaseHarmonicAnalyzer::new(config(2.0, 3.0, 4)).unwrap();
    for n in 0..4 {
        let moment = analyzer
            .ingest(
                &sample(n * 48, 0, 0.17, 1e200),
                &sample(n * 48, 0, -0.23, 1e200),
            )
            .unwrap()
            .moment
            .unwrap();
        assert!((moment.re.hypot(moment.im) - 1.0).abs() < 1e-14);
    }
}

#[test]
fn normalized_moment_preserves_envelope_alignment_as_well_as_phase() {
    let mut analyzer = PhaseHarmonicAnalyzer::new(config(0.0, 0.0, 2)).unwrap();
    analyzer
        .ingest(&sample(0, 0, 0.0, 1.0), &sample(0, 0, 0.0, 2.0))
        .unwrap();
    let moment = analyzer
        .ingest(&sample(48, 0, 0.0, 2.0), &sample(48, 0, 0.0, 1.0))
        .unwrap()
        .moment
        .unwrap();
    // The phase-only order parameter is one, but the raw energy-normalized
    // cross-moment is (1*2 + 2*1)/sqrt((1+4)*(4+1)) = 4/5.
    assert!((moment.re - 0.8).abs() < 2e-15);
    assert_eq!(moment.im, 0.0);
}

#[test]
fn rotation_roundoff_cannot_publish_nonfinite_magnitude_or_moment() {
    let mut extreme = sample(1, 0, 0.0, 1.0);
    extreme.re = 1.0650371089735336e308;
    extreme.im = -1.4482391251586864e308;
    assert!(extreme.re.hypot(extreme.im).is_finite());
    // Platform trigonometric rounding may or may not push this rotation just
    // outside representable magnitude. Either rejection or finite output is
    // legal; a successful result with infinite magnitude is never legal.
    if let Ok(Some(value)) = carrier_restored_coefficient(&extreme, 6572.0, 48_000) {
        assert!(value.re.hypot(value.im).is_finite());
    }
    let mut cfg = config(6572.0, 300.0, 2);
    cfg.expected_step_frames = 1;
    let mut analyzer = PhaseHarmonicAnalyzer::new(cfg).unwrap();
    if let Ok(output) = analyzer.ingest(&extreme, &sample(1, 0, 0.0, 1.0)) {
        let moment = output.moment.unwrap();
        assert!(moment.re.is_finite() && moment.im.is_finite());
    }
}

#[test]
fn causal_prefix_is_independent_of_future_coefficients() {
    let mut first = PhaseHarmonicAnalyzer::new(config(2.0, 3.0, 16)).unwrap();
    let mut second = PhaseHarmonicAnalyzer::new(config(2.0, 3.0, 16)).unwrap();
    for n in 0..200 {
        let a = sample(n * 48, 0, 0.17, 1.0);
        let b = sample(n * 48, 0, if n < 100 { -0.23 } else { 0.81 }, 1.0);
        let c = sample(n * 48, 0, -0.23, 1.0);
        let left = first.ingest(&a, &b).unwrap();
        let right = second.ingest(&a, &c).unwrap();
        if n < 100 {
            assert_eq!(left, right);
        }
    }
}
