#![cfg(feature = "experimental-analytic-band")]

//! Independent transport and numerical checks for the opt-in analytic band.
//! The convolution/impulse oracles deliberately do not use the implementation's
//! filter helpers, oscillator recurrence, or decimation scheduler.

use runtime_core::analytic_band::{
    AnalyticBand, AnalyticBandConfig, AnalyticBandSample, AnalyticKernel, FilterDelay, SosSection,
    ANALYTIC_BAND_VERSION,
};
use std::f64::consts::TAU;

const RATE: u32 = 1_000;

fn config(kernel: AnalyticKernel) -> AnalyticBandConfig {
    AnalyticBandConfig {
        source_sample_rate: RATE,
        center_hz: 125.0,
        decimation: 1,
        decimation_phase: 0,
        min_magnitude: 1e-12,
        kernel,
    }
}

fn kernels() -> Vec<AnalyticKernel> {
    vec![
        AnalyticKernel::Fir {
            taps: vec![0.125, 0.25, 0.25, 0.25, 0.125],
        },
        AnalyticKernel::Fir {
            taps: vec![0.1, 0.2, 0.4, 0.3],
        },
        AnalyticKernel::Sos {
            sections: vec![
                SosSection {
                    b: [0.25, 0.0, 0.0],
                    a: [1.0, -0.75, 0.0],
                },
                SosSection {
                    b: [0.5, 0.0, 0.0],
                    a: [1.0, -0.5, 0.0],
                },
            ],
            warmup_samples: 17,
        },
    ]
}

fn signal(length: usize) -> Vec<f64> {
    (0..length)
        .map(|n| {
            let t = n as f64 / RATE as f64;
            (0.4 + 0.1 * (TAU * 7.0 * t).cos()) * (TAU * 137.0 * t + 0.31).cos()
                + 0.13 * (TAU * 281.0 * t).sin()
                + ((n * 37 % 101) as f64 - 50.0) / 10_000.0
        })
        .collect()
}

fn chunked(
    band: &mut AnalyticBand,
    input: &[f64],
    rate: u32,
    origin: u64,
) -> Vec<AnalyticBandSample> {
    let sizes = [0, 1, 2, 0, 31, 127, 3, 89];
    let mut offset = 0;
    let mut block = 0;
    let mut output = Vec::new();
    while offset < input.len() {
        let end = (offset + sizes[block % sizes.len()]).min(input.len());
        band.ingest_into(
            &input[offset..end],
            rate,
            origin + offset as u64,
            &mut output,
        )
        .unwrap();
        offset = end;
        block += 1;
    }
    output
}

fn assert_complex_close(actual: &AnalyticBandSample, expected: (f64, f64)) {
    let error = (actual.re - expected.0).hypot(actual.im - expected.1);
    assert!(
        error < 2e-12,
        "complex error {error:e} at {}",
        actual.source_sample_index
    );
}

#[test]
fn arbitrary_chunk_boundaries_preserve_every_decimation_phase_and_kernel() {
    // Crosses the oscillator's periodic maintenance boundaries as well as
    // exercising blocks smaller than a decimation interval.
    let input = signal(9_013);
    for kernel in kernels() {
        for decimation in [1, 2, 3, 17] {
            for phase in 0..decimation {
                let mut cfg = config(kernel.clone());
                cfg.decimation = decimation;
                cfg.decimation_phase = phase;
                let mut whole = AnalyticBand::new(cfg.clone()).unwrap();
                let mut blocks = AnalyticBand::new(cfg).unwrap();
                let expected = whole.ingest(&input, RATE, 137).unwrap();
                let actual = chunked(&mut blocks, &input, RATE, 137);
                assert_eq!(actual, expected);
                assert_eq!(blocks.diagnostics(), whole.diagnostics());
                let expected_indices: Vec<u64> = (0..input.len())
                    .filter(|n| *n as u32 % decimation == phase)
                    .map(|n| 137 + n as u64)
                    .collect();
                assert_eq!(
                    actual
                        .iter()
                        .map(|sample| sample.source_sample_index)
                        .collect::<Vec<_>>(),
                    expected_indices
                );
            }
        }
    }
}

#[test]
fn fir_matches_direct_complex_convolution_and_documented_phase_origin() {
    let input = signal(73);
    for taps in [
        vec![1.0],
        vec![0.1, 0.4, 0.4, 0.1],
        vec![0.125, 0.25, 0.25, 0.25, 0.125],
        vec![0.1, 0.2, 0.4, 0.3],
    ] {
        let mut cfg = config(AnalyticKernel::Fir { taps: taps.clone() });
        cfg.decimation = 3;
        cfg.decimation_phase = 1;
        let mut band = AnalyticBand::new(cfg).unwrap();
        for output in band.ingest(&input, RATE, 719).unwrap() {
            let n = (output.source_sample_index - 719) as usize;
            let mut expected = (0.0, 0.0);
            for k in 0..taps.len().min(n + 1) {
                let source = n - k;
                let angle = -TAU * 125.0 * source as f64 / RATE as f64;
                expected.0 += taps[k] * 2.0 * input[source] * angle.cos();
                expected.1 += taps[k] * 2.0 * input[source] * angle.sin();
            }
            assert_complex_close(&output, expected);
            assert_eq!(output.phase_origin_source_frame, 719);
            assert_eq!(output.history_ready, n + 1 >= taps.len());
        }
    }
}

#[test]
fn sos_normalization_and_persistent_state_match_a_closed_form_impulse_response() {
    let input = signal(173);
    // Two identical poles at rho=1/2 have impulse response
    // h[k]=(k+1)*(1-rho)^2*rho^k. Non-unit a0 verifies normalization.
    let section = SosSection {
        b: [1.0, 0.0, 0.0],
        a: [2.0, -1.0, 0.0],
    };
    let mut cfg = config(AnalyticKernel::Sos {
        sections: vec![section.clone(), section],
        warmup_samples: 9,
    });
    cfg.decimation = 5;
    cfg.decimation_phase = 4;
    let mut band = AnalyticBand::new(cfg).unwrap();
    for output in chunked(&mut band, &input, RATE, 41) {
        let n = (output.source_sample_index - 41) as usize;
        let mut expected = (0.0, 0.0);
        for k in 0..=n {
            let source = n - k;
            let h = (k + 1) as f64 * 0.25 * 0.5_f64.powi(k as i32);
            let angle = -TAU * 125.0 * source as f64 / RATE as f64;
            expected.0 += h * 2.0 * input[source] * angle.cos();
            expected.1 += h * 2.0 * input[source] * angle.sin();
        }
        assert_complex_close(&output, expected);
        assert_eq!(output.history_ready, n + 1 >= 9);
    }
}

#[test]
fn general_biquad_feedforward_and_second_feedback_terms_match_convolution() {
    let input = signal(149);
    let cfg = config(AnalyticKernel::Sos {
        sections: vec![SosSection {
            b: [0.08, 0.16, 0.08],
            a: [2.0, -2.4, 0.72],
        }],
        warmup_samples: 7,
    });
    let mut band = AnalyticBand::new(cfg).unwrap();
    for output in chunked(&mut band, &input, RATE, 0) {
        let n = output.source_sample_index as usize;
        let mut expected = (0.0, 0.0);
        for k in 0..=n {
            // H(z)=(.04+.08z^-1+.04z^-2)/(1-.6z^-1)^2.
            let mut h = 0.04 * (k + 1) as f64 * 0.6_f64.powi(k as i32);
            if k >= 1 {
                h += 0.08 * k as f64 * 0.6_f64.powi(k as i32 - 1);
            }
            if k >= 2 {
                h += 0.04 * (k - 1) as f64 * 0.6_f64.powi(k as i32 - 2);
            }
            let source = n - k;
            let angle = -TAU * 125.0 * source as f64 / RATE as f64;
            expected.0 += h * 2.0 * input[source] * angle.cos();
            expected.1 += h * 2.0 * input[source] * angle.sin();
        }
        assert_complex_close(&output, expected);
    }
}

#[test]
fn exact_large_source_positions_do_not_change_oscillator_or_output_schedule() {
    let input = signal(193);
    for origin in [(1_u64 << 53) + 37, u64::MAX - 1_000] {
        for kernel in kernels() {
            let mut cfg = config(kernel);
            cfg.decimation = 7;
            cfg.decimation_phase = 4;
            let mut zero = AnalyticBand::new(cfg.clone()).unwrap();
            let mut shifted = AnalyticBand::new(cfg).unwrap();
            let expected = zero.ingest(&input, RATE, 0).unwrap();
            let mut actual = chunked(&mut shifted, &input, RATE, origin);
            assert_eq!(
                shifted.diagnostics().next_source_frame,
                Some(origin + input.len() as u64)
            );
            for sample in &mut actual {
                assert_eq!(sample.phase_origin_source_frame, origin);
                sample.source_sample_index -= origin;
                sample.phase_origin_source_frame = 0;
            }
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn readiness_counts_input_history_and_silence_has_no_valid_phase() {
    for kernel in kernels() {
        let mut cfg = config(kernel);
        cfg.decimation = 3;
        cfg.decimation_phase = 2;
        cfg.min_magnitude = 0.0;
        let mut band = AnalyticBand::new(cfg).unwrap();
        let startup = band.diagnostics().startup_samples;
        assert!(startup > 0);
        let outputs = band.ingest(&[0.0; 60], RATE, 93).unwrap();
        assert!(outputs.iter().any(|sample| sample.history_ready));
        for sample in outputs {
            assert_eq!(
                sample.history_ready,
                sample.source_sample_index - 93 + 1 >= startup
            );
            assert!(!sample.phase_valid);
            assert_eq!((sample.re, sample.im), (0.0, 0.0));
        }
    }
    let mut cfg = config(AnalyticKernel::Fir { taps: vec![1.0] });
    cfg.min_magnitude = 0.5;
    let mut band = AnalyticBand::new(cfg).unwrap();
    let outputs = band.ingest(&[0.25, 0.250001], RATE, 0).unwrap();
    assert!(outputs[0].history_ready);
    assert!(
        !outputs[0].phase_valid,
        "magnitude equal to the threshold is weak evidence"
    );
    assert!(outputs[1].phase_valid);
}

#[test]
fn delay_metadata_distinguishes_symmetric_fir_from_frequency_dependent_filters() {
    for taps in [vec![1.0], vec![0.1, 0.4, 0.4, 0.1], vec![0.2; 5]] {
        let expected = (taps.len() - 1) as f64 / 2.0;
        let band = AnalyticBand::new(config(AnalyticKernel::Fir { taps })).unwrap();
        assert_eq!(
            band.diagnostics().delay,
            FilterDelay::Constant { samples: expected }
        );
        assert_eq!(band.diagnostics().version, ANALYTIC_BAND_VERSION);
    }
    for kernel in kernels().into_iter().skip(1) {
        let band = AnalyticBand::new(config(kernel)).unwrap();
        assert_eq!(band.diagnostics().delay, FilterDelay::FrequencyDependent);
    }
}

#[test]
fn empty_blocks_do_not_establish_an_origin_or_trigger_a_gap() {
    let cfg = config(kernels().remove(0));
    let mut band = AnalyticBand::new(cfg.clone()).unwrap();
    let initial = band.diagnostics();
    assert!(band.ingest(&[], RATE, u64::MAX).unwrap().is_empty());
    assert_eq!(band.diagnostics(), initial);
    let prefix = signal(19);
    band.ingest(&prefix, RATE, 80).unwrap();
    let before = band.diagnostics();
    assert!(band.ingest(&[], RATE, 0).unwrap().is_empty());
    assert!(band.ingest(&[], RATE, u64::MAX).unwrap().is_empty());
    assert_eq!(band.diagnostics(), before);
    let mut control = AnalyticBand::new(cfg).unwrap();
    control.ingest(&prefix, RATE, 80).unwrap();
    assert_eq!(
        band.ingest(&prefix, RATE, 99).unwrap(),
        control.ingest(&prefix, RATE, 99).unwrap()
    );
}

#[test]
fn invalid_blocks_are_rejected_before_any_filter_transport_or_output_mutation() {
    let prefix = signal(23);
    let suffix = signal(31);
    for kernel in kernels() {
        let cfg = config(kernel);
        let mut band = AnalyticBand::new(cfg.clone()).unwrap();
        let mut control = AnalyticBand::new(cfg).unwrap();
        let mut output = band.ingest(&prefix, RATE, 100).unwrap();
        control.ingest(&prefix, RATE, 100).unwrap();
        let saved_output = output.clone();
        let before = band.diagnostics();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            // A valid prefix in the rejected block and a prospective source
            // gap must not advance state or reset the current epoch.
            assert!(band
                .ingest_into(&[0.1, 0.2, bad], RATE, 900, &mut output)
                .is_err());
            assert_eq!(band.diagnostics(), before);
            assert_eq!(output, saved_output);
        }
        assert!(band.ingest_into(&suffix, RATE, 122, &mut output).is_err());
        assert!(band
            .ingest_into(&suffix, RATE + 1, 123, &mut output)
            .is_err());
        assert!(band
            .ingest_into(&[0.0], RATE, u64::MAX, &mut output)
            .is_err());
        assert_eq!(band.diagnostics(), before);
        assert_eq!(output, saved_output);
        assert_eq!(
            band.ingest(&suffix, RATE, 123).unwrap(),
            control.ingest(&suffix, RATE, 123).unwrap()
        );
    }
    let mut band = AnalyticBand::new(config(kernels().remove(0))).unwrap();
    let before = band.diagnostics();
    assert!(band.ingest(&[0.0], 0, 0).is_err());
    assert!(band.ingest(&[f64::NAN], RATE, 900).is_err());
    assert!(band.ingest(&[0.0], RATE, u64::MAX).is_err());
    assert_eq!(band.diagnostics(), before);
}

fn compare_fresh_epoch(
    actual: Vec<AnalyticBandSample>,
    mut expected: Vec<AnalyticBandSample>,
    epoch: u64,
) {
    for sample in &mut expected {
        sample.stream_epoch = epoch;
    }
    assert_eq!(actual, expected);
}

#[test]
fn gaps_explicit_resets_and_reconfiguration_clear_all_previous_signal_state() {
    let prefix = signal(141);
    let input = signal(103);
    for kernel in kernels() {
        let mut cfg = config(kernel);
        cfg.decimation = 7;
        cfg.decimation_phase = 3;
        let mut band = AnalyticBand::new(cfg.clone()).unwrap();
        band.ingest(&prefix, RATE, 20).unwrap();
        assert_eq!(band.diagnostics().stream_epoch, 0);

        let after_gap = band.ingest(&input, RATE, 700).unwrap();
        let mut fresh = AnalyticBand::new(cfg.clone()).unwrap();
        compare_fresh_epoch(after_gap, fresh.ingest(&input, RATE, 700).unwrap(), 1);
        assert_eq!(band.diagnostics().samples_since_reset, input.len() as u64);
        assert_eq!(band.diagnostics().phase_origin_source_frame, Some(700));

        band.reset().unwrap();
        assert_eq!(band.diagnostics().stream_epoch, 2);
        assert_eq!(band.diagnostics().samples_since_reset, 0);
        assert_eq!(band.diagnostics().phase_origin_source_frame, None);
        assert_eq!(band.diagnostics().next_source_frame, None);
        let mut fresh = AnalyticBand::new(cfg.clone()).unwrap();
        compare_fresh_epoch(
            band.ingest(&input, RATE, 2).unwrap(),
            fresh.ingest(&input, RATE, 2).unwrap(),
            2,
        );

        cfg.source_sample_rate = 800;
        cfg.center_hz = 73.0;
        cfg.decimation = 4;
        cfg.decimation_phase = 1;
        band.reconfigure(cfg.clone()).unwrap();
        assert_eq!(band.diagnostics().stream_epoch, 3);
        assert_eq!(band.diagnostics().source_sample_rate, 800);
        assert_eq!(band.diagnostics().output_sample_rate_hz, 200.0);
        assert_eq!(band.diagnostics().samples_since_reset, 0);
        let mut fresh = AnalyticBand::new(cfg).unwrap();
        compare_fresh_epoch(
            band.ingest(&input, 800, 50).unwrap(),
            fresh.ingest(&input, 800, 50).unwrap(),
            3,
        );
    }
}

#[test]
fn invalid_reconfiguration_preserves_the_active_stream_and_configuration() {
    let prefix = signal(37);
    let cfg = config(kernels().remove(2));
    let mut band = AnalyticBand::new(cfg.clone()).unwrap();
    let mut control = AnalyticBand::new(cfg.clone()).unwrap();
    band.ingest(&prefix, RATE, 0).unwrap();
    control.ingest(&prefix, RATE, 0).unwrap();
    let before = band.diagnostics();
    let mut invalid = cfg;
    invalid.source_sample_rate = 800;
    invalid.kernel = AnalyticKernel::Fir {
        taps: vec![0.1, f64::NAN, 0.1],
    };
    assert!(band.reconfigure(invalid).is_err());
    assert_eq!(band.diagnostics(), before);
    assert_eq!(band.config().source_sample_rate, RATE);
    assert_eq!(
        band.ingest(&prefix, RATE, 37).unwrap(),
        control.ingest(&prefix, RATE, 37).unwrap()
    );
}

#[test]
fn malformed_filters_and_transport_parameters_fail_at_construction() {
    let good = config(AnalyticKernel::Fir { taps: vec![1.0] });
    let mut cases = Vec::new();
    let mut bad = good.clone();
    bad.source_sample_rate = 0;
    cases.push(bad);
    for center in [-1.0, 500.0, f64::NAN, f64::INFINITY] {
        let mut bad = good.clone();
        bad.center_hz = center;
        cases.push(bad);
    }
    let mut bad = good.clone();
    bad.decimation = 0;
    cases.push(bad);
    let mut bad = good.clone();
    bad.decimation_phase = 1;
    cases.push(bad);
    for magnitude in [-1.0, f64::NAN, f64::INFINITY] {
        let mut bad = good.clone();
        bad.min_magnitude = magnitude;
        cases.push(bad);
    }
    for taps in [vec![], vec![1.0, f64::NAN], vec![f64::INFINITY]] {
        let mut bad = good.clone();
        bad.kernel = AnalyticKernel::Fir { taps };
        cases.push(bad);
    }
    let mut bad = good.clone();
    bad.kernel = AnalyticKernel::Sos {
        sections: vec![],
        warmup_samples: 1,
    };
    cases.push(bad);
    for a in [
        [0.0, 0.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
        [1.0, 3.0, 0.5],
        [1.0, f64::NAN, 0.0],
        [f64::INFINITY, 0.0, 0.0],
    ] {
        let mut bad = good.clone();
        bad.kernel = AnalyticKernel::Sos {
            sections: vec![SosSection {
                b: [1.0, 0.0, 0.0],
                a,
            }],
            warmup_samples: 1,
        };
        cases.push(bad);
    }
    for (b, a, warmup_samples) in [
        ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0),
        ([f64::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], 1),
        ([f64::MAX, 0.0, 0.0], [f64::MIN_POSITIVE, 0.0, 0.0], 1),
    ] {
        let mut bad = good.clone();
        bad.kernel = AnalyticKernel::Sos {
            sections: vec![SosSection { b, a }],
            warmup_samples,
        };
        cases.push(bad);
    }
    for cfg in cases {
        assert!(AnalyticBand::new(cfg).is_err());
    }
}

#[test]
fn arithmetic_failure_discards_block_outputs_and_requires_an_explicit_reset() {
    let cfg = config(AnalyticKernel::Fir { taps: vec![2.0] });
    let mut band = AnalyticBand::new(cfg.clone()).unwrap();
    let mut output = band.ingest(&[0.25], RATE, 0).unwrap();
    let saved = output.clone();
    assert!(band
        .ingest_into(&[0.1, f64::MAX, 0.2], RATE, 1, &mut output)
        .is_err());
    assert_eq!(
        output, saved,
        "a failed block must not publish its valid prefix"
    );
    assert!(band.diagnostics().faulted);
    assert!(band.ingest(&[0.0], RATE, 1).is_err());
    assert!(
        band.ingest(&[0.0], RATE, 100).is_err(),
        "a gap must not conceal a numerical fault"
    );
    band.reset().unwrap();
    assert!(!band.diagnostics().faulted);
    let mut fresh = AnalyticBand::new(cfg).unwrap();
    compare_fresh_epoch(
        band.ingest(&[0.25, 0.5], RATE, 19).unwrap(),
        fresh.ingest(&[0.25, 0.5], RATE, 19).unwrap(),
        1,
    );
}

#[test]
fn sos_overflow_on_a_discarded_output_still_faults_and_reconfigure_recovers() {
    let mut cfg = config(AnalyticKernel::Sos {
        sections: vec![SosSection {
            b: [1e308, 0.0, 0.0],
            a: [1.0, 0.0, 0.0],
        }],
        warmup_samples: 1,
    });
    cfg.decimation = 5;
    cfg.decimation_phase = 4;
    let mut band = AnalyticBand::new(cfg).unwrap();
    assert!(band.ingest(&[1.0], RATE, 0).is_err());
    assert!(band.diagnostics().faulted);
    let valid = config(AnalyticKernel::Fir { taps: vec![1.0] });
    band.reconfigure(valid.clone()).unwrap();
    assert!(!band.diagnostics().faulted);
    let mut fresh = AnalyticBand::new(valid).unwrap();
    compare_fresh_epoch(
        band.ingest(&[0.25, 0.5], RATE, 19).unwrap(),
        fresh.ingest(&[0.25, 0.5], RATE, 19).unwrap(),
        1,
    );
}

#[test]
fn future_samples_cannot_change_previously_available_outputs() {
    let prefix = signal(37);
    for kernel in kernels() {
        let mut cfg = config(kernel);
        cfg.decimation = 5;
        cfg.decimation_phase = 2;
        let mut prefix_only = AnalyticBand::new(cfg.clone()).unwrap();
        let expected = prefix_only.ingest(&prefix, RATE, 9).unwrap();
        for future in [vec![0.0; 100], vec![0.9; 100], signal(100)] {
            let mut input = prefix.clone();
            input.extend(future);
            let mut whole = AnalyticBand::new(cfg.clone()).unwrap();
            let actual = whole.ingest(&input, RATE, 9).unwrap();
            assert_eq!(&actual[..expected.len()], expected.as_slice());
        }
    }
}
