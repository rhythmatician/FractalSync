#![cfg(feature = "experimental-analytic-band")]

#[path = "support/analytic_band_fixture.rs"]
mod fixture;

use fixture::KernelChoice;
use runtime_core::analytic_band::{AnalyticBand, AnalyticBandSample, FilterDelay};

fn complex_error(actual: &AnalyticBandSample, expected: [f64; 2]) -> f64 {
    (actual.re - expected[0]).hypot(actual.im - expected[1])
}

#[test]
fn seven_profiles_match_independent_scipy_through_startup_and_modulation() {
    let reference = fixture::reference();
    assert_eq!(reference.schema, "analytic-band-scipy-reference/1");
    assert_eq!(reference.numpy, "2.3.5");
    assert_eq!(reference.scipy, "1.17.0");
    assert_eq!(reference.profiles.len(), 7);
    let origin = 137;
    let mut max_error = 0.0_f64;
    for profile in &reference.profiles {
        let input = profile.input();
        assert!(profile.fir_exactly_symmetric);
        assert!(profile.fir_taps.iter().eq(profile.fir_taps.iter().rev()));
        for choice in KernelChoice::ALL {
            let mut band = AnalyticBand::new(profile.config(choice)).unwrap();
            let startup = band.diagnostics().startup_samples;
            let whole = band
                .ingest(&input, profile.source_sample_rate, origin)
                .unwrap();
            let expected_count = (profile.sample_count + profile.decimation as usize
                - 1
                - profile.decimation_phase as usize)
                / profile.decimation as usize;
            assert_eq!(whole.len(), expected_count);
            assert!(whole.iter().any(|s| s.history_ready));
            assert!(whole.iter().any(|s| !s.history_ready));
            for sample in &whole {
                let offset = sample.source_sample_index - origin;
                assert_eq!(
                    offset % u64::from(profile.decimation),
                    u64::from(profile.decimation_phase)
                );
                assert_eq!(sample.phase_origin_source_frame, origin);
                assert_eq!(sample.history_ready, offset + 1 >= startup);
                assert_eq!(
                    sample.phase_valid,
                    sample.history_ready && sample.re.hypot(sample.im) > 1.0e-12
                );
            }
            match choice {
                KernelChoice::Fir => assert_eq!(
                    band.diagnostics().delay,
                    FilterDelay::Constant {
                        samples: (profile.fir_taps.len() - 1) as f64 / 2.0
                    }
                ),
                KernelChoice::Sos => {
                    assert_eq!(band.diagnostics().delay, FilterDelay::FrequencyDependent)
                }
            }
            for point in &profile.checkpoints {
                let ordinal = (point.offset - u64::from(profile.decimation_phase))
                    / u64::from(profile.decimation);
                let actual = &whole[ordinal as usize];
                assert_eq!(actual.source_sample_index, origin + point.offset);
                let error = complex_error(actual, point.value(choice));
                max_error = max_error.max(error);
                assert!(
                    error < 2.0e-9,
                    "{} {} offset {} error {error:e}",
                    profile.name,
                    choice.name(),
                    point.offset
                );
            }

            // Different transport boundaries must not change recurrence order,
            // oscillator maintenance, decimation phase or readiness decisions.
            let mut partitioned = AnalyticBand::new(profile.config(choice)).unwrap();
            let mut stitched = Vec::new();
            let mut position = 0;
            for size in [1_usize, 127, 0, 64, 2048, 3, 511].into_iter().cycle() {
                let end = (position + size).min(input.len());
                partitioned
                    .ingest_into(
                        &input[position..end],
                        profile.source_sample_rate,
                        origin + position as u64,
                        &mut stitched,
                    )
                    .unwrap();
                position = end;
                if position == input.len() {
                    break;
                }
            }
            assert_eq!(
                whole,
                stitched,
                "{} {} transport chunking",
                profile.name,
                choice.name()
            );
        }
    }
    eprintln!("independent SciPy maximum complex discrepancy: {max_error:e}");
}

#[test]
fn retained_outputs_reject_alias_probes_at_every_profile() {
    let reference = fixture::reference();
    for profile in &reference.profiles {
        let input = profile.alias_input();
        for choice in KernelChoice::ALL {
            let mut band = AnalyticBand::new(profile.config(choice)).unwrap();
            let outputs = band.ingest(&input, profile.source_sample_rate, 0).unwrap();
            let retained: Vec<_> = outputs
                .iter()
                .filter(|sample| {
                    sample.source_sample_index + 1 >= u64::from(profile.sos_warmup_samples)
                })
                .collect();
            assert!(!retained.is_empty());
            let rms = (retained
                .iter()
                .map(|s| s.re * s.re + s.im * s.im)
                .sum::<f64>()
                / retained.len() as f64)
                .sqrt();
            let expected = profile.alias_probe_expected_rms[choice.name()];
            assert!(
                (rms - expected).abs() < 2.0e-9,
                "{} {} RMS {rms:e}, expected {expected:e}",
                profile.name,
                choice.name()
            );
            assert!(
                rms < 10.0_f64.powf(-65.0 / 20.0),
                "{} {} rejected tone RMS {rms:e}",
                profile.name,
                choice.name()
            );
        }
    }
}

#[test]
fn reapplying_the_primitive_to_its_squared_envelope_matches_independent_reference() {
    let reference = fixture::reference();
    let acoustic = reference.profile(&reference.recursive.acoustic_profile);
    let modulation = reference.profile(&reference.recursive.modulation_profile);
    assert_eq!(
        f64::from(acoustic.source_sample_rate) / f64::from(acoustic.decimation),
        f64::from(modulation.source_sample_rate)
    );
    let input = reference.recursive.input();
    for choice in KernelChoice::ALL {
        let mut first = AnalyticBand::new(acoustic.config(choice)).unwrap();
        let coefficients = first
            .ingest(&input, acoustic.source_sample_rate, 0)
            .unwrap();
        // Deliberately include startup outputs. The independent oracle uses the
        // same causal stream, without undocumented trimming or tail padding.
        let envelope: Vec<_> = coefficients
            .iter()
            .map(|s| s.re * s.re + s.im * s.im)
            .collect();
        let mut second = AnalyticBand::new(modulation.config(choice)).unwrap();
        let outputs = second
            .ingest(&envelope, modulation.source_sample_rate, 0)
            .unwrap();
        for point in &reference.recursive.checkpoints[choice.name()] {
            let ordinal = (point.offset - u64::from(modulation.decimation_phase))
                / u64::from(modulation.decimation);
            let actual = &outputs[ordinal as usize];
            assert_eq!(actual.source_sample_index, point.offset);
            let error = complex_error(actual, [point.re, point.im]);
            assert!(
                error < 2.0e-9,
                "recursive {} offset {} error {error:e}",
                choice.name(),
                point.offset
            );
        }
    }
}
