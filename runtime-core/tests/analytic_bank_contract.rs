#![cfg(feature = "experimental-analytic-band")]

//! Independent clock, validity and failure contracts for a flat two-level bank.
//! AnalyticBand's numerical kernels have separate convolution/SciPy oracles;
//! these tests target the new composition rather than repeating its DSP tests.

use runtime_core::analytic_band::{AnalyticBandConfig, AnalyticKernel, SosSection};
use runtime_core::analytic_bank::{
    AnalyticBank, AnalyticBankChannelConfig, AnalyticBankConfig, AnalyticBankOutput,
    ANALYTIC_BANK_VERSION,
};
use std::f64::consts::TAU;

const RATE: u32 = 1_000;

fn fir(rate: u32, center: f64, taps: Vec<f64>, decimation: u32, phase: u32) -> AnalyticBandConfig {
    AnalyticBandConfig {
        source_sample_rate: rate,
        center_hz: center,
        decimation,
        decimation_phase: phase,
        min_magnitude: 1e-12,
        kernel: AnalyticKernel::Fir { taps },
    }
}

fn sos(rate: u32, center: f64, warmup: u32, decimation: u32, phase: u32) -> AnalyticBandConfig {
    let mut config = fir(rate, center, vec![1.0], decimation, phase);
    config.kernel = AnalyticKernel::Sos {
        sections: vec![SosSection {
            b: [0.5, 0.0, 0.0],
            a: [1.0, -0.5, 0.0],
        }],
        warmup_samples: warmup,
    };
    config
}

fn config() -> AnalyticBankConfig {
    let mut first = fir(RATE, 125.0, vec![0.125, 0.25, 0.25, 0.25, 0.125], 4, 1);
    // Strong coefficients can still be below a deliberately high phase floor.
    // Their power is valid once the acoustic filter has sufficient history.
    first.min_magnitude = 100.0;
    AnalyticBankConfig {
        source_sample_rate: RATE,
        channels: vec![
            AnalyticBankChannelConfig {
                acoustic: first,
                modulation: vec![fir(250, 20.0, vec![0.25, 0.5, 0.25], 3, 1)],
            },
            AnalyticBankChannelConfig {
                acoustic: sos(RATE, 231.0, 7, 5, 4),
                modulation: vec![sos(200, 13.0, 4, 2, 1)],
            },
            AnalyticBankChannelConfig {
                // A fractional output rate is supported when there is no
                // integer-rate child to consume that stream.
                acoustic: fir(RATE, 319.0, vec![0.1, 0.2, 0.4, 0.3], 3, 2),
                modulation: vec![],
            },
        ],
    }
}

fn signal(length: usize) -> Vec<f64> {
    (0..length)
        .map(|n| {
            let t = n as f64 / f64::from(RATE);
            (0.4 + 0.1 * (TAU * 7.0 * t).cos()) * (TAU * 137.0 * t + 0.31).cos()
                + 0.13 * (TAU * 281.0 * t).sin()
        })
        .collect()
}

fn assert_outputs_equal(actual: &AnalyticBankOutput, expected: &AnalyticBankOutput) {
    assert_eq!(actual.stream_epoch, expected.stream_epoch);
    assert_eq!(actual.channels.len(), expected.channels.len());
    for (actual, expected) in actual.channels.iter().zip(&expected.channels) {
        assert_eq!(actual.acoustic, expected.acoustic);
        assert_eq!(actual.modulation, expected.modulation);
    }
}

fn assert_samples_use_epoch(output: &AnalyticBankOutput, epoch: u64) {
    assert_eq!(output.stream_epoch, epoch);
    for channel in &output.channels {
        for sample in channel
            .acoustic
            .iter()
            .chain(channel.modulation.iter().flatten())
        {
            assert_eq!(sample.stream_epoch, epoch);
        }
    }
}

fn startup(config: &AnalyticBandConfig) -> u64 {
    match &config.kernel {
        AnalyticKernel::Fir { taps } => taps.len() as u64,
        AnalyticKernel::Sos { warmup_samples, .. } => u64::from(*warmup_samples),
    }
}

#[test]
fn mixed_three_plus_two_topology_is_exactly_invariant_to_transport_chunks() {
    let cfg = config();
    let input = signal(9_013);
    let origin = 137;
    let mut whole = AnalyticBank::new(cfg.clone()).unwrap();
    let expected = whole.ingest(&input, RATE, origin).unwrap();
    let mut blocks = AnalyticBank::new(cfg).unwrap();
    let mut actual = blocks.ingest(&[], RATE, origin).unwrap();
    assert_eq!(actual.channels.len(), 3);
    let mut position = 0;
    for size in [0, 1, 7, 0, 31, 128, 3, 211].into_iter().cycle() {
        let end = (position + size).min(input.len());
        let output = blocks
            .ingest(&input[position..end], RATE, origin + position as u64)
            .unwrap();
        assert_samples_use_epoch(&output, 0);
        assert_eq!(output.channels.len(), 3);
        for (destination, source) in actual.channels.iter_mut().zip(output.channels) {
            destination.acoustic.extend(source.acoustic);
            for (to, from) in destination.modulation.iter_mut().zip(source.modulation) {
                to.extend(from);
            }
        }
        position = end;
        if position == input.len() {
            break;
        }
    }
    assert_outputs_equal(&actual, &expected);
    assert_eq!(blocks.diagnostics(), whole.diagnostics());
    assert_eq!(blocks.diagnostics().version, ANALYTIC_BANK_VERSION);
    assert!(actual.channels[2].modulation.is_empty());
    assert!(blocks.diagnostics().channels[2]
        .modulation_on_envelope_clock
        .is_empty());
    assert!(actual.channels[0]
        .acoustic
        .iter()
        .all(|sample| !sample.phase_valid));
    assert!(actual.channels[0]
        .modulation
        .iter()
        .flatten()
        .any(|sample| sample.phase_valid));
}

#[test]
fn every_nested_phase_maps_to_observed_root_frames_without_float_rounding() {
    let input = signal(139);
    let origin = (1_u64 << 53) + 37;
    for parent_phase in 0..4 {
        for child_phase in 0..3 {
            let parent = fir(RATE, 125.0, vec![0.2; 5], 4, parent_phase);
            let child = fir(250, 20.0, vec![0.25, 0.5, 0.25], 3, child_phase);
            let parent_startup = startup(&parent);
            let child_startup = startup(&child);
            let cfg = AnalyticBankConfig {
                source_sample_rate: RATE,
                channels: vec![AnalyticBankChannelConfig {
                    acoustic: parent,
                    modulation: vec![child],
                }],
            };
            let mut bank = AnalyticBank::new(cfg).unwrap();
            let output = bank.ingest(&input, RATE, origin).unwrap();
            let parent_offsets: Vec<_> = (0..input.len() as u64)
                .filter(|n| n % 4 == u64::from(parent_phase))
                .collect();
            let eligible: Vec<_> = parent_offsets
                .iter()
                .enumerate()
                .filter(|(_, offset)| **offset + 1 >= parent_startup)
                .collect();
            let child_origin = origin + *eligible[0].1;
            let expected: Vec<_> = eligible
                .iter()
                .enumerate()
                .filter(|(relative, _)| *relative % 3 == child_phase as usize)
                .map(|(relative, (_, root_offset))| {
                    (origin + **root_offset, relative as u64 + 1 >= child_startup)
                })
                .collect();
            let actual = &output.channels[0].modulation[0];
            assert_eq!(actual.len(), expected.len());
            for (sample, (index, ready)) in actual.iter().zip(expected) {
                assert_eq!(sample.source_sample_index, index);
                assert_eq!(sample.phase_origin_source_frame, child_origin);
                assert_eq!(sample.history_ready, ready);
            }
            let diagnostics = bank.diagnostics();
            let child = diagnostics.channels[0]
                .modulation_on_envelope_clock
                .first()
                .unwrap();
            assert_eq!(child.phase_origin_source_frame, Some(eligible[0].0 as u64));
            assert_eq!(child.next_source_frame, Some(parent_offsets.len() as u64));
            assert_eq!(child.samples_since_reset, eligible.len() as u64);
        }
    }
}

#[test]
fn unready_acoustic_prefix_is_suppressed_and_does_not_seed_modulation_history() {
    // At center zero, input .5 produces mixed input1. The acoustic FIR emits
    // .25,.75,1,1,...; only the entries beginning at index2 have full history.
    // A freshly started identical child receives mixed power2, so its first
    // three outputs must be .5,1.5,2 rather than a history polluted by .25/.75.
    let mut acoustic = fir(RATE, 0.0, vec![0.25, 0.5, 0.25], 1, 0);
    acoustic.min_magnitude = 10.0;
    let cfg = AnalyticBankConfig {
        source_sample_rate: RATE,
        channels: vec![AnalyticBankChannelConfig {
            acoustic,
            modulation: vec![fir(RATE, 0.0, vec![0.25, 0.5, 0.25], 1, 0)],
        }],
    };
    let mut bank = AnalyticBank::new(cfg).unwrap();
    let first = bank.ingest(&[0.5, 0.5], RATE, 89).unwrap();
    assert!(first.channels[0].modulation[0].is_empty());
    let child = bank.diagnostics().channels[0].modulation_on_envelope_clock[0].clone();
    assert_eq!(child.samples_since_reset, 0);
    assert_eq!(child.phase_origin_source_frame, None);
    let next = bank.ingest(&[0.5; 5], RATE, 91).unwrap();
    assert_eq!(next.channels[0].modulation[0].len(), 5);
    for (i, sample) in next.channels[0].modulation[0].iter().enumerate() {
        assert_eq!(sample.source_sample_index, 91 + i as u64);
        assert_eq!(sample.phase_origin_source_frame, 91);
        assert_eq!(sample.history_ready, i >= 2);
        assert_eq!(sample.re, [0.5, 1.5, 2.0, 2.0, 2.0][i]);
        assert_eq!(sample.im, 0.0);
    }
    assert!(next.channels[0]
        .acoustic
        .iter()
        .all(|sample| !sample.phase_valid));
    assert!(next.channels[0].modulation[0][2].phase_valid);
}

#[test]
fn warmed_silence_advances_the_child_clock_and_preserves_its_history() {
    let cfg = AnalyticBankConfig {
        source_sample_rate: RATE,
        channels: vec![AnalyticBankChannelConfig {
            acoustic: fir(RATE, 0.0, vec![1.0], 2, 1),
            modulation: vec![fir(500, 0.0, vec![0.25, 0.5, 0.25], 3, 1)],
        }],
    };
    let mut bank = AnalyticBank::new(cfg).unwrap();
    bank.ingest(&[0.5; 40], RATE, 0).unwrap();
    let silence = bank.ingest(&[0.0; 80], RATE, 40).unwrap();
    assert!(silence.channels[0]
        .acoustic
        .iter()
        .all(|sample| sample.history_ready && !sample.phase_valid));
    let stable_silence: Vec<_> = silence.channels[0]
        .modulation
        .iter()
        .flatten()
        .filter(|sample| sample.source_sample_index > 50)
        .collect();
    assert!(!stable_silence.is_empty());
    for sample in stable_silence {
        assert!(sample.history_ready);
        assert!(!sample.phase_valid);
        assert_eq!((sample.re, sample.im), (0.0, 0.0));
        assert_eq!(sample.phase_origin_source_frame, 1);
        assert_eq!(sample.stream_epoch, 0);
    }
    let child = bank.diagnostics().channels[0].modulation_on_envelope_clock[0].clone();
    assert_eq!(child.samples_since_reset, 60);
    assert_eq!(child.next_source_frame, Some(60));
    let resumed = bank.ingest(&[0.5; 40], RATE, 120).unwrap();
    assert!(resumed.channels[0]
        .modulation
        .iter()
        .flatten()
        .all(|sample| sample.history_ready));
    assert!(resumed.channels[0]
        .modulation
        .iter()
        .flatten()
        .any(|sample| sample.phase_valid));
    assert!(resumed.channels[0]
        .modulation
        .iter()
        .flatten()
        .all(|sample| sample.phase_origin_source_frame == 1));
}

#[test]
fn root_translation_near_u64_limit_preserves_values_and_nested_clock_identity() {
    let input = signal(193);
    let cfg = config();
    let mut zero = AnalyticBank::new(cfg.clone()).unwrap();
    let expected = zero.ingest(&input, RATE, 0).unwrap();
    for origin in [(1_u64 << 53) + 3, u64::MAX - 1_000] {
        let mut shifted = AnalyticBank::new(cfg.clone()).unwrap();
        let mut actual = shifted.ingest(&input, RATE, origin).unwrap();
        for channel in &mut actual.channels {
            for sample in channel
                .acoustic
                .iter_mut()
                .chain(channel.modulation.iter_mut().flatten())
            {
                sample.source_sample_index -= origin;
                sample.phase_origin_source_frame -= origin;
            }
        }
        assert_outputs_equal(&actual, &expected);
        assert_eq!(
            shifted.diagnostics().next_source_frame,
            Some(origin + input.len() as u64)
        );
    }
}

#[test]
fn invalid_root_blocks_leave_all_channels_and_child_histories_unchanged() {
    let cfg = config();
    let prefix = signal(203);
    let next = signal(79);
    let mut bank = AnalyticBank::new(cfg.clone()).unwrap();
    let mut control = AnalyticBank::new(cfg).unwrap();
    bank.ingest(&prefix, RATE, 100).unwrap();
    control.ingest(&prefix, RATE, 100).unwrap();
    let before = bank.diagnostics();
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(bank.ingest(&[0.1, 0.2, invalid], RATE, 900).is_err());
        assert_eq!(bank.diagnostics(), before);
    }
    assert!(bank.ingest(&next, RATE + 1, 303).is_err());
    assert!(bank.ingest(&next, RATE, 302).is_err());
    assert!(bank.ingest(&[0.0], RATE, u64::MAX).is_err());
    assert_eq!(bank.diagnostics(), before);
    assert_outputs_equal(
        &bank.ingest(&next, RATE, 303).unwrap(),
        &control.ingest(&next, RATE, 303).unwrap(),
    );
}

fn assert_like_fresh(actual: &AnalyticBankOutput, mut expected: AnalyticBankOutput, epoch: u64) {
    expected.stream_epoch = epoch;
    for channel in &mut expected.channels {
        for sample in channel
            .acoustic
            .iter_mut()
            .chain(channel.modulation.iter_mut().flatten())
        {
            sample.stream_epoch = epoch;
        }
    }
    assert_samples_use_epoch(actual, epoch);
    assert_outputs_equal(actual, &expected);
}

#[test]
fn a_gap_reset_or_rate_reconfiguration_restarts_every_level_in_one_bank_epoch() {
    let mut cfg = config();
    let input = signal(203);
    let mut bank = AnalyticBank::new(cfg.clone()).unwrap();
    bank.ingest(&input, RATE, 41).unwrap();
    let mut fresh = AnalyticBank::new(cfg.clone()).unwrap();
    let after_gap = bank.ingest(&input, RATE, 900).unwrap();
    assert_like_fresh(&after_gap, fresh.ingest(&input, RATE, 900).unwrap(), 1);
    bank.reset().unwrap();
    assert_eq!(bank.diagnostics().stream_epoch, 2);
    assert_eq!(bank.diagnostics().phase_origin_source_frame, None);
    assert_eq!(bank.diagnostics().next_source_frame, None);
    let mut fresh = AnalyticBank::new(cfg.clone()).unwrap();
    assert_like_fresh(
        &bank.ingest(&input, RATE, 3).unwrap(),
        fresh.ingest(&input, RATE, 3).unwrap(),
        2,
    );

    cfg.source_sample_rate = 800;
    for channel in &mut cfg.channels {
        channel.acoustic.source_sample_rate = 800;
        for child in &mut channel.modulation {
            child.source_sample_rate = 800 / channel.acoustic.decimation;
        }
    }
    bank.reconfigure(cfg.clone()).unwrap();
    assert_eq!(bank.diagnostics().stream_epoch, 3);
    assert_eq!(bank.config().source_sample_rate, 800);
    let mut fresh = AnalyticBank::new(cfg).unwrap();
    assert_like_fresh(
        &bank.ingest(&input, 800, 71).unwrap(),
        fresh.ingest(&input, 800, 71).unwrap(),
        3,
    );
}

#[test]
fn malformed_later_channel_reconfiguration_cannot_partially_replace_earlier_channels() {
    let cfg = config();
    let input = signal(97);
    let mut bank = AnalyticBank::new(cfg.clone()).unwrap();
    let mut control = AnalyticBank::new(cfg.clone()).unwrap();
    bank.ingest(&input, RATE, 0).unwrap();
    control.ingest(&input, RATE, 0).unwrap();
    let before = bank.diagnostics();
    let mut invalid = cfg;
    invalid.channels[0].acoustic.center_hz = 10.0;
    invalid.channels[1]
        .modulation
        .first_mut()
        .unwrap()
        .source_sample_rate = 201;
    assert!(bank.reconfigure(invalid).is_err());
    assert_eq!(bank.diagnostics(), before);
    assert_eq!(bank.config().channels[0].acoustic.center_hz, 125.0);
    assert_outputs_equal(
        &bank.ingest(&input, RATE, 97).unwrap(),
        &control.ingest(&input, RATE, 97).unwrap(),
    );
}

#[test]
fn bank_rejects_incompatible_rates_and_filters_but_allows_acoustic_only_fractional_output() {
    let good = config();
    assert!(AnalyticBank::new(good.clone()).is_ok());
    let mut cases = Vec::new();
    let mut bad = good.clone();
    bad.channels.clear();
    cases.push(bad);
    let mut bad = good.clone();
    bad.source_sample_rate = 0;
    cases.push(bad);
    let mut bad = good.clone();
    bad.channels[2].acoustic.source_sample_rate = RATE + 1;
    cases.push(bad);
    let mut bad = good.clone();
    bad.channels[0].acoustic.decimation = 3;
    cases.push(bad);
    let mut bad = good.clone();
    bad.channels[0]
        .modulation
        .first_mut()
        .unwrap()
        .source_sample_rate = 251;
    cases.push(bad);
    let mut bad = good.clone();
    bad.channels[1].modulation.first_mut().unwrap().kernel = AnalyticKernel::Fir { taps: vec![] };
    cases.push(bad);
    let mut bad = good;
    bad.channels[2].acoustic.min_magnitude = f64::NAN;
    cases.push(bad);
    for invalid in cases {
        assert!(AnalyticBank::new(invalid).is_err());
    }
}

#[test]
fn empty_input_never_changes_any_clock_or_branch_topology() {
    let mut bank = AnalyticBank::new(config()).unwrap();
    for initialized in [false, true] {
        if initialized {
            bank.ingest(&signal(203), RATE, 100).unwrap();
        }
        let before = bank.diagnostics();
        for start in [0, 900, u64::MAX] {
            let output = bank.ingest(&[], 0, start).unwrap();
            assert_eq!(output.channels.len(), 3);
            assert!(output
                .channels
                .iter()
                .all(|channel| channel.acoustic.is_empty()
                    && channel.modulation.iter().all(Vec::is_empty)));
            assert_eq!(output.stream_epoch, before.stream_epoch);
            assert_eq!(bank.diagnostics(), before);
        }
    }
}

fn numerical_fault_config() -> AnalyticBankConfig {
    AnalyticBankConfig {
        source_sample_rate: RATE,
        channels: vec![
            AnalyticBankChannelConfig {
                acoustic: fir(RATE, 0.0, vec![1.0], 1, 0),
                modulation: vec![],
            },
            AnalyticBankChannelConfig {
                acoustic: fir(RATE, 0.0, vec![1.0], 1, 0),
                modulation: vec![fir(RATE, 0.0, vec![1.0], 1, 0)],
            },
        ],
    }
}

#[test]
fn derived_power_or_child_arithmetic_failure_faults_the_whole_bank_until_recovery() {
    // 1e200 overflows squared power while acoustic outputs remain finite.
    // 5e153 gives finite power1e308 but overflows the child's factor-two mixer.
    for bad_input in [1e200, 5e153, f64::MAX] {
        let cfg = numerical_fault_config();
        let mut bank = AnalyticBank::new(cfg.clone()).unwrap();
        bank.ingest(&[0.25], RATE, 0).unwrap();
        assert!(bank.ingest(&[0.1, bad_input, 0.2], RATE, 1).is_err());
        assert!(bank.diagnostics().faulted);
        assert!(bank.ingest(&[0.0], RATE, 1).is_err());
        assert!(
            bank.ingest(&[0.0], RATE, 900).is_err(),
            "a source gap must not conceal a bank fault"
        );
        bank.reset().unwrap();
        assert!(!bank.diagnostics().faulted);
        let mut fresh = AnalyticBank::new(cfg.clone()).unwrap();
        assert_like_fresh(
            &bank.ingest(&[0.25, 0.5], RATE, 19).unwrap(),
            fresh.ingest(&[0.25, 0.5], RATE, 19).unwrap(),
            1,
        );
        assert!(bank.ingest(&[bad_input], RATE, 21).is_err());
        bank.reconfigure(cfg.clone()).unwrap();
        assert!(!bank.diagnostics().faulted);
        let mut fresh = AnalyticBank::new(cfg).unwrap();
        assert_like_fresh(
            &bank.ingest(&[0.25], RATE, 19).unwrap(),
            fresh.ingest(&[0.25], RATE, 19).unwrap(),
            2,
        );
    }
}

#[test]
fn an_acoustic_only_channel_does_not_needlessly_square_large_finite_coefficients() {
    let mut cfg = numerical_fault_config();
    cfg.channels.truncate(1);
    let mut bank = AnalyticBank::new(cfg).unwrap();
    let output = bank.ingest(&[1e200], RATE, 0).unwrap();
    assert_eq!(output.channels[0].acoustic[0].re, 2e200);
    assert!(output.channels[0].modulation.is_empty());
    assert!(!bank.diagnostics().faulted);
}

#[test]
fn future_input_cannot_change_either_level_of_previously_available_output() {
    let cfg = config();
    let prefix = signal(67);
    let mut prefix_only = AnalyticBank::new(cfg.clone()).unwrap();
    let expected = prefix_only.ingest(&prefix, RATE, 97).unwrap();
    for future in [vec![0.0; 100], vec![0.9; 100], signal(100)] {
        let mut input = prefix.clone();
        input.extend(future);
        let mut whole = AnalyticBank::new(cfg.clone()).unwrap();
        let actual = whole.ingest(&input, RATE, 97).unwrap();
        for (actual, expected) in actual.channels.iter().zip(&expected.channels) {
            assert_eq!(
                &actual.acoustic[..expected.acoustic.len()],
                expected.acoustic.as_slice()
            );
            for (actual, expected) in actual.modulation.iter().zip(&expected.modulation) {
                assert_eq!(&actual[..expected.len()], expected.as_slice());
            }
        }
    }
}

fn parallel_config() -> AnalyticBankConfig {
    let mut cfg = config();
    cfg.channels.truncate(1);
    cfg.channels[0]
        .modulation
        .extend([sos(250, 37.0, 11, 5, 4), fir(250, 61.0, vec![0.2; 5], 7, 6)]);
    cfg
}

#[test]
fn legacy_config_input_migrates_to_canonical_arrays_without_changing_outputs() {
    let canonical = config();
    let mut legacy = serde_json::to_value(&canonical).unwrap();
    for channel in legacy["channels"].as_array_mut().unwrap() {
        channel["modulation"] = channel["modulation"]
            .as_array()
            .unwrap()
            .first()
            .cloned()
            .unwrap_or(serde_json::Value::Null);
    }
    let migrated: AnalyticBankConfig = serde_json::from_value(legacy.clone()).unwrap();
    assert_eq!(migrated, canonical);
    assert_eq!(
        serde_json::to_value(&migrated).unwrap(),
        serde_json::to_value(&canonical).unwrap()
    );
    let input = signal(303);
    assert_eq!(
        AnalyticBank::new(migrated)
            .unwrap()
            .ingest(&input, RATE, 71)
            .unwrap(),
        AnalyticBank::new(canonical)
            .unwrap()
            .ingest(&input, RATE, 71)
            .unwrap()
    );
    for invalid in [
        serde_json::json!(true),
        serde_json::json!(3),
        serde_json::json!([null]),
        serde_json::json!({"unknown": 1}),
    ] {
        legacy["channels"][0]["modulation"] = invalid;
        assert!(serde_json::from_value::<AnalyticBankConfig>(legacy.clone()).is_err());
    }
    let cfg = parallel_config();
    assert_eq!(
        serde_json::from_value::<AnalyticBankConfig>(serde_json::to_value(&cfg).unwrap()).unwrap(),
        cfg
    );
    assert_eq!(ANALYTIC_BANK_VERSION, "analytic-bank/2");
}

#[test]
fn parallel_children_match_isolated_branches_and_arbitrary_transport_chunks() {
    let cfg = parallel_config();
    let input = signal(9_013);
    for origin in [(1_u64 << 53) + 37, u64::MAX - 20_000] {
        let mut whole = AnalyticBank::new(cfg.clone()).unwrap();
        let expected = whole.ingest(&input, RATE, origin).unwrap();
        assert_eq!(expected.channels[0].modulation.len(), 3);
        for (index, child) in cfg.channels[0].modulation.iter().enumerate() {
            let mut isolated = cfg.clone();
            isolated.channels[0].modulation = vec![child.clone()];
            let output = AnalyticBank::new(isolated)
                .unwrap()
                .ingest(&input, RATE, origin)
                .unwrap();
            assert_eq!(expected.channels[0].acoustic, output.channels[0].acoustic);
            assert_eq!(
                expected.channels[0].modulation[index],
                output.channels[0].modulation[0]
            );
        }
        let mut blocks = AnalyticBank::new(cfg.clone()).unwrap();
        let mut actual = blocks.ingest(&[], 0, u64::MAX).unwrap();
        assert_eq!(actual.channels[0].modulation, vec![vec![], vec![], vec![]]);
        let mut position = 0;
        for size in [0, 1, 7, 128, 31, 997].into_iter().cycle() {
            let end = (position + size).min(input.len());
            let output = blocks
                .ingest(&input[position..end], RATE, origin + position as u64)
                .unwrap();
            for (to, from) in actual.channels.iter_mut().zip(output.channels) {
                to.acoustic.extend(from.acoustic);
                for (to, from) in to.modulation.iter_mut().zip(from.modulation) {
                    to.extend(from);
                }
            }
            position = end;
            if position == input.len() {
                break;
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(blocks.diagnostics(), whole.diagnostics());
    }
}

#[test]
fn sibling_grids_and_readiness_follow_independent_analytic_clock_oracles() {
    let cfg = AnalyticBankConfig {
        source_sample_rate: RATE,
        channels: vec![AnalyticBankChannelConfig {
            acoustic: fir(RATE, 0.0, vec![0.25, 0.5, 0.25], 2, 1),
            modulation: vec![
                fir(500, 0.0, vec![1.0], 2, 1),
                fir(500, 0.0, vec![0.25, 0.5, 0.25], 3, 0),
                sos(500, 0.0, 5, 4, 3),
            ],
        }],
    };
    let origin = (1_u64 << 53) + 73;
    let mut bank = AnalyticBank::new(cfg.clone()).unwrap();
    let output = bank.ingest(&[0.5; 48], RATE, origin).unwrap();
    // Parent emits at odd offsets; offset 3 is the first full-history value.
    // Each child starts at that same actual source frame, with its own grid.
    for (child, child_config) in output.channels[0]
        .modulation
        .iter()
        .zip(&cfg.channels[0].modulation)
    {
        let expected: Vec<_> = (0_u64..23)
            .filter(|ordinal| {
                ordinal % u64::from(child_config.decimation)
                    == u64::from(child_config.decimation_phase)
            })
            .map(|ordinal| {
                (
                    origin + 3 + 2 * ordinal,
                    ordinal + 1 >= startup(child_config),
                )
            })
            .collect();
        assert_eq!(child.len(), expected.len());
        for (sample, (index, ready)) in child.iter().zip(expected) {
            assert_eq!(sample.source_sample_index, index);
            assert_eq!(sample.phase_origin_source_frame, origin + 3);
            assert_eq!(sample.history_ready, ready);
        }
    }
    assert_eq!(output.channels[0].modulation[1][0].re, 0.5);
    assert_eq!(output.channels[0].modulation[1][1].re, 2.0);
    // All siblings continue through known zero power without changing origins.
    let silent = bank.ingest(&[0.0; 80], RATE, origin + 48).unwrap();
    for child in &silent.channels[0].modulation {
        assert!(!child.is_empty());
        assert!(child
            .iter()
            .all(|sample| sample.history_ready && sample.phase_origin_source_frame == origin + 3));
    }
    for child in &bank.diagnostics().channels[0].modulation_on_envelope_clock {
        assert_eq!(child.samples_since_reset, 63);
        assert_eq!(child.phase_origin_source_frame, Some(1));
    }
}

#[test]
fn multichild_future_prefix_and_gap_reset_remain_causal() {
    let cfg = parallel_config();
    let prefix = signal(67);
    let origin = (1_u64 << 53) + 7;
    let expected = AnalyticBank::new(cfg.clone())
        .unwrap()
        .ingest(&prefix, RATE, origin)
        .unwrap();
    for future in [vec![0.0; 100], vec![0.9; 100], signal(100)] {
        let mut input = prefix.clone();
        input.extend(future);
        let mut bank = AnalyticBank::new(cfg.clone()).unwrap();
        let actual = bank.ingest(&input, RATE, origin).unwrap();
        for (actual, expected) in std::iter::once(&actual.channels[0].acoustic)
            .chain(&actual.channels[0].modulation)
            .zip(
                std::iter::once(&expected.channels[0].acoustic)
                    .chain(&expected.channels[0].modulation),
            )
        {
            assert_eq!(&actual[..expected.len()], expected.as_slice());
        }
        let gap_origin = origin + 1000;
        let fresh = AnalyticBank::new(cfg.clone())
            .unwrap()
            .ingest(&prefix, RATE, gap_origin)
            .unwrap();
        assert_like_fresh(&bank.ingest(&prefix, RATE, gap_origin).unwrap(), fresh, 1);
        bank.reset().unwrap();
        assert_like_fresh(
            &bank.ingest(&prefix, RATE, origin).unwrap(),
            expected.clone(),
            2,
        );
    }
}

#[test]
fn invalid_later_sibling_reconfiguration_preserves_all_existing_state() {
    let cfg = parallel_config();
    let input = signal(103);
    let mut bank = AnalyticBank::new(cfg.clone()).unwrap();
    let mut control = AnalyticBank::new(cfg.clone()).unwrap();
    bank.ingest(&input, RATE, 11).unwrap();
    control.ingest(&input, RATE, 11).unwrap();
    let before = bank.diagnostics();
    let mut invalid = cfg;
    invalid.channels[0].modulation[0].center_hz = 19.0;
    invalid.channels[0].modulation[2].source_sample_rate += 1;
    assert!(bank.reconfigure(invalid).is_err());
    assert_eq!(bank.diagnostics(), before);
    assert_eq!(bank.config(), control.config());
    assert_eq!(
        bank.ingest(&input, RATE, 114).unwrap(),
        control.ingest(&input, RATE, 114).unwrap()
    );
}

#[test]
fn numerical_failure_in_later_sibling_discards_block_and_faults_the_whole_bank() {
    let cfg = AnalyticBankConfig {
        source_sample_rate: RATE,
        channels: vec![AnalyticBankChannelConfig {
            acoustic: fir(RATE, 0.0, vec![1.0], 1, 0),
            modulation: vec![
                fir(RATE, 0.0, vec![1.0], 1, 0),
                fir(RATE, 0.0, vec![1e308], 1, 0),
            ],
        }],
    };
    let mut bank = AnalyticBank::new(cfg.clone()).unwrap();
    bank.ingest(&[0.1], RATE, 0).unwrap();
    // Parent and first child remain finite; only the second child's gain overflows.
    let error = bank.ingest(&[1.0], RATE, 1).unwrap_err();
    assert!(error.to_string().contains("modulation 1"));
    assert!(bank.diagnostics().faulted);
    assert!(bank.ingest(&[0.0], RATE, 2).is_err());
    bank.reset().unwrap();
    let fresh = AnalyticBank::new(cfg)
        .unwrap()
        .ingest(&[0.1], RATE, 19)
        .unwrap();
    assert_like_fresh(&bank.ingest(&[0.1], RATE, 19).unwrap(), fresh, 1);
}
