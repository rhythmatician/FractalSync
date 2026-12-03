#![cfg(feature = "experimental-analytic-band")]

#[allow(dead_code)]
#[path = "support/analytic_bank_fixture.rs"]
mod fixture;

use runtime_core::analytic_band::AnalyticBandSample;
use runtime_core::analytic_bank::{AnalyticBank, AnalyticBankChannelOutput, AnalyticBankOutput};
use sha2::{Digest, Sha256};

fn check_stage(
    samples: &[AnalyticBandSample],
    oracle: &fixture::Stage,
    origin: u64,
    epoch: u64,
) -> f64 {
    assert_eq!(samples.len(), oracle.count);
    assert_eq!(
        samples.iter().filter(|s| s.history_ready).count(),
        oracle.history_ready_count
    );
    assert_eq!(
        samples.iter().filter(|s| s.phase_valid).count(),
        oracle.phase_valid_count
    );
    assert_eq!(
        samples
            .iter()
            .find(|s| s.history_ready)
            .map(|s| s.source_sample_index - origin),
        oracle.first_ready_source_offset
    );
    assert!(samples.iter().all(|s| s.stream_epoch == epoch));
    assert!(samples
        .iter()
        .all(|s| Some(s.phase_origin_source_frame - origin) == oracle.phase_origin_offset));
    let mut max_error = 0.0_f64;
    for point in &oracle.checkpoints {
        let index = samples
            .binary_search_by_key(&(origin + point.source_offset), |s| s.source_sample_index)
            .unwrap();
        let sample = &samples[index];
        assert_eq!(
            sample.phase_origin_source_frame,
            origin + point.phase_origin_offset
        );
        assert_eq!(sample.history_ready, point.history_ready);
        let error = (sample.re - point.re).hypot(sample.im - point.im);
        max_error = max_error.max(error);
        assert!(
            error < 2.0e-9,
            "offset {} discrepancy {error:e}",
            point.source_offset
        );
    }
    max_error
}

fn extend(accumulated: &mut AnalyticBankOutput, next: AnalyticBankOutput) {
    assert_eq!(accumulated.stream_epoch, next.stream_epoch);
    for (dest, source) in accumulated.channels.iter_mut().zip(next.channels) {
        dest.acoustic.extend(source.acoustic);
        dest.modulation.extend(source.modulation);
    }
}

#[test]
fn fully_warmed_bank_matches_independent_oracle_and_preserves_root_clock() {
    let reference = fixture::reference();
    let coefficients = fixture::band::reference();
    assert_eq!(reference.schema, "analytic-bank-scipy-reference/1");
    assert_eq!(reference.source_sample_rate, fixture::RATE);
    assert_eq!(reference.sample_count, fixture::SAMPLE_COUNT);
    assert_eq!(reference.common_pre_roll_seconds, 16.0);
    assert_eq!(
        reference.coefficient_reference_sha256,
        format!(
            "{:x}",
            Sha256::digest(include_bytes!("fixtures/analytic-band-reference.json"))
        )
    );
    let input = fixture::input();
    assert!(input.iter().all(|x| x.abs() < 1.0));
    let origin = (1_u64 << 53) + 137;
    let mut max_error = 0.0_f64;
    for policy in &reference.policies {
        let config = policy.config(&coefficients);
        let mut bank = AnalyticBank::new(config.clone()).unwrap();
        let whole = bank.ingest(&input, fixture::RATE, origin).unwrap();
        assert_eq!(whole.stream_epoch, 0);
        assert_eq!(whole.channels.len(), 3);
        for (channel, oracle) in whole.channels.iter().zip(&policy.channels) {
            max_error = max_error.max(check_stage(&channel.acoustic, &oracle.acoustic, origin, 0));
            max_error = max_error.max(check_stage(
                &channel.modulation,
                &oracle.modulation,
                origin,
                0,
            ));
            if !channel.modulation.is_empty() {
                let first_upstream_ready =
                    channel.acoustic.iter().find(|s| s.history_ready).unwrap();
                assert_eq!(
                    channel.modulation[0].phase_origin_source_frame,
                    first_upstream_ready.source_sample_index
                );
                assert!(channel
                    .modulation
                    .iter()
                    .filter(|s| s.source_sample_index >= origin + 16 * u64::from(fixture::RATE))
                    .all(|s| s.history_ready));
                // Warmed silence must continue to advance the envelope clock;
                // phase magnitude is not a gate for valid upstream history.
                assert!(channel.acoustic.iter().any(|s| s.source_sample_index
                    > origin + 25 * u64::from(fixture::RATE)
                    && s.source_sample_index < origin + 26 * u64::from(fixture::RATE)
                    && !s.phase_valid
                    && s.history_ready));
                assert!(channel.modulation.iter().any(|s| s.source_sample_index
                    > origin + 25 * u64::from(fixture::RATE)
                    && s.source_sample_index < origin + 26 * u64::from(fixture::RATE)
                    && s.history_ready));
            }
        }

        let mut partitioned = AnalyticBank::new(config).unwrap();
        let mut stitched = AnalyticBankOutput {
            stream_epoch: 0,
            channels: (0..3)
                .map(|_| AnalyticBankChannelOutput {
                    acoustic: Vec::new(),
                    modulation: Vec::new(),
                })
                .collect(),
        };
        let mut offset = 0;
        for size in [1_usize, 127, 0, 64, 997, 13, 512].into_iter().cycle() {
            let end = (offset + size).min(input.len());
            extend(
                &mut stitched,
                partitioned
                    .ingest(&input[offset..end], fixture::RATE, origin + offset as u64)
                    .unwrap(),
            );
            offset = end;
            if offset == input.len() {
                break;
            }
        }
        assert_eq!(
            whole, stitched,
            "{} changed with chunk boundaries",
            policy.name
        );

        // A gap rebuilds all levels from eligible fresh history. Its prefix is
        // exactly the original run, with root identities and epoch translated.
        let gap_origin = origin + input.len() as u64 + 4096;
        let restart = bank
            .ingest(
                &input[..2 * fixture::RATE as usize],
                fixture::RATE,
                gap_origin,
            )
            .unwrap();
        assert_eq!(restart.stream_epoch, 1);
        for (fresh, original) in restart.channels.iter().zip(&whole.channels) {
            let prefix_end = origin + 2 * u64::from(fixture::RATE);
            assert_eq!(
                fresh.acoustic.len(),
                original
                    .acoustic
                    .iter()
                    .take_while(|s| s.source_sample_index < prefix_end)
                    .count()
            );
            assert_eq!(
                fresh.modulation.len(),
                original
                    .modulation
                    .iter()
                    .take_while(|s| s.source_sample_index < prefix_end)
                    .count()
            );
            for (actual, earlier) in fresh
                .acoustic
                .iter()
                .zip(&original.acoustic)
                .chain(fresh.modulation.iter().zip(&original.modulation))
            {
                assert_eq!(
                    actual.source_sample_index - gap_origin,
                    earlier.source_sample_index - origin
                );
                assert_eq!(
                    actual.phase_origin_source_frame - gap_origin,
                    earlier.phase_origin_source_frame - origin
                );
                assert_eq!(actual.stream_epoch, 1);
                assert_eq!(
                    (
                        actual.re,
                        actual.im,
                        actual.history_ready,
                        actual.phase_valid
                    ),
                    (
                        earlier.re,
                        earlier.im,
                        earlier.history_ready,
                        earlier.phase_valid
                    )
                );
            }
        }
    }
    eprintln!("warmed bank independent SciPy maximum complex discrepancy: {max_error:e}");
}
