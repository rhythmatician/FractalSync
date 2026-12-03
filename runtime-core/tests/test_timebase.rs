//! Deterministic acceptance tests for the canonical sample-clock timebase
//! (issue #91). These prove the transport/timing/scheduling invariants
//! without any browser, AudioWorklet, or wall clock.

use runtime_core::controller::{HOP_LENGTH, SAMPLE_RATE, WINDOW_FRAMES};
use runtime_core::features::BASE_FEATURES_PER_FRAME;
use runtime_core::timebase::{
    cycle_observation_from_tick, AnalysisTick, AnalysisTimebase, ResetReason, StreamingResampler,
    TimebaseError, CANONICAL_HOP_LENGTH, CANONICAL_SAMPLE_RATE, CYCLE_OBSERVATION_CHANNELS,
};

/// A deterministic test signal (ramp) so resampling output is predictable.
fn ramp(n: usize) -> Vec<f32> {
    (0..n).map(|i| i as f32).collect()
}

#[test]
fn constants_match_runtime_authority() {
    assert_eq!(CANONICAL_SAMPLE_RATE, SAMPLE_RATE);
    assert_eq!(CANONICAL_HOP_LENGTH, HOP_LENGTH);
    assert_eq!(CANONICAL_SAMPLE_RATE, 48_000);
    assert_eq!(CANONICAL_HOP_LENGTH, 1_024);
}

#[test]
fn last_fft_frame_exposes_the_dominant_causal_band() {
    let input: Vec<f32> = (0..4096)
        .map(|i| (std::f64::consts::TAU * 573.0 * i as f64 / 48_000.0).sin() as f32)
        .collect();
    let ticks = AnalysisTimebase::new().ingest(&input, 48_000, 0).unwrap();
    let bands = ticks.last().unwrap().band_envelopes;
    assert!(bands[2] > 0.1);
    assert!(bands.iter().enumerate().all(|(i, &value)| i == 2 || value < bands[2] / 100.0));
}

#[test]
fn live_tick_chroma_matches_offline_extractor_at_the_same_boundary() {
    let input: Vec<f32> = (0..8192)
        .map(|i| (std::f64::consts::TAU * 440.0 * i as f64 / 48_000.0).sin() as f32)
        .collect();
    let ticks = AnalysisTimebase::new().ingest(&input, 48_000, 0).unwrap();
    let offline = runtime_core::features::FeatureExtractor::default()
        .extract_reprise_chroma(&input);
    let live = ticks.last().unwrap().reprise_chroma;
    assert_eq!(&live, offline.last().unwrap());
    assert!(live[9] > 0.6);
}

#[test]
fn passthrough_resampler_is_identity() {
    let mut r = StreamingResampler::new(48_000, 48_000);
    let block = ramp(500);
    let out = r.process(&block);
    assert_eq!(out, block);
}

#[test]
fn resampler_is_chunk_partition_invariant() {
    // The same 44.1 kHz source stream, supplied as one chunk vs many small
    // chunks, must produce the same canonical output (within float rounding).
    let total = 4410; // 0.1 s at 44.1 kHz
    let source = ramp(total);

    let mut one = StreamingResampler::new(44_100, 48_000);
    let whole = one.process(&source);

    let mut many = StreamingResampler::new(44_100, 48_000);
    let mut stitched = Vec::new();
    let mut pos = 0;
    // Arbitrary, uneven partition.
    for chunk in [7usize, 128, 1, 1000, 333, 64, 2048] {
        let end = (pos + chunk).min(total);
        stitched.extend(many.process(&source[pos..end]));
        pos = end;
        if pos >= total {
            break;
        }
    }
    if pos < total {
        stitched.extend(many.process(&source[pos..]));
    }

    assert_eq!(
        whole.len(),
        stitched.len(),
        "chunk partitioning changed canonical output length"
    );
    for (a, b) in whole.iter().zip(stitched.iter()) {
        assert!((a - b).abs() < 1e-3, "resample mismatch {a} vs {b}");
    }
}

#[test]
fn resampler_preserves_duration_within_rounding() {
    // 1.0 s at 44.1 kHz → ~48000 canonical samples (±1 for phase rounding).
    let mut r = StreamingResampler::new(44_100, 48_000);
    let source = vec![0.0f32; 44_100];
    let mut out = r.process(&source);
    out.extend(r.flush());
    let expected = 48_000usize;
    assert!(
        (out.len() as i64 - expected as i64).abs() <= 1,
        "expected ~{expected} canonical samples, got {}",
        out.len()
    );
}

#[test]
fn flush_recovers_deferred_final_sample() {
    // Without flush, the final boundary output is deferred; flush recovers it.
    let mut r = StreamingResampler::new(44_100, 48_000);
    let source = vec![1.0f32; 44_100];
    let streamed = r.process(&source);
    let flushed = r.flush();
    assert!(
        !flushed.is_empty() || streamed.len() >= 47_999,
        "flush should recover the deferred tail (streamed={}, flushed={})",
        streamed.len(),
        flushed.len()
    );
    assert!(streamed.len() + flushed.len() >= 47_999);
}

#[test]
fn exactly_once_and_in_order() {
    let mut tb = AnalysisTimebase::new();
    // Feed 3 non-overlapping blocks at 48 kHz.
    for b in 0..3u64 {
        let start = b * 1024;
        tb.ingest(&vec![0.0f32; 1024], 48_000, start).unwrap();
    }
    let d = tb.diagnostics();
    assert_eq!(d.source_frames_ingested, 3072);
    assert_eq!(d.detected_gaps, 0);
    assert_eq!(d.detected_overlaps, 0);
}

#[test]
fn overlap_is_rejected_as_transport_bug() {
    let mut tb = AnalysisTimebase::new();
    tb.ingest(&vec![0.0f32; 1024], 48_000, 0).unwrap();
    // Re-ingest an overlapping block → error + overlap counter.
    let err = tb.ingest(&vec![0.0f32; 1024], 48_000, 512);
    assert!(matches!(err, Err(TimebaseError::Overlap { .. })));
    assert_eq!(tb.diagnostics().detected_overlaps, 1);
}

#[test]
fn gap_triggers_epoch_reset_without_fabricating_pcm() {
    let mut tb = AnalysisTimebase::new();
    tb.ingest(&vec![0.0f32; 1024], 48_000, 0).unwrap();
    let epoch_before = tb.diagnostics().stream_epoch;
    // Jump forward, leaving a gap of 2048 source frames.
    tb.ingest(&vec![0.0f32; 1024], 48_000, 3072).unwrap();
    let d = tb.diagnostics();
    assert_eq!(d.detected_gaps, 1);
    assert_eq!(d.stream_epoch, epoch_before + 1);
    // Canonical position restarts after the gap (no fabricated samples).
    assert_eq!(d.canonical_sample_index, 1024);
}

#[test]
fn hop_boundaries_are_exact_1024_canonical_samples() {
    let mut tb = AnalysisTimebase::new();
    // Feed 1 s of 48 kHz audio in irregular chunks; collect all ticks.
    let mut all_ticks = Vec::new();
    let mut pos = 0u64;
    let total = 48_000usize;
    let source = vec![0.0f32; total];
    for chunk in [1000usize, 128, 5000, 333, 4096, 7, 8192] {
        let end = (pos as usize + chunk).min(total);
        let ticks = tb
            .ingest(&source[pos as usize..end], 48_000, pos)
            .unwrap();
        all_ticks.extend(ticks);
        pos = end as u64;
        if pos as usize >= total {
            break;
        }
    }
    if (pos as usize) < total {
        all_ticks.extend(tb.ingest(&source[pos as usize..], 48_000, pos).unwrap());
    }

    assert!(!all_ticks.is_empty());
    // First tick at exactly HOP_LENGTH; each subsequent exactly +HOP_LENGTH.
    assert_eq!(all_ticks[0].sample_index, HOP_LENGTH as u64);
    for w in all_ticks.windows(2) {
        assert_eq!(w[1].sample_index - w[0].sample_index, HOP_LENGTH as u64);
    }
    // dt_seconds is the canonical hop duration.
    let expected_dt = HOP_LENGTH as f64 / SAMPLE_RATE as f64;
    for t in &all_ticks {
        assert!((t.dt_seconds - expected_dt).abs() < 1e-12);
        // Timestamps derive from sample_index.
        assert!((t.time_seconds - t.sample_index as f64 / SAMPLE_RATE as f64).abs() < 1e-12);
    }
}

#[test]
fn known_duration_stream_neither_gains_nor_loses_samples() {
    let mut tb = AnalysisTimebase::new();
    let total = 48_000usize; // exactly 1 s at 48 kHz
    let source = vec![0.0f32; total];
    tb.ingest(&source, 48_000, 0).unwrap();
    let d = tb.diagnostics();
    assert_eq!(d.canonical_sample_index, total as u64);
    assert!((d.time_seconds - 1.0).abs() < 1e-9);
}

#[test]
fn irregular_cadence_does_not_alter_tick_positions() {
    // Simulate irregular render/main-thread cadence by feeding the same
    // stream in two different chunkings; tick sample indices must match.
    let total = 20_000usize;
    let source = vec![0.0f32; total];

    let collect = |chunks: &[usize]| -> Vec<u64> {
        let mut tb = AnalysisTimebase::new();
        let mut idxs = Vec::new();
        let mut pos = 0usize;
        for &c in chunks {
            let end = (pos + c).min(total);
            for t in tb.ingest(&source[pos..end], 48_000, pos as u64).unwrap() {
                idxs.push(t.sample_index);
            }
            pos = end;
            if pos >= total {
                break;
            }
        }
        if pos < total {
            for t in tb.ingest(&source[pos..], 48_000, pos as u64).unwrap() {
                idxs.push(t.sample_index);
            }
        }
        idxs
    };

    let steady = collect(&[128, 128, 128, 128, 128, 128, 128, 128]);
    let bursty = collect(&[1, 4096, 13, 2048, 999, 128]);
    assert_eq!(steady, bursty, "cadence changed analysis tick positions");
}

#[test]
fn restart_bumps_epoch_and_resets_schedule() {
    let mut tb = AnalysisTimebase::new();
    tb.ingest(&vec![0.0f32; 4096], 48_000, 0).unwrap();
    let e0 = tb.diagnostics().stream_epoch;
    tb.reset(ResetReason::Stop);
    assert_eq!(tb.diagnostics().stream_epoch, e0 + 1);
    assert_eq!(tb.diagnostics().canonical_sample_index, 0);
    // After restart, the first new tick is again at HOP_LENGTH.
    let ticks = tb.ingest(&vec![0.0f32; 2048], 48_000, 0).unwrap();
    assert_eq!(ticks[0].sample_index, HOP_LENGTH as u64);
    assert_eq!(ticks[0].stream_epoch, e0 + 1);
}

#[test]
fn reset_clears_history_post_reset_features_are_new_signal_only() {
    // PRODUCTION-PATH PARITY (epoch hygiene): after a reset (song change,
    // mic reconnect, detected gap), the first feature windows of the new
    // epoch must depend ONLY on the new signal. reset() previously kept
    // `history`, so post-reset windows could contain previous-epoch audio —
    // catastrophic for CycleBank, where an epoch boundary is a song change.
    //
    // Two radically different signals: a 220 Hz tone, then silence. If any
    // pre-reset audio leaked into post-reset features, the post-reset
    // features would differ from a fresh timebase fed only the second
    // signal.
    let tone: Vec<f32> = (0..48_000usize)
        .map(|i| {
            let t = i as f32 / 48_000.0;
            0.5 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
        })
        .collect();
    let silence = vec![0.0f32; 48_000];

    // Path A: tone → reset → silence.
    let mut tb = AnalysisTimebase::new();
    tb.ingest(&tone, 48_000, 0).unwrap();
    tb.reset(ResetReason::SourceReplacement);
    let post_reset = tb.ingest(&silence, 48_000, 0).unwrap();
    assert!(!post_reset.is_empty(), "post-reset stream produced no ticks");

    // Path B (reference): a FRESH timebase fed only silence.
    let mut fresh = AnalysisTimebase::new();
    let reference = fresh.ingest(&silence, 48_000, 0).unwrap();
    assert_eq!(post_reset.len(), reference.len());

    for (i, (a, b)) in post_reset.iter().zip(reference.iter()).enumerate() {
        assert_eq!(a.sample_index, b.sample_index);
        let max_err = a
            .features
            .iter()
            .zip(b.features.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-9,
            "tick {i}: post-reset features leaked previous-epoch audio \
             (max_err={max_err}); reset() must clear feature history"
        );
    }
}

#[test]
fn rate_change_mid_stream_is_rejected() {
    let mut tb = AnalysisTimebase::new();
    tb.ingest(&vec![0.0f32; 1024], 48_000, 0).unwrap();
    let err = tb.ingest(&vec![0.0f32; 1024], 44_100, 1024);
    assert!(matches!(err, Err(TimebaseError::RateChanged { .. })));
}

// ---------------------------------------------------------------------------
// Issue #92 canonical seam: AnalysisTick -> CycleObservation
// ---------------------------------------------------------------------------

/// Build a tick whose frame-major window has a known newest frame so the
/// seam's offset arithmetic can be checked exactly.
fn synthetic_tick(newest_frame: [f64; BASE_FEATURES_PER_FRAME]) -> AnalysisTick {
    let mut features = vec![0.0f64; WINDOW_FRAMES * BASE_FEATURES_PER_FRAME];
    let base = (WINDOW_FRAMES - 1) * BASE_FEATURES_PER_FRAME;
    features[base..base + BASE_FEATURES_PER_FRAME].copy_from_slice(&newest_frame);
    AnalysisTick {
        features,
        band_envelopes: [0.0; 6],
        cycle_envelopes: [0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08],
        previous_cycle_envelopes: [0.005,0.01,0.04,0.04,0.025,0.02,0.08,0.09],
        reprise_chroma: [0.0; 12],
        sample_index: 1024,
        time_seconds: 1024.0 / 48_000.0,
        dt_seconds: 1024.0 / 48_000.0,
        stream_epoch: 7,
    }
}

#[test]
fn seam_uses_only_the_newest_frame_not_the_whole_window() {
    // Fill every frame except the newest with large sentinel values. If the
    // seam wrongly read the overlapping history as new evidence, the channel
    // values would reflect the sentinels rather than the newest frame.
    let newest = [0.11, 0.22, 0.33, 0.44, 0.55, 0.66];
    let mut tick = synthetic_tick(newest);
    for v in tick.features.iter_mut().take((WINDOW_FRAMES - 1) * BASE_FEATURES_PER_FRAME) {
        *v = 999.0;
    }
    let obs = cycle_observation_from_tick(&tick).expect("well-formed window");
    let levels = |a: &[f64;8]| [
        (a[0]*a[0]+a[1]*a[1]).sqrt(), a[2], a[3], a[4], a[5],
        (a[6]*a[6]+a[7]*a[7]).sqrt(),
    ];
    let current = levels(&tick.cycle_envelopes);
    let previous = levels(&tick.previous_cycle_envelopes);
    assert_eq!(obs.channels.len(), current.len());
    for ((channel, now), before) in obs.channels.iter().zip(current).zip(previous) {
        let rise = (4.0_f64*(now-before)).max(0.0);
        assert_eq!(channel.value,(1.0+100.0*rise).ln()/101.0_f64.ln());
    }
    // Positive, falling and unchanged bands exercise directional rectification.
    assert!(obs.channels[0].value > 0.0);
    assert_eq!(obs.channels[1].value, 0.0);
    assert_eq!(obs.channels[2].value, 0.0);
    use runtime_core::features::BaseFeature;
    assert_eq!(tick.newest_base_feature(BaseFeature::Flux),Some(newest[1]));
    assert_eq!(tick.newest_base_feature(BaseFeature::RmsEnergy),Some(newest[2]));
    assert_eq!(tick.newest_base_feature(BaseFeature::OnsetEnvelope),Some(newest[4]));
    // Modifying legacy flux, onset and broadband RMS must not change timing.
    let n = tick.features.len();
    tick.features[n-BASE_FEATURES_PER_FRAME..].fill(0.9);
    assert_eq!(cycle_observation_from_tick(&tick),Some(obs));
}

#[test]
fn seam_carries_sample_clock_identity_and_channel_schema() {
    let newest = [0.11, 0.22, 0.33, 0.44, 0.55, 0.66];
    let tick = synthetic_tick(newest);
    let obs = cycle_observation_from_tick(&tick).expect("well-formed window");

    assert_eq!(obs.sample_index, tick.sample_index);
    assert_eq!(obs.dt_seconds, tick.dt_seconds);
    assert_eq!(obs.stream_epoch, tick.stream_epoch);

    // Exactly one scalar per named channel, in the declared schema order.
    let names: Vec<&str> = obs.channels.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, CYCLE_OBSERVATION_CHANNELS.to_vec());
}

#[test]
fn seam_rejects_malformed_window_instead_of_misreading_offsets() {
    let mut tick = synthetic_tick([0.0; BASE_FEATURES_PER_FRAME]);
    tick.features.truncate(5); // not a multiple of BASE_FEATURES_PER_FRAME
    assert!(cycle_observation_from_tick(&tick).is_none());
}

#[test]
fn resampled_stream_emits_ticks_on_canonical_boundaries() {
    // Feed 44.1 kHz audio; ticks must still land on exact 1024-canonical
    // boundaries and count must match the canonical duration.
    let mut tb = AnalysisTimebase::new();
    let total = 44_100usize; // 1.0 s at 44.1 kHz
    let source = vec![0.0f32; total];
    let ticks = tb.ingest(&source, 44_100, 0).unwrap();
    let d = tb.diagnostics();
    // ~48000 canonical samples → ~46 full hops (48000/1024 = 46.875).
    assert!((d.canonical_sample_index as i64 - 48_000).abs() <= 1);
    for w in ticks.windows(2) {
        assert_eq!(w[1].sample_index - w[0].sample_index, HOP_LENGTH as u64);
    }
    assert_eq!(ticks.len() as u64, d.analysis_hop_count);
}

#[test]
fn tick_features_are_chunk_invariant() {
    // PRODUCTION-PATH PARITY (issue #93): the same source stream fed in
    // different block cadences must produce identical tick FEATURES, not
    // just identical tick positions. The original emit_tick extracted from
    // the whole rolling history, so a large ingest block shifted the
    // extractor's window alignment relative to a small-block stream — a
    // divergence component tests could not see because they never fed the
    // same stream through two cadences and compared features.
    let total = 3 * 48_000usize;
    let source: Vec<f32> = (0..total)
        .map(|i| {
            let t = i as f32 / 48_000.0;
            0.4 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
        })
        .collect();

    let collect = |chunks: &[usize]| -> Vec<Vec<f64>> {
        let mut tb = AnalysisTimebase::new();
        let mut feats = Vec::new();
        let mut pos = 0usize;
        for &c in chunks {
            let end = (pos + c).min(total);
            for t in tb.ingest(&source[pos..end], 48_000, pos as u64).unwrap() {
                feats.push(t.features.into_iter().chain(t.band_envelopes).chain(t.cycle_envelopes).chain(t.previous_cycle_envelopes).collect());
            }
            pos = end;
            if pos >= total {
                break;
            }
        }
        if pos < total {
            for t in tb.ingest(&source[pos..], 48_000, pos as u64).unwrap() {
                feats.push(t.features.into_iter().chain(t.band_envelopes).chain(t.cycle_envelopes).chain(t.previous_cycle_envelopes).collect());
            }
        }
        feats
    };

    let steady = collect(&[4096; 36]);
    let bursty = collect(&[1, 8192, 13, 2048, 999, 128, 16384, 4096]);
    assert_eq!(steady, collect(&[total]), "large block changed tick observations");
    assert_eq!(steady.len(), bursty.len(), "cadence changed tick count");
    for (i, (a, b)) in steady.iter().zip(bursty.iter()).enumerate() {
        let max_err = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-6,
            "tick {i} features diverged across cadences: max_err={max_err}"
        );
    }
}

#[test]
fn seam_rejects_invalid_timing_envelopes() {
    let mut tick = synthetic_tick([0.0; BASE_FEATURES_PER_FRAME]);
    tick.cycle_envelopes[0] = -0.1;
    assert!(cycle_observation_from_tick(&tick).is_none());
    tick.cycle_envelopes[0] = f64::NAN;
    assert!(cycle_observation_from_tick(&tick).is_none());
}

#[test]
fn previous_envelope_is_exactly_previous_emitted_tick_and_resets() {
    let mut tb = AnalysisTimebase::new();
    let pcm: Vec<f32> = (0..48_000).map(|i| {
        let t = i as f64 / 48_000.0;
        ((0.2+0.1*(std::f64::consts::TAU*2.0*t).cos())*
            (std::f64::consts::TAU*220.0*t).cos()) as f32
    }).collect();
    let ticks = tb.ingest(&pcm,48_000,0).unwrap();
    assert_eq!(ticks[0].previous_cycle_envelopes,ticks[0].cycle_envelopes);
    assert!(cycle_observation_from_tick(&ticks[0]).unwrap().channels.iter().all(|c|c.value==0.0));
    for pair in ticks.windows(2) {
        assert_eq!(pair[1].previous_cycle_envelopes,pair[0].cycle_envelopes);
    }
    tb.reset(ResetReason::SourceReplacement);
    let ticks = tb.ingest(&pcm,48_000,0).unwrap();
    assert_eq!(ticks[0].previous_cycle_envelopes,ticks[0].cycle_envelopes);
    assert!(cycle_observation_from_tick(&ticks[0]).unwrap().channels.iter().all(|c|c.value==0.0));
    let mut invalid = synthetic_tick([0.0; BASE_FEATURES_PER_FRAME]);
    invalid.previous_cycle_envelopes[0]=f64::NAN;
    assert!(cycle_observation_from_tick(&invalid).is_none());
}
