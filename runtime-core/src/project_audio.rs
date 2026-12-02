//! Regenerable, causal audio sources for native projects.
//!
//! Media decoding belongs to the host. Native-rate mono PCM enters the same
//! Rust resampler used by the analysis timebase, then the existing three-band
//! crossover/RMS implementation. This provider deliberately does not call the
//! historical whole-recording percentile normalizer.
//!
//! An RMS observation at a completed canonical hop becomes a target for the
//! *following* hop. The resulting septic segments reuse the routing evaluator;
//! they do not interpolate toward an observation before it is available. A
//! conservative two-native-sample allowance covers the resampler's second
//! interpolation tap. Initial state is silent, and EOF schedules the last RMS
//! observation followed by a one-hop septic release to silence. Seeking is an
//! indexed evaluation of that prepared trajectory, never a filter reset.

use serde::{Deserialize, Serialize};

use crate::choreography_routing::{evaluate_authored, Authored, Interpolation, Key, SignalSample};
use crate::historical_crossover::{
    CrossoverTargets, HistoricalCrossover, HistoricalCrossoverConfig,
};
use crate::project::{Band, SourceProvider};
use crate::timebase::{StreamingResampler, CANONICAL_HOP_LENGTH, CANONICAL_SAMPLE_RATE};

/// Includes resampling, zero-state crossover initialization, fixed calibration,
/// sample availability, septic reconstruction and EOF release semantics.
pub const PROJECT_AUDIO_VERSION: &str = "project-rms/1";

/// These are media-provider limits, not a second analysis sample rate.
const MIN_SOURCE_RATE: u32 = 8_000;
const MAX_SOURCE_RATE: u32 = 384_000;
const PCM_CHUNK_FRAMES: usize = 8_192;

/// A disposable analysis cache. Hosts key it by exact asset bytes, provider
/// settings, this version and the engine version, and call `validate` after
/// deserializing it. Only compact hop values are retained, not decoded PCM.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PreparedAudio {
    version: String,
    source_sample_rate: u32,
    source_frame_count: u64,
    canonical_sample_count: u64,
    envelope: Authored,
}

impl PreparedAudio {
    /// Validate an optional disk cache before installing it in a session.
    pub fn validate(&self) -> Result<(), String> {
        if self.version != PROJECT_AUDIO_VERSION {
            return Err("unsupported project audio cache version".into());
        }
        if !(MIN_SOURCE_RATE..=MAX_SOURCE_RATE).contains(&self.source_sample_rate)
            || self.source_frame_count == 0
            || self.canonical_sample_count == 0
        {
            return Err("invalid project audio cache clock".into());
        }
        // StreamingResampler accumulates a floating source phase. Permit one
        // terminal sample of roundoff relative to the exact rational count.
        let numerator = self.source_frame_count as u128 * CANONICAL_SAMPLE_RATE as u128;
        let expected = numerator.div_ceil(self.source_sample_rate as u128);
        if expected.abs_diff(self.canonical_sample_count as u128) > 1 {
            return Err("project audio cache has inconsistent sample counts".into());
        }
        let Authored::Envelope {
            interpolation: Interpolation::Septic,
            keys,
            fallback: None,
        } = &self.envelope
        else {
            return Err("project audio cache requires septic reconstruction".into());
        };
        let observations = self
            .canonical_sample_count
            .div_ceil(CANONICAL_HOP_LENGTH as u64);
        if keys.len() as u64 != observations + 3
            || keys.first().is_none_or(|k| k.time != 0.0 || k.value != 0.0)
            || keys.last().is_none_or(|k| k.value != 0.0)
            || keys.get(1).is_none_or(|k| {
                k.time != hop_seconds() + availability_allowance(self.source_sample_rate)
                    || k.value != 0.0
            })
            || keys.iter().any(|k| {
                !k.time.is_finite()
                    || k.time < 0.0
                    || !k.value.is_finite()
                    || !(0.0..=1.0).contains(&k.value)
                    || k.id.is_empty()
            })
            || keys.windows(2).any(|p| p[0].time >= p[1].time)
        {
            return Err("invalid project audio cache envelope".into());
        }
        let mut ids = std::collections::BTreeSet::new();
        if keys.iter().any(|k| !ids.insert(&k.id)) {
            return Err("duplicate project audio cache node ID".into());
        }
        Ok(())
    }

    pub fn duration_seconds(&self) -> f64 {
        self.source_frame_count as f64 / self.source_sample_rate as f64
    }

    /// Number of retained RMS observations, excluding silent endpoint nodes.
    pub fn sample_count(&self) -> usize {
        let Authored::Envelope { keys, .. } = &self.envelope else {
            return 0;
        };
        keys.len().saturating_sub(3)
    }

    /// Added reconstruction/availability delay. RMS also has its configured
    /// causal window; this is not a claim of zero analysis latency.
    pub fn reconstruction_delay_seconds(&self) -> f64 {
        hop_seconds() + availability_allowance(self.source_sample_rate)
    }

    /// C³ source value at an arbitrary song time, independent of render FPS or
    /// seek order. Call `validate` once when loading a persisted cache.
    pub fn evaluate(&self, time_seconds: f64) -> SignalSample {
        if self.version != PROJECT_AUDIO_VERSION || !time_seconds.is_finite() || time_seconds < 0.0
        {
            return SignalSample::Invalid {
                reason: "invalid project audio clock or cache version".into(),
            };
        }
        let value = evaluate_authored(&self.envelope, time_seconds);
        if !value.is_finite() || !(-1e-12..=1.0 + 1e-12).contains(&value) {
            return SignalSample::Invalid {
                reason: "project audio reconstruction outside normalized bounds".into(),
            };
        }
        // Septic interpolation between [0,1] endpoints is within [0,1] in
        // exact arithmetic. This only removes evaluation roundoff at an end;
        // it is not a clipping/normalization stage or a mathematical kink.
        let value = value.clamp(0.0, 1.0);
        if value == 0.0 {
            SignalSample::Silent
        } else {
            SignalSample::Valid { value }
        }
    }
}

fn hop_seconds() -> f64 {
    CANONICAL_HOP_LENGTH as f64 / CANONICAL_SAMPLE_RATE as f64
}

fn availability_allowance(source_sample_rate: u32) -> f64 {
    // A canonical output can require the following native sample. Two native
    // sample periods bound that sample's end time at every supported rate.
    2.0 / source_sample_rate as f64
}

/// Fixed smooth calibration into [0,1]. The finite gain is authored data;
/// adding a louder passage later cannot change earlier source values.
fn normalize(rms: f64, gain: f64) -> f64 {
    // The nonnegative product may overflow for a finite extreme gain; exp(-∞)
    // is still the correct saturated limit. No percentile/min-max fit occurs.
    -(-(rms * gain)).exp_m1()
}

/// Prepare a native audio RMS provider from decoded native-rate mono PCM.
///
/// The existing crossover starts with zero filter/RMS state and default
/// 180/1600 Hz coefficients; its 50 ms coefficient smoother approaches the
/// persisted targets. This initialization is part of `project-rms/1`.
/// Non-default cutoffs do not secretly use the historical calibration data.
pub fn prepare(
    pcm: &[f32],
    sample_rate: u32,
    provider: &SourceProvider,
) -> Result<PreparedAudio, String> {
    let SourceProvider::AudioRms {
        band,
        low_hz,
        high_hz,
        rms_window_seconds,
        normalization_gain,
        ..
    } = provider
    else {
        return Err("audio preparation requires an audio_rms source provider".into());
    };
    if pcm.is_empty()
        || !(MIN_SOURCE_RATE..=MAX_SOURCE_RATE).contains(&sample_rate)
        || pcm.iter().any(|v| !v.is_finite())
    {
        return Err("audio requires finite mono PCM at 8000..384000 Hz".into());
    }
    if !low_hz.is_finite()
        || !high_hz.is_finite()
        || *low_hz <= 28.0
        || *low_hz >= *high_hz
        || *high_hz >= 5_700.0
        || !rms_window_seconds.is_finite()
        || !(0.001..=1.0).contains(rms_window_seconds)
        || !normalization_gain.is_finite()
        || *normalization_gain < 0.0
    {
        return Err("invalid native audio RMS settings".into());
    }
    let channel = match band {
        Band::Low => 0,
        Band::Mid => 1,
        Band::High => 2,
    };
    let mut crossover = HistoricalCrossover::new(HistoricalCrossoverConfig {
        sample_rate_hz: CANONICAL_SAMPLE_RATE as f64,
        smoothing_seconds: 0.05,
        rms_window_seconds: *rms_window_seconds,
    })
    .map_err(str::to_owned)?;
    let target = CrossoverTargets {
        low_hz: *low_hz,
        high_hz: *high_hz,
    };
    let mut resampler = StreamingResampler::new(sample_rate as usize, CANONICAL_SAMPLE_RATE);
    let allowance = availability_allowance(sample_rate);
    let hop = hop_seconds();
    let mut keys = vec![
        Key {
            id: "initial".into(),
            time: 0.0,
            value: 0.0,
        },
        Key {
            id: "first-available".into(),
            time: hop + allowance,
            value: 0.0,
        },
    ];
    let mut canonical_count = 0_u64;
    let mut consume = |samples: &[f32]| -> Result<(), String> {
        for sample in samples {
            let observation = crossover
                .process_sample(*sample as f64, target)
                .map_err(str::to_owned)?;
            canonical_count += 1;
            if canonical_count % CANONICAL_HOP_LENGTH as u64 == 0 {
                keys.push(Key {
                    id: format!("hop-{canonical_count}"),
                    time: canonical_count as f64 / CANONICAL_SAMPLE_RATE as f64 + allowance + hop,
                    value: normalize(observation.rms[channel], *normalization_gain),
                });
            }
        }
        Ok(())
    };
    for chunk in pcm.chunks(PCM_CHUNK_FRAMES) {
        consume(&resampler.process(chunk))?;
    }
    consume(&resampler.flush())?;
    let duration_seconds = pcm.len() as f64 / sample_rate as f64;
    if canonical_count % CANONICAL_HOP_LENGTH as u64 != 0 {
        // The terminal partial hop is known only at EOF. Its interpolation
        // starts no earlier than EOF, so a longer take cannot alter its prefix.
        keys.push(Key {
            id: format!("eof-{canonical_count}"),
            time: (canonical_count as f64 / CANONICAL_SAMPLE_RATE as f64).max(duration_seconds)
                + allowance
                + hop,
            value: normalize(crossover.current_rms()[channel], *normalization_gain),
        });
    }
    let last_time = keys.last().ok_or("missing audio initial state")?.time;
    keys.push(Key {
        id: "released".into(),
        time: last_time + hop,
        value: 0.0,
    });
    let prepared = PreparedAudio {
        version: PROJECT_AUDIO_VERSION.into(),
        source_sample_rate: sample_rate,
        source_frame_count: pcm.len() as u64,
        canonical_sample_count: canonical_count,
        envelope: Authored::Envelope {
            interpolation: Interpolation::Septic,
            keys,
            fallback: None,
        },
    };
    prepared.validate()?;
    Ok(prepared)
}
