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

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::choreography_routing::{evaluate_authored, Authored, Interpolation, Key, SignalSample};
use crate::historical_crossover::{
    CrossoverTargets, HistoricalCrossover, HistoricalCrossoverConfig,
};
use crate::project::{validate_dsp_automation, Band, CompiledAuthored, SourceProvider};
use crate::project_musical::{self, PreparedRhythm, RhythmInspection};
use crate::project_transport::{CompiledTransport, ProjectTransport};
use crate::timebase::{StreamingResampler, CANONICAL_HOP_LENGTH, CANONICAL_SAMPLE_RATE};

/// Includes resampling, zero-state crossover initialization, sample-clock
/// recipe automation, observation-time calibration, sample availability,
/// septic reconstruction and EOF release semantics.
pub const PROJECT_AUDIO_VERSION: &str = "project-rms/2";

/// Shared identity for prepared audio and every trajectory that depends on it.
/// Asset bytes are authenticated by the host before preparation.
pub fn binding_identity(
    project: &crate::project::Project,
    source_id: &str,
) -> Result<String, String> {
    let binding = project
        .source_bindings
        .iter()
        .find(|b| b.source_id == source_id)
        .ok_or("unknown source")?;
    let asset = binding.provider.audio_asset_id()
        .and_then(|id| project.assets.iter().find(|a| a.id == id));
    let analysis = match &binding.provider {
        SourceProvider::AudioRhythm { config, .. } => project_musical::recipe_identity(config)?,
        _ => PROJECT_AUDIO_VERSION.into(),
    };
    Ok(format!(
        "{:x}",
        Sha256::digest(
            serde_json::to_vec(&serde_json::json!({
                "provider": binding.provider, "asset": asset.map(|a| (&a.sha256, a.byte_length)),
                "engine": project.engine_version, "analysis": analysis,
                "transport": project.transport, "duration_seconds": project.duration_seconds,
            }))
            .map_err(|e| e.to_string())?
        )
    ))
}

/// These are media-provider limits, not a second analysis sample rate.
const MIN_SOURCE_RATE: u32 = 8_000;
const MAX_SOURCE_RATE: u32 = 384_000;
const PCM_CHUNK_FRAMES: usize = 8_192;

/// A versioned prepared media source. The untagged wrapper preserves existing
/// RMS cache JSON byte for byte; each variant owns and validates its recipe.
/// Consumers share value/derivative/seek authority without conflating evidence.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum PreparedAudio {
    Rms(PreparedRms),
    Rhythm(PreparedRhythm),
}

impl PreparedAudio {
    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::Rms(value) => value.validate(),
            Self::Rhythm(value) => value.validate(),
        }
    }

    pub fn validate_for_provider(&self, provider: &SourceProvider) -> Result<(), String> {
        self.validate()?;
        match (self, provider) {
            (Self::Rms(_), SourceProvider::AudioRms { .. }) => Ok(()),
            (Self::Rhythm(value), SourceProvider::AudioRhythm { config, .. })
                if value.config() == config => Ok(()),
            _ => Err("prepared audio does not match the source provider or rhythmic recipe".into()),
        }
    }

    pub fn duration_seconds(&self) -> f64 {
        match self {
            Self::Rms(value) => value.duration_seconds(),
            Self::Rhythm(value) => value.duration_seconds(),
        }
    }

    pub fn sample_count(&self) -> usize {
        match self {
            Self::Rms(value) => value.sample_count(),
            Self::Rhythm(value) => value.sample_count(),
        }
    }

    pub fn observation_times(&self) -> Box<dyn Iterator<Item = f64> + '_> {
        match self {
            Self::Rms(value) => Box::new(value.observation_times()),
            Self::Rhythm(value) => Box::new(value.observation_times()),
        }
    }

    pub(crate) fn maximum_physical_speed(&self) -> Result<f64, String> {
        match self {
            Self::Rms(value) => value.maximum_physical_speed(),
            Self::Rhythm(value) => value.maximum_physical_speed(),
        }
    }

    pub fn reconstruction_delay_seconds(&self) -> f64 {
        match self {
            Self::Rms(value) => value.reconstruction_delay_seconds(),
            Self::Rhythm(value) => value.reconstruction_delay_seconds(),
        }
    }

    pub fn evaluate(&self, time_seconds: f64) -> SignalSample {
        match self {
            Self::Rms(value) => value.evaluate(time_seconds),
            Self::Rhythm(value) => value.evaluate(time_seconds),
        }
    }

    pub fn value_and_rate(&self, time_seconds: f64) -> Result<[f64; 2], String> {
        match self {
            Self::Rms(value) => value.value_and_rate(time_seconds),
            Self::Rhythm(value) => value.value_and_rate(time_seconds),
        }
    }

    pub fn rhythm_inspection(&self, time_seconds: f64) -> Result<Option<RhythmInspection>, String> {
        match self {
            Self::Rms(_) => Ok(None),
            Self::Rhythm(value) => value.inspection(time_seconds).map(Some),
        }
    }
}

/// Disposable RMS cache with its original project-rms/2 representation.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PreparedRms {
    version: String,
    source_sample_rate: u32,
    source_frame_count: u64,
    canonical_sample_count: u64,
    envelope: Authored,
}

impl PreparedRms {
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

    /// Times of the compact reconstruction knots, for sampled trajectory
    /// validation. This exposes the actual prepared clock without duplicating
    /// the hop/availability recipe in a host.
    pub fn observation_times(&self) -> impl Iterator<Item = f64> + '_ {
        let keys = match &self.envelope {
            Authored::Envelope { keys, .. } => keys.as_slice(),
            _ => &[],
        };
        keys.iter().map(|key| key.time)
    }

    /// Derivative estimate for the exact prepared RMS reconstruction,
    /// not the raw waveform or its analysis frame rate.
    pub(crate) fn maximum_physical_speed(&self) -> Result<f64, String> {
        crate::project::septic_envelope_speed(&self.envelope)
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

    /// Exact derivative of the same C³ reconstruction consumed by preview.
    /// The analysis cadence does not become a second interpolation authority.
    pub fn value_and_rate(&self, time_seconds: f64) -> Result<[f64; 2], String> {
        let value = match self.evaluate(time_seconds) {
            SignalSample::Valid { value } => value,
            SignalSample::Silent => 0.0,
            SignalSample::Invalid { reason } => return Err(reason),
        };
        let rate = crate::project::native_authored_rate(&self.envelope, time_seconds)?;
        if !rate.is_finite() {
            return Err("nonfinite prepared RMS derivative".into());
        }
        Ok([value, rate])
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

/// Smooth calibration into [0,1]. The finite gain is authored data;
/// adding a louder passage later cannot change earlier source values.
fn normalize(rms: f64, gain: f64) -> f64 {
    // The nonnegative product may overflow for a finite extreme gain; exp(-∞)
    // is still the correct saturated limit. No percentile/min-max fit occurs.
    -(-(rms * gain)).exp_m1()
}

/// Prepare a static RMS or rhythmic provider without a project clock.
/// Automated RMS recipes require `prepare_for_project`; a beat-authored curve
/// must never silently acquire a default tempo here.
pub fn prepare(
    pcm: &[f32],
    sample_rate: u32,
    provider: &SourceProvider,
) -> Result<PreparedAudio, String> {
    if matches!(provider, SourceProvider::AudioRms { automation, .. } if !automation.is_empty()) {
        return Err(
            "automated audio preparation requires the project's transport and duration".into(),
        );
    }
    let transport = CompiledTransport::compile(&ProjectTransport::default())?;
    prepare_for_project(
        pcm,
        sample_rate,
        provider,
        &transport,
        pcm.len() as f64 / sample_rate as f64,
    )
}

/// Prepare a native RMS or rhythmic provider from decoded native-rate mono PCM.
/// Rhythmic sources delegate to their independently versioned causal recipe.
///
/// The existing crossover starts with zero filter/RMS state and default
/// 180/1600 Hz coefficients; its 50 ms coefficient smoother approaches the
/// persisted targets. This initialization is retained from `project-rms/1`.
/// Non-default cutoffs do not secretly use the historical calibration data.
///
/// Cutoff automation is evaluated before each canonical sample at n / 48000
/// seconds. Calibration gain is evaluated when a completed RMS observation is
/// available, before that target enters the following reconstruction interval.
/// Authoring beyond the project end holds its endpoint value for any remaining
/// media. RMS window length is static. Prepared values retain deterministic
/// seek/replay semantics and do not depend on a render or UI update clock.
pub fn prepare_for_project(
    pcm: &[f32],
    sample_rate: u32,
    provider: &SourceProvider,
    transport: &CompiledTransport,
    duration_seconds: f64,
) -> Result<PreparedAudio, String> {
    if let SourceProvider::AudioRhythm { config, .. } = provider {
        if !duration_seconds.is_finite() || duration_seconds <= 0.0 {
            return Err("audio preparation requires a finite positive project duration".into());
        }
        return project_musical::prepare(pcm, sample_rate, config).map(PreparedAudio::Rhythm);
    }
    let SourceProvider::AudioRms {
        band,
        low_hz,
        high_hz,
        rms_window_seconds,
        normalization_gain,
        automation,
        ..
    } = provider
    else {
        return Err("audio preparation requires an audio source provider".into());
    };
    if pcm.is_empty()
        || !(MIN_SOURCE_RATE..=MAX_SOURCE_RATE).contains(&sample_rate)
        || pcm.iter().any(|v| !v.is_finite())
    {
        return Err("audio requires finite mono PCM at 8000..384000 Hz".into());
    }
    if !duration_seconds.is_finite() || duration_seconds <= 0.0 {
        return Err("audio preparation requires a finite positive project duration".into());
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
    // Use the same key, range, spline and cutoff-order validation as project
    // import. A standalone preparation request cannot bypass the contract.
    validate_dsp_automation(
        automation,
        *low_hz,
        *high_hz,
        duration_seconds,
        transport,
        &mut BTreeSet::new(),
    )?;
    let compile_control = |name: &str| -> Result<Option<CompiledAuthored>, String> {
        automation
            .get(name)
            .map(|control| {
                CompiledAuthored::compile(
                    &control.authored,
                    &control.bounds,
                    duration_seconds,
                    transport,
                )
            })
            .transpose()
    };
    // Compile each optional curve once. The sample loop does no schema
    // validation, polynomial construction, allocation or identifier lookup.
    let low_control = compile_control("low_hz")?;
    let high_control = compile_control("high_hz")?;
    let gain_control = compile_control("normalization_gain")?;
    let control_value = |control: &Option<CompiledAuthored>, fallback: f64, time: f64| match control
    {
        Some(control) => control.evaluate(time.min(duration_seconds)),
        None => Ok(fallback),
    };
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
            let sample_time = canonical_count as f64 / CANONICAL_SAMPLE_RATE as f64;
            let target = CrossoverTargets {
                low_hz: control_value(&low_control, *low_hz, sample_time)?,
                high_hz: control_value(&high_control, *high_hz, sample_time)?,
            };
            let observation = crossover
                .process_sample(*sample as f64, target)
                .map_err(str::to_owned)?;
            canonical_count += 1;
            if canonical_count % CANONICAL_HOP_LENGTH as u64 == 0 {
                let observation_time = canonical_count as f64 / CANONICAL_SAMPLE_RATE as f64;
                let gain = control_value(&gain_control, *normalization_gain, observation_time)?;
                keys.push(Key {
                    id: format!("hop-{canonical_count}"),
                    time: observation_time + allowance + hop,
                    value: normalize(observation.rms[channel], gain),
                });
            }
        }
        Ok(())
    };
    for chunk in pcm.chunks(PCM_CHUNK_FRAMES) {
        consume(&resampler.process(chunk))?;
    }
    consume(&resampler.flush())?;
    let media_duration_seconds = pcm.len() as f64 / sample_rate as f64;
    if canonical_count % CANONICAL_HOP_LENGTH as u64 != 0 {
        // The terminal partial hop is known only at EOF. Its interpolation
        // starts no earlier than EOF, so a longer take cannot alter its prefix.
        let observation_time =
            (canonical_count as f64 / CANONICAL_SAMPLE_RATE as f64).max(media_duration_seconds);
        let gain = control_value(&gain_control, *normalization_gain, observation_time)?;
        keys.push(Key {
            id: format!("eof-{canonical_count}"),
            time: observation_time + allowance + hop,
            value: normalize(crossover.current_rms()[channel], gain),
        });
    }
    let last_time = keys.last().ok_or("missing audio initial state")?.time;
    keys.push(Key {
        id: "released".into(),
        time: last_time + hop,
        value: 0.0,
    });
    let prepared = PreparedRms {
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
    Ok(PreparedAudio::Rms(prepared))
}
