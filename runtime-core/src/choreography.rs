//! Explicit editor automation over an immutable recorded rehearsal.
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Automation {
    pub version: u32,
    #[serde(default)]
    pub reference_sha256: Option<String>,
    #[serde(default)]
    pub bands_sha256: Option<String>,
    #[serde(default)]
    pub audio_sha256: Option<String>,
    #[serde(default)]
    pub crossovers: Option<CrossoverAutomation>,
    /// Edits to the recovered, performance-specific CycleBank contribution.
    #[serde(default)]
    pub bridge_breathing: Vec<crate::choreography_bridge::BridgeGain>,
    #[serde(default)]
    pub finale_sawtooth: Vec<crate::choreography_sawtooth::SawtoothGain>,
    /// Verse 2 authored-path edit. Recorded musical drive remains unchanged.
    #[serde(default)]
    pub verse2_path: Option<crate::choreography_path::PathPlan>,
    #[serde(default)]
    pub special_cases: Vec<SpecialCase>,
    pub scenes: Vec<Scene>,
}
/// Song-wide crossover targets in Hz. Empty lanes retain 180 and 1600 Hz.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrossoverAutomation {
    pub low_hz: FrequencyLane,
    pub high_hz: FrequencyLane,
    #[serde(default)]
    pub low_gain: FrequencyLane,
    #[serde(default)]
    pub mid_gain: FrequencyLane,
    #[serde(default)]
    pub high_gain: FrequencyLane,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrequencyLane {
    #[serde(default)]
    pub interpolation: Interpolation,
    #[serde(default)]
    pub keyframes: Vec<Keyframe>,
}
/// Metadata for footage that the ordinary browser renderer cannot reproduce.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpecialCase {
    pub kind: String,
    pub start: f64,
    pub end: f64,
    pub asset_id: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    pub start: f64,
    pub end: f64,
    pub lanes: Vec<Lane>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lane {
    pub parameter: Parameter,
    #[serde(default)]
    pub interpolation: Interpolation,
    #[serde(default)]
    pub reference_interpolation: Option<Interpolation>,
    #[serde(default)]
    pub keyframes: Vec<Keyframe>,
    #[serde(default)]
    pub reference_keyframes: Vec<Keyframe>,
    #[serde(default)]
    pub carry_after: bool,
    #[serde(default)]
    pub routes: Vec<Route>,
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Interpolation {
    #[default]
    Linear,
    Smooth,
    Quintic,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Keyframe {
    pub time: f64,
    pub value: f64,
}

/// Sample quintic keyframes with the same easing rule as the preview.
pub fn sample_quintic_keyframes(keys: &[Keyframe], time: f64) -> Result<f64, &'static str> {
    if keys.is_empty()
        || !time.is_finite()
        || keys
            .iter()
            .any(|key| !key.time.is_finite() || !key.value.is_finite())
        || keys.windows(2).any(|w| w[0].time >= w[1].time)
    {
        return Err("invalid quintic keyframes or sample time");
    }
    let right = keys.partition_point(|key| key.time <= time);
    let value = if right == 0 {
        keys[0].value
    } else if right == keys.len() {
        keys[right - 1].value
    } else {
        let a = &keys[right - 1];
        let b = &keys[right];
        let u = (time - a.time) / (b.time - a.time);
        let progress = u * u * u * (10.0 + u * (-15.0 + 6.0 * u));
        a.value + (b.value - a.value) * progress
    };
    if !value.is_finite() {
        return Err("quintic interpolation is nonfinite");
    }
    Ok(value)
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Route {
    pub source: Source,
    pub gain: f64,
    #[serde(default)]
    pub reference_gain: f64,
    #[serde(default)]
    pub center: f64,
    #[serde(default)]
    pub smoothing: Option<f64>,
    #[serde(default)]
    pub window: Option<Window>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Window {
    pub start: f64,
    pub attack: f64,
    pub release_start: f64,
    pub end: f64,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    LowRms,
    MidRms,
    HighRms,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Parameter {
    SeedReal,
    SeedImag,
    CenterReal,
    CenterImag,
    Zoom,
    PalettePhase,
    Saturation,
    Brightness,
    Rotation,
    CyanOffset,
    MagentaOffset,
}
impl Parameter {
    fn index(self) -> Option<usize> {
        match self {
            Self::SeedReal => Some(0),
            Self::SeedImag => Some(1),
            Self::CenterReal => Some(2),
            Self::CenterImag => Some(3),
            Self::Zoom => Some(4),
            Self::PalettePhase => Some(5),
            Self::Saturation => Some(6),
            Self::Brightness => Some(7),
            Self::Rotation => Some(9),
            Self::CyanOffset | Self::MagentaOffset => None,
        }
    }
}

fn sample_song_lane(lane: &FrequencyLane, default: f64, time: f64) -> f64 {
        let i = lane.keyframes.partition_point(|k| k.time <= time);
        if lane.keyframes.is_empty() {
            default
        } else if i == 0 {
            lane.keyframes[0].value
        } else if i == lane.keyframes.len() {
            lane.keyframes[i - 1].value
        } else {
            let a = &lane.keyframes[i - 1];
            let b = &lane.keyframes[i];
            let x = (time - a.time) / (b.time - a.time);
            match lane.interpolation {
                Interpolation::Quintic => {
                    a.value + (b.value - a.value) * x * x * x * (10.0 + x * (-15.0 + 6.0 * x))
                }
                Interpolation::Linear => a.value + (b.value - a.value) * x,
                Interpolation::Smooth => {
                    let u = x.powi(4) * (35.0 + x * (-84.0 + x * (70.0 - 20.0 * x)));
                    a.value + (b.value - a.value) * u
                }
            }
        }
}

fn crossover_output_gains(plan: &Automation, fps: f64, frame_count: usize) -> Result<Option<Vec<[f64; 3]>>, String> {
    let Some(curves) = &plan.crossovers else { return Ok(None) };
    let duration = frame_count as f64 / fps;
    let lanes = [&curves.low_gain, &curves.mid_gain, &curves.high_gain];
    for lane in lanes {
        if lane.keyframes.iter().any(|k| !k.time.is_finite() || !k.value.is_finite() || k.value < 0.0 || k.time < 0.0 || k.time > duration)
            || lane.keyframes.windows(2).any(|p| p[0].time >= p[1].time) {
            return Err("crossover gain keyframes must be nonnegative, finite, ordered and within song".into());
        }
    }
    if lanes.iter().all(|lane| lane.keyframes.iter().all(|key| key.value == 1.0)) { return Ok(None) }
    Ok(Some((0..frame_count).map(|i| {
        let t = i as f64 / fps;
        [sample_song_lane(lanes[0],1.0,t), sample_song_lane(lanes[1],1.0,t), sample_song_lane(lanes[2],1.0,t)]
    }).collect()))
}

/// Resolve whole-song Hz curves on the rehearsal clock. Between rehearsal
/// ticks the analyser linearly interpolates targets before log-Hz smoothing.
/// An entirely default plan needs no PCM analysis and returns `None`.
pub fn crossover_targets(
    plan: &Automation,
    fps: f64,
    frame_count: usize,
    sample_rate: f64,
) -> Result<Option<Vec<[f64; 2]>>, String> {
    let Some(curves) = &plan.crossovers else {
        return Ok(None);
    };
    if !fps.is_finite() || fps <= 0.0 || !sample_rate.is_finite() || frame_count == 0 {
        return Err("invalid crossover clock or sample rate".into());
    }
    let duration = frame_count as f64 / fps;
    for lane in [&curves.low_hz, &curves.high_hz] {
        if lane.keyframes.iter().any(|k| {
            !k.time.is_finite() || !k.value.is_finite() || k.time < 0.0 || k.time > duration
        }) || lane
            .keyframes
            .windows(2)
            .any(|pair| pair[0].time >= pair[1].time)
        {
            return Err("crossover keyframes must be finite, ordered and within the song".into());
        }
    }
    if curves.low_hz.keyframes.iter().all(|k| k.value == 180.0)
        && curves.high_hz.keyframes.iter().all(|k| k.value == 1600.0)
    {
        return Ok(None);
    }
    let ceiling = 5700.0_f64.min(sample_rate * 0.48);
    let mut targets = Vec::with_capacity(frame_count);
    for i in 0..frame_count {
        let time = i as f64 / fps;
        let low = sample_song_lane(&curves.low_hz, 180.0, time);
        let high = sample_song_lane(&curves.high_hz, 1600.0, time);
        if !low.is_finite() || !high.is_finite() || low <= 28.0 || low >= high || high >= ceiling {
            return Err(format!(
                "crossover targets must satisfy 28 < low < high < {ceiling} Hz (at {time:.3}s)"
            ));
        }
        targets.push([low, high]);
    }
    Ok(Some(targets))
}

/// Evaluate additive edits against recorded frames. Audio bands must have the
/// same clock as the score. Scene intervals are half-open; keyframes are linear.
pub fn apply_automation(
    frames: &[[f64; 10]],
    fps: f64,
    plan: &Automation,
    bands: Option<&[[f64; 3]]>,
) -> Result<Vec<[f64; 10]>, String> {
    apply_automation_with_retuned(frames, fps, plan, bands, None)
}

/// Use the original and re-analysed streams separately: a recovered route
/// must subtract the original contribution and add its new contribution.
pub fn apply_automation_with_retuned(
    frames: &[[f64; 10]],
    fps: f64,
    plan: &Automation,
    bands: Option<&[[f64; 3]]>,
    retuned: Option<&[[f64; 3]]>,
) -> Result<Vec<[f64; 10]>, String> {
    apply_automation_with_sources(frames, fps, plan, bands, retuned, None)
}

/// Compile the normal lanes and the optional recovered CycleBank trace.
/// The caller must bind `reference_sha256` to the immutable score bytes.
pub fn apply_automation_with_sources(
    frames: &[[f64; 10]],
    fps: f64,
    plan: &Automation,
    bands: Option<&[[f64; 3]]>,
    retuned: Option<&[[f64; 3]]>,
    bridge_trace: Option<&crate::choreography_bridge::BridgeTrace>,
) -> Result<Vec<[f64; 10]>, String> {
    let mut output = apply_automation_base(frames, fps, plan, bands, retuned)?;
    for (index, edit) in plan.bridge_breathing.iter().enumerate() {
        if let Some(window) = &edit.window {
            if plan.bridge_breathing[..index].iter().any(|previous| {
                previous
                    .window
                    .as_ref()
                    .is_some_and(|other| window.start < other.end && other.start < window.end)
            }) {
                return Err("bridge edit windows must not overlap".into());
            }
        } else if plan.bridge_breathing.len() > 1 {
            return Err(format!("bridge edit {index} needs an explicit window"));
        }
        output = crate::choreography_bridge::apply_bridge_breathing(
            &output,
            fps,
            edit,
            bridge_trace,
            plan.reference_sha256.as_deref().unwrap_or(""),
        )?;
    }
    Ok(output)
}

fn apply_automation_base(
    frames: &[[f64; 10]],
    fps: f64,
    plan: &Automation,
    bands: Option<&[[f64; 3]]>,
    retuned: Option<&[[f64; 3]]>,
) -> Result<Vec<[f64; 10]>, String> {
    if plan.version != 1 || !fps.is_finite() || fps <= 0.0 {
        return Err("unsupported automation version or frame rate".into());
    }
    let duration = frames.len() as f64 / fps;
    let output_gains = crossover_output_gains(plan, fps, frames.len())?;
    if plan.special_cases.iter().any(|s| {
        s.kind != "offline_render"
            || !s.start.is_finite()
            || !s.end.is_finite()
            || s.start < 0.0
            || s.start >= s.end
            || s.end > duration
            || s.asset_id.is_empty()
    }) {
        return Err("invalid special case metadata".into());
    }
    let mut output = frames.to_vec();
    let mut previous_end = 0.0;
    for scene in &plan.scenes {
        if !scene.start.is_finite()
            || !scene.end.is_finite()
            || scene.start < previous_end
            || scene.start >= scene.end
            || scene.end > duration
        {
            return Err("scenes must be finite, ordered and non-overlapping".into());
        }
        previous_end = scene.end;
        for (i, lane) in scene.lanes.iter().enumerate() {
            if scene.lanes[..i]
                .iter()
                .any(|other| other.parameter == lane.parameter)
            {
                return Err("duplicate parameter lane".into());
            }
            if (lane.keyframes.is_empty()
                && lane.reference_keyframes.is_empty()
                && lane.routes.is_empty())
                || lane
                    .keyframes
                    .iter()
                    .chain(&lane.reference_keyframes)
                    .any(|k| {
                        !k.time.is_finite()
                            || !k.value.is_finite()
                            || k.time < scene.start
                            || k.time > scene.end
                    })
                || lane
                    .keyframes
                    .windows(2)
                    .any(|pair| pair[0].time >= pair[1].time)
                || lane
                    .reference_keyframes
                    .windows(2)
                    .any(|pair| pair[0].time >= pair[1].time)
                || lane.routes.iter().any(|r| {
                    !r.gain.is_finite()
                        || !r.reference_gain.is_finite()
                        || !r.center.is_finite()
                        || r.smoothing
                            .is_some_and(|s| !s.is_finite() || s <= 0.0 || s > 1.0)
                        || r.window.as_ref().is_some_and(|w| {
                            !w.start.is_finite()
                                || !w.end.is_finite()
                                || !w.attack.is_finite()
                                || !w.release_start.is_finite()
                                || w.start < scene.start
                                || w.start >= w.attack
                                || w.attack > w.release_start
                                || w.release_start >= w.end
                                || w.end > scene.end
                        })
                })
            {
                return Err("invalid keyframes or routes".into());
            }
            let active = lane
                .routes
                .iter()
                .any(|r| r.gain != r.reference_gain || ((retuned.is_some() || output_gains.is_some()) && r.gain != 0.0));
            if active && bands.map_or(true, |data| data.len() != frames.len()) {
                return Err("audio routes require aligned RMS bands".into());
            }
            if retuned.is_some_and(|data| data.len() != frames.len()) {
                return Err("retuned RMS bands are not aligned".into());
            }
            let mut signals = Vec::new();
            for route in &lane.routes {
                if route.gain == route.reference_gain && ((retuned.is_none() && output_gains.is_none()) || route.gain == 0.0) {
                    signals.push((Vec::new(), Vec::new()));
                    continue;
                }
                let channel = match route.source {
                    Source::LowRms => 0,
                    Source::MidRms => 1,
                    Source::HighRms => 2,
                };
                let original = bands.ok_or("missing RMS bands")?;
                let replacement = retuned.unwrap_or(original);
                let filter = |input: &[[f64; 3]], apply_gain: bool| -> Result<Vec<f64>, String> {
                    let mut signal = Vec::with_capacity(input.len());
                    let mut state = 0.0;
                    for (index, row) in input.iter().enumerate() {
                        if !row[channel].is_finite() {
                            return Err("RMS bands must be finite".into());
                        }
                        let value = row[channel] * if apply_gain { output_gains.as_ref().map_or(1.0, |g| g[index][channel]) } else { 1.0 };
                    if let Some(alpha) = route.smoothing {
                            if index > 0 {
                                state += alpha * (value - state);
                            }
                        } else {
                            state = value;
                        }
                        signal.push(state);
                    }
                    Ok(signal)
                };
                signals.push((filter(original, false)?, filter(replacement, true)?));
            }
            for (index, row) in output.iter_mut().enumerate() {
                let time = index as f64 / fps;
                if time < scene.start || (time >= scene.end && !lane.carry_after) {
                    continue;
                }
                let sample = |keys: &[Keyframe], interpolation: Interpolation| {
                    let position = keys.partition_point(|key| key.time <= time);
                    if keys.is_empty() {
                        0.0
                    } else if position == 0 {
                        keys[0].value
                    } else if position == keys.len() {
                        keys[position - 1].value
                    } else {
                        let a = &keys[position - 1];
                        let b = &keys[position];
                        let u = (time - a.time) / (b.time - a.time);
                        match interpolation {
                            Interpolation::Quintic => {
                                a.value
                                    + (b.value - a.value)
                                        * u
                                        * u
                                        * u
                                        * (10.0 + u * (-15.0 + 6.0 * u))
                            }
                            Interpolation::Linear => a.value + (b.value - a.value) * u,
                            Interpolation::Smooth => {
                                let progress =
                                    u.powi(4) * (35.0 + u * (-84.0 + u * (70.0 - 20.0 * u)));
                                a.value + (b.value - a.value) * progress
                            }
                        }
                    }
                };
                let mut value = sample(&lane.keyframes, lane.interpolation)
                    - sample(
                        &lane.reference_keyframes,
                        lane.reference_interpolation.unwrap_or(lane.interpolation),
                    );
                for (route, (original_signal, new_signal)) in lane.routes.iter().zip(&signals) {
                    if time >= scene.end
                        || (route.gain == route.reference_gain
                            && ((retuned.is_none() && output_gains.is_none()) || route.gain == 0.0))
                    {
                        continue;
                    }
                    let smooth = |x: f64| {
                        let x = x.clamp(0.0, 1.0);
                        x.powi(4) * (35.0 + x * (-84.0 + x * (70.0 - 20.0 * x)))
                    };
                    let weight = route.window.as_ref().map_or(1.0, |w| {
                        smooth((time - w.start) / (w.attack - w.start))
                            * (1.0 - smooth((time - w.release_start) / (w.end - w.release_start)))
                    });
                    value += (route.gain * (new_signal[index] - route.center)
                        - route.reference_gain * (original_signal[index] - route.center))
                        * weight;
                }
                if !value.is_finite() {
                    return Err("automation produced an invalid value".into());
                }
                if let Some(column) = lane.parameter.index() {
                    row[column] += value;
                    if !row[column].is_finite()
                        || (lane.parameter == Parameter::Zoom && row[column] <= 0.0)
                    {
                        return Err("automation produced an invalid value".into());
                    }
                } else if value != 0.0 {
                    let c = num_complex::Complex64::new(row[0], row[1]);
                    let heading = crate::model_io::fixed_point_effect_headings(c)
                        .ok_or("cyan/magenta direction unavailable at this seed")?;
                    let offset = if lane.parameter == Parameter::CyanOffset {
                        0
                    } else {
                        2
                    };
                    row[0] += value * heading[offset];
                    row[1] += value * heading[offset + 1];
                    if !row[0].is_finite() || !row[1].is_finite() {
                        return Err("automation produced an invalid value".into());
                    }
                }
            }
        }
    }
    Ok(output)
}
