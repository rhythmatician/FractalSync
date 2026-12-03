//! Reference-preserving edits to the verified, recorded CycleBank bridge.
//!
//! This accepts a previously selected phase trace. It does not run CycleBank,
//! select modes, or infer a phase from audio at playback.
use serde::{Deserialize, Serialize};

/// Editable gain of the recovered difference between CycleBank breathing and
/// the original six-eighth-note breath. `reference_gain` is already baked in.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BridgeGain {
    pub gain: f64,
    pub reference_gain: f64,
    /// Ease the *edit* to zero before the end of the verified trace, in seconds.
    pub release_seconds: f64,
    /// Optional scene-scoped edit. No window means the entire verified span.
    #[serde(default)]
    pub window: Option<BridgeEditWindow>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BridgeEditWindow {
    pub start: f64,
    pub end: f64,
    pub attack_seconds: f64,
    pub release_seconds: f64,
}

/// Subset of fields in the versioned recovery artifact. Other fields preserve
/// provenance and diagnostics and do not affect evaluation.
#[derive(Clone, Debug, Deserialize)]
pub struct BridgeTrace {
    pub version: u32,
    pub reference_sha256: String,
    pub fps: f64,
    pub first_frame: usize,
    pub end_frame_exclusive: usize,
    pub zoom_adjustment_gain: f64,
    pub eighth_seconds: f64,
    pub old_breath_period_eighths: u32,
    pub entry_fade_seconds: f64,
    pub phase_at_frame: Vec<f64>,
}

fn smooth7(value: f64) -> f64 {
    let x = value.clamp(0.0, 1.0);
    x.powi(4) * (35.0 + x * (-84.0 + x * (70.0 - 20.0 * x)))
}

/// Apply an editable gain over an immutable reference. If unchanged, the
/// recorded frames are returned exactly and no trace is necessary. When a
/// gain changes, the caller must supply the server-computed SHA-256 of the
/// reference score; the trace's own hash must match it.
pub fn apply_bridge_breathing(
    frames: &[[f64; 10]],
    fps: f64,
    settings: &BridgeGain,
    trace: Option<&BridgeTrace>,
    reference_sha256: &str,
) -> Result<Vec<[f64; 10]>, String> {
    if !fps.is_finite()
        || fps <= 0.0
        || !settings.gain.is_finite()
        || !settings.reference_gain.is_finite()
        || !settings.release_seconds.is_finite()
        || settings.release_seconds <= 0.0
    {
        return Err("invalid bridge breathing gain, fade or score clock".into());
    }
    let mut result = frames.to_vec();
    if settings.gain == settings.reference_gain && trace.is_none() {
        return Ok(result);
    }
    let trace = trace.ok_or("the recorded CycleBank trace is required to change this gain")?;
    if trace.version != 1
        || trace.reference_sha256 != reference_sha256
        || reference_sha256.len() != 64
        || !reference_sha256.bytes().all(|b| b.is_ascii_hexdigit())
        || trace.fps != fps
        || trace.zoom_adjustment_gain != settings.reference_gain
        || trace.first_frame >= trace.end_frame_exclusive
        || trace.end_frame_exclusive > frames.len()
        || trace.phase_at_frame.len() != trace.end_frame_exclusive - trace.first_frame
        || !trace.eighth_seconds.is_finite()
        || trace.eighth_seconds <= 0.0
        || trace.old_breath_period_eighths == 0
        || !trace.entry_fade_seconds.is_finite()
        || trace.entry_fade_seconds <= 0.0
        || trace.phase_at_frame.iter().any(|p| !p.is_finite())
    {
        return Err("the recorded CycleBank trace does not match this score".into());
    }
    let start = trace.first_frame as f64 / fps;
    let end = trace.end_frame_exclusive as f64 / fps;
    if settings.release_seconds > end - start {
        return Err("bridge edit fade exceeds the verified interval".into());
    }
    if settings.window.as_ref().is_some_and(|w| {
        !w.start.is_finite()
            || !w.end.is_finite()
            || !w.attack_seconds.is_finite()
            || !w.release_seconds.is_finite()
            || w.start < start
            || w.end > end
            || w.start >= w.end
            || w.attack_seconds <= 0.0
            || w.release_seconds <= 0.0
            || w.attack_seconds + w.release_seconds > w.end - w.start
    }) {
        return Err("bridge edit window must lie inside the verified trace".into());
    }
    if settings.gain == settings.reference_gain {
        return Ok(result);
    }
    let gain_delta = settings.gain - settings.reference_gain;
    for (local, phase) in trace.phase_at_frame.iter().enumerate() {
        let index = trace.first_frame + local;
        let time = index as f64 / fps;
        let recorded_breath = 0.5 + 0.5 * phase.cos();
        let old_phase = std::f64::consts::TAU * (time - start)
            / trace.eighth_seconds
            / trace.old_breath_period_eighths as f64;
        let old_breath = 0.5 + 0.5 * old_phase.cos();
        let enter = smooth7((time - start) / trace.entry_fade_seconds);
        let release =
            1.0 - smooth7((time - (end - settings.release_seconds)) / settings.release_seconds);
        let scope = settings.window.as_ref().map_or(1.0, |w| {
            smooth7((time - w.start) / w.attack_seconds)
                * (1.0 - smooth7((time - (w.end - w.release_seconds)) / w.release_seconds))
        });
        result[index][4] += gain_delta * (recorded_breath - old_breath) * enter * release * scope;
        if !result[index][4].is_finite() || result[index][4] <= 0.0 {
            return Err(format!("bridge gain produces invalid zoom at {time:.3}s"));
        }
    }
    Ok(result)
}
