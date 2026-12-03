//! Edits to the recovered, fixed-clock studio finale scale sawtooth.
use crate::choreography_bridge::BridgeEditWindow;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SawtoothGain {
    pub gain: f64,
    pub reference_gain: f64,
    pub window: BridgeEditWindow,
}

#[derive(Clone, Debug, Deserialize)]
pub struct SawtoothTrace {
    pub version: u32,
    pub reference_sha256: String,
    pub cycle_seconds: f64,
    pub offsets: Vec<[f64; 2]>,
}

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x.powi(4) * (35.0 + x * (-84.0 + x * (70.0 - 20.0 * x)))
}

pub fn apply_sawtooth(frames: &mut [[f64; 10]], fps: f64, edit: &SawtoothGain,
    trace: Option<&SawtoothTrace>, reference_hash: &str) -> Result<(), String> {
    let w = &edit.window;
    if !fps.is_finite() || fps <= 0.0 || !edit.gain.is_finite() || edit.reference_gain != 1.0
        || !w.start.is_finite() || !w.end.is_finite() || w.start < 443.0 || w.end > 483.21
        || w.start >= w.end || !w.attack_seconds.is_finite() || !w.release_seconds.is_finite()
        || w.attack_seconds <= 0.0 || w.release_seconds <= 0.0
        || w.attack_seconds + w.release_seconds > w.end - w.start {
        return Err("invalid finale sawtooth edit".into());
    }
    if edit.gain == edit.reference_gain { return Ok(()); }
    let trace = trace.ok_or("recovered finale sawtooth trace is required")?;
    if trace.version != 1 || trace.reference_sha256 != reference_hash || reference_hash.len() != 64
        || !reference_hash.bytes().all(|b| b.is_ascii_hexdigit()) || trace.offsets.len() != 721
        || !trace.cycle_seconds.is_finite() || trace.cycle_seconds <= 0.0
        || trace.offsets.iter().flatten().any(|v| !v.is_finite()) {
        return Err("finale sawtooth trace does not match the reference".into());
    }
    for (i, frame) in frames.iter_mut().enumerate() {
        let t = i as f64 / fps;
        if t < w.start || t >= w.end { continue; }
        let position = (((t - 439.0) / trace.cycle_seconds + 0.575) / 3.0).fract() * 720.0;
        let j = (position as usize).min(719);
        let f = position - j as f64;
        let scope = smooth((t - w.start) / w.attack_seconds)
            * (1.0 - smooth((t - (w.end - w.release_seconds)) / w.release_seconds));
        for k in 0..2 {
            let offset = trace.offsets[j][k] + (trace.offsets[j + 1][k] - trace.offsets[j][k]) * f;
            frame[k] += (edit.gain - 1.0) * scope * offset;
            if !frame[k].is_finite() {
                return Err(format!("finale sawtooth gain produces invalid c at {t:.3}s"));
            }
        }
    }
    Ok(())
}
