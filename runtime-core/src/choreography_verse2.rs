//! Recovered studio Verse 2 seed response. The caller supplies its recorded
//! hi-hat attack and composes the resulting lobe positions along the authored
//! transfer path. This module does not identify musical roles or run CycleBank.

use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Verse2Routing {
    /// Low-band RMS which reaches full cyan input before lobe clipping.
    pub low_full_scale: f64,
    pub high_gain: f64,
    pub hihat_gain: f64,
    pub excursion_gain: f64,
}

impl Default for Verse2Routing {
    fn default() -> Self {
        Self {
            low_full_scale: 0.92,
            high_gain: 0.38,
            hihat_gain: 1.12,
            excursion_gain: 1.28,
        }
    }
}

impl Verse2Routing {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.low_full_scale.is_finite()
            || self.low_full_scale <= 0.0
            || !self.high_gain.is_finite()
            || self.high_gain < 0.0
            || !self.hihat_gain.is_finite()
            || self.hihat_gain < 0.0
            || !self.excursion_gain.is_finite()
            || self.excursion_gain < 0.0
        {
            return Err("Verse 2 routing gains must be finite and nonnegative, and low full scale must be positive");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RoutingKeyframe {
    pub time: f64,
    pub value: f64,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RoutingInterpolation {
    Linear,
    #[default]
    Smooth,
}

/// Independent control lanes on the studio seconds clock. Empty lanes keep
/// their recovered defaults; endpoint values are held outside the keys.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Verse2RoutingTimeline {
    #[serde(default)]
    pub interpolation: RoutingInterpolation,
    #[serde(default)]
    pub low_full_scale: Vec<RoutingKeyframe>,
    #[serde(default)]
    pub high_gain: Vec<RoutingKeyframe>,
    #[serde(default)]
    pub hihat_gain: Vec<RoutingKeyframe>,
    #[serde(default)]
    pub excursion_gain: Vec<RoutingKeyframe>,
}

impl Verse2RoutingTimeline {
    pub fn validate(&self) -> Result<(), &'static str> {
        for (keys, strictly_positive) in [
            (&self.low_full_scale, true),
            (&self.high_gain, false),
            (&self.hihat_gain, false),
            (&self.excursion_gain, false),
        ] {
            for (index, key) in keys.iter().enumerate() {
                if !key.time.is_finite()
                    || !key.value.is_finite()
                    || key.time < 0.0
                    || key.value < 0.0
                    || (strictly_positive && key.value <= 0.0)
                    || (index > 0 && keys[index - 1].time >= key.time)
                {
                    return Err("Verse 2 keyframes must be finite, ordered, and nonnegative; low full scale must be positive");
                }
            }
        }
        Ok(())
    }

    fn lane(&self, keys: &[RoutingKeyframe], time: f64, default: f64) -> f64 {
        let Some(first) = keys.first() else {
            return default;
        };
        if time <= first.time {
            return first.value;
        }
        let right = keys.partition_point(|key| key.time < time);
        if right == keys.len() {
            return keys[keys.len() - 1].value;
        }
        let left = keys[right - 1];
        let next = keys[right];
        let mut u = (time - left.time) / (next.time - left.time);
        if matches!(self.interpolation, RoutingInterpolation::Smooth) {
            u = u.powi(4) * (35.0 + u * (-84.0 + u * (70.0 - 20.0 * u)));
        }
        left.value + (next.value - left.value) * u
    }

    pub fn at(&self, time: f64) -> Verse2Routing {
        let defaults = Verse2Routing::default();
        Verse2Routing {
            low_full_scale: self.lane(&self.low_full_scale, time, defaults.low_full_scale),
            high_gain: self.lane(&self.high_gain, time, defaults.high_gain),
            hihat_gain: self.lane(&self.hihat_gain, time, defaults.hihat_gain),
            excursion_gain: self.lane(&self.excursion_gain, time, defaults.excursion_gain),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Verse2RoutingSource {
    Fixed(Verse2Routing),
    Timeline { timeline: Verse2RoutingTimeline },
}

impl Default for Verse2RoutingSource {
    fn default() -> Self {
        Self::Fixed(Verse2Routing::default())
    }
}

impl Verse2RoutingSource {
    pub fn validate(&self) -> Result<(), &'static str> {
        match self {
            Self::Fixed(value) => value.validate(),
            Self::Timeline { timeline } => timeline.validate(),
        }
    }
    pub fn at(&self, time: f64) -> Verse2Routing {
        match self {
            Self::Fixed(value) => *value,
            Self::Timeline { timeline } => timeline.at(time),
        }
    }
}

// Follow the attracting cycle from the superattracting centre along a ray.
pub(crate) fn attracting_cycle(seed: C, period: u64, mut z: C) -> Option<C> {
    for _ in 0..30 {
        let mut next = z;
        let mut multiplier = C::new(1., 0.);
        for _ in 0..period {
            multiplier *= 2. * next;
            next = next * next + seed;
        }
        let error = next - z;
        if error.norm() < 1e-13 {
            if multiplier.norm() >= 0.995 {
                return None;
            }
            let mut next = z;
            for _ in 1..period {
                next = next * next + seed;
                if (next - z).norm() < 1e-9 {
                    return None;
                }
            }
            return Some(z);
        }
        z -= error / (multiplier - 1.);
        if !z.re.is_finite() || !z.im.is_finite() {
            return None;
        }
    }
    None
}

/// Historical numerical approximation of the attracting-lobe extent.
pub fn lobe_extent(target: C, period: u64, direction: C, step: f64) -> f64 {
    let mut z = C::new(0., 0.);
    let mut inside = 0.;
    for i in 1..=96 {
        let distance = i as f64 * step;
        if let Some(next) = attracting_cycle(target + direction * distance, period, z) {
            (inside, z) = (distance, next);
            continue;
        }
        let mut outside = distance;
        for _ in 0..15 {
            let mid = (inside + outside) * 0.5;
            if let Some(next) = attracting_cycle(target + direction * mid, period, z) {
                (inside, z) = (mid, next);
            } else {
                outside = mid;
            }
        }
        break;
    }
    0.97 * inside
}

/// Components before and after the coupled lobe-bound limiter.
///
/// Requests use the ray extent found for their *combined* direction. The
/// limiter correction is their combined clipping, not a claim that each
/// direction has its own independently measurable boundary.
#[derive(Clone, Copy, Debug)]
pub struct LobeDecomposition {
    pub authored: C,
    pub cyan_request: C,
    pub magenta_request: C,
    pub limiter_correction: C,
    pub final_seed: C,
}

/// Evaluate the original coupled cyan/magenta lobe-bound response.
pub fn lobe_position(
    target: C,
    period: u64,
    radius: f64,
    headings: [f64; 4],
    low: f64,
    high: f64,
    hihat_attack: f64,
    routing: Verse2Routing,
) -> C {
    lobe_decomposition(target, period, radius, headings, low, high, hihat_attack, routing).final_seed
}

pub fn lobe_decomposition(
    target: C,
    period: u64,
    radius: f64,
    headings: [f64; 4],
    low: f64,
    high: f64,
    hihat_attack: f64,
    routing: Verse2Routing,
) -> LobeDecomposition {
    let [sx, sy, rx, ry] = headings;
    let scale = (low / routing.low_full_scale).clamp(0., 1.);
    let turn = (routing.high_gain * high + routing.hihat_gain * hihat_attack).clamp(0., 1.);
    let cyan = C::new(sx, sy) * scale;
    let magenta = C::new(rx, ry) * turn;
    let response = cyan + magenta;
    let length = response.norm();
    if length <= 1e-9 {
        return LobeDecomposition { authored: target, cyan_request: C::new(0., 0.), magenta_request: C::new(0., 0.), limiter_correction: C::new(0., 0.), final_seed: target };
    }
    let direction = response / length;
    let extent = lobe_extent(target, period, direction, radius / 8.);
    let final_seed = target + direction * (extent * (routing.excursion_gain * length).min(1.));
    let cyan_request = cyan * (extent * routing.excursion_gain);
    let magenta_request = magenta * (extent * routing.excursion_gain);
    LobeDecomposition {
        authored: target,
        cyan_request,
        magenta_request,
        limiter_correction: final_seed - (target + cyan_request + magenta_request),
        final_seed,
    }
}

/// Apply a verified generator replay to the approved recording. The reference
/// and replay must use the same five-channel studio features and path inputs.
/// Other channels and every frame outside Verse 2 are required to be unchanged.
pub fn apply_verse2_delta(
    approved: &[[f64; 10]],
    original_replay: &[[f64; 10]],
    edited_replay: &[[f64; 10]],
    fps: f64,
) -> Result<Vec<[f64; 10]>, &'static str> {
    if approved.len() != original_replay.len()
        || approved.len() != edited_replay.len()
        || !fps.is_finite()
        || fps <= 0.0
    {
        return Err("Verse 2 replay has a mismatched frame clock");
    }
    let mut output = approved.to_vec();
    for (i, (baseline, edited)) in original_replay.iter().zip(edited_replay).enumerate() {
        let t = i as f64 / fps;
        let in_verse = (178.68..203.55).contains(&t);
        if in_verse && ((approved[i][0] - baseline[0]).hypot(approved[i][1] - baseline[1]) > 2e-12)
        {
            return Err("Verse 2 replay does not match the approved reference");
        }
        for j in 0..10 {
            if !baseline[j].is_finite() || !edited[j].is_finite() || !approved[i][j].is_finite() {
                return Err("Verse 2 replay contains nonfinite frame values");
            }
            if (j >= 2 || !in_verse) && baseline[j] != edited[j] {
                return Err("Verse 2 replay changed an unrelated channel or scene");
            }
        }
        if in_verse {
            for j in 0..2 {
                if baseline[j] != edited[j] {
                    let value = approved[i][j] + (edited[j] - baseline[j]);
                    if !value.is_finite() {
                        return Err("Verse 2 replay produced a nonfinite seed");
                    }
                    output[i][j] = value;
                }
            }
        }
    }
    Ok(output)
}
