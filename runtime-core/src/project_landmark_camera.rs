//! Deterministic native landmark-relative camera references.
//!
//! Reference changes are song-clock transitions, not stateful per-render
//! ticks. The existing camera center channels remain independently authored
//! framing offsets. The renderer receives a separate resolved center. A
//! missing landmark is an error; no nearest-root swap or stale center is
//! published with a new c.
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::julia_landmark::{Mode, Tracker, View};
use crate::model_io::marked_repelling_multiplier;
use crate::project_inverse_landmark::InverseBranch;
use crate::project_landmark_atlas::MovingBranch;

pub const VERSION: &str = "landmark-camera/1";
pub const INVERSE_VERSION: &str = "landmark-camera/2";
pub const MOVING_VERSION: &str = "landmark-camera/3";
const SPAN: f64 = 2.7;
const MAX_COORDINATE: f64 = 1.0e6;
const MAX_EVENTS: usize = 4096;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Landmark {
    MarkedFixedPoint,
    MarkedOppositePreimage,
    OtherFixedPoint,
    OtherOppositePreimage,
    RehearsalPeriodTwo,
}

const LANDMARKS: [Landmark; 5] = [
    Landmark::MarkedFixedPoint,
    Landmark::MarkedOppositePreimage,
    Landmark::OtherFixedPoint,
    Landmark::OtherOppositePreimage,
    Landmark::RehearsalPeriodTwo,
];

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LandmarkSample {
    pub id: Landmark,
    pub label: String,
    pub position: [f64; 2],
    pub residual: f64,
    /// Only the existing local period-two tracker supplies an operational
    /// world-coordinate error estimate. Neither case certifies shader pixels.
    pub world_error_estimate: Option<f64>,
}

fn complex(point: [f64; 2]) -> Complex64 {
    Complex64::new(point[0], point[1])
}
fn pair(point: Complex64) -> [f64; 2] {
    [point.re, point.im]
}
fn valid_point(point: [f64; 2]) -> bool {
    point.iter().all(|x| x.is_finite() && x.abs() <= MAX_COORDINATE)
}

impl Landmark {
    pub fn sample(self, parameter: [f64; 2]) -> Result<LandmarkSample, String> {
        if !valid_point(parameter) {
            return Err("invalid landmark parameter".into());
        }
        let c = complex(parameter);
        let (p, residual, world_error_estimate, label) = match self {
            Self::RehearsalPeriodTwo => {
                let mut tracker = Tracker::new().map_err(|e| format!("period-two tracker: {e:?}"))?;
                // Unit viewport scale converts its operational pixel estimate
                // into a world-coordinate estimate. Keep the existing disk.
                let view = View::new(1, 1.0, 1.0).ok_or("invalid tracker view")?;
                let frame = tracker.update(c, Mode::Synchronous, view)
                    .map_err(|e| format!("period-two tracker: {e:?}"))?;
                (frame.anchor, frame.residual, Some(frame.error_pixels), "Rehearsal period-two root")
            }
            _ => {
                let m = marked_repelling_multiplier(c)
                    .ok_or("fixed-point landmark outside the marked repelling chart")?;
                let marked = m / 2.0;
                let other = 1.0 - marked;
                let (root, preimage, label) = match self {
                    Self::MarkedFixedPoint => (marked, false, "Marked fixed point"),
                    Self::MarkedOppositePreimage => (marked, true, "Marked opposite preimage"),
                    Self::OtherFixedPoint => (other, false, "Other fixed point"),
                    Self::OtherOppositePreimage => (other, true, "Other opposite preimage"),
                    Self::RehearsalPeriodTwo => unreachable!(),
                };
                if (2.0 * root).norm() <= 1.0 {
                    return Err("selected fixed point is not repelling".into());
                }
                let p = if preimage { -root } else { root };
                (p, (p * p + c - root).norm(), None, label)
            }
        };
        if !valid_point(pair(p)) || !residual.is_finite() {
            return Err("landmark evaluation is nonfinite".into());
        }
        Ok(LandmarkSample {
            id: self, label: label.into(), position: pair(p), residual, world_error_estimate,
        })
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Reference {
    Fixed { offset: [f64; 2] },
    Landmark { landmark: Landmark },
    InverseBranch { branch: InverseBranch },
    MovingInverse { branch: MovingBranch },
}

const ORIGIN: Reference = Reference::Fixed { offset: [0.0, 0.0] };

impl Reference {
    pub fn is_tracking(self) -> bool {
        matches!(self, Self::Landmark { .. } | Self::InverseBranch { .. } | Self::MovingInverse { .. })
    }
    pub fn is_inverse(self) -> bool {
        matches!(self, Self::InverseBranch { .. } | Self::MovingInverse { .. })
    }
    pub fn is_moving(self) -> bool { matches!(self, Self::MovingInverse { .. }) }
    fn resolve(self, c: [f64; 2]) -> Result<[f64; 2], String> {
        match self {
            Self::Fixed { offset } => Ok(offset),
            Self::Landmark { landmark } => landmark.sample(c).map(|s| s.position),
            Self::InverseBranch { branch } => branch.sample(c).map(|s| s.position),
            Self::MovingInverse { .. } => Err("moving landmark requires its compiled path atlas".into()),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ReferenceEvent {
    pub id: String,
    pub time_seconds: f64,
    pub transition_seconds: f64,
    pub target: Reference,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LandmarkCamera {
    pub version: String,
    pub events: Vec<ReferenceEvent>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CameraFrame {
    /// The event's destination, even while transitioning.
    pub reference: Reference,
    pub transitioning: bool,
    pub reference_offset: [f64; 2],
    pub center: [f64; 2],
}

impl Default for LandmarkCamera {
    fn default() -> Self {
        Self { version: VERSION.into(), events: Vec::new() }
    }
}

impl LandmarkCamera {
    pub fn validate(&self, duration: f64) -> Result<(), String> {
        if !matches!(self.version.as_str(), VERSION | INVERSE_VERSION | MOVING_VERSION) || self.events.len() > MAX_EVENTS {
            return Err("unsupported landmark camera version or too many reference events".into());
        }
        let mut previous_end = 0.0;
        for event in &self.events {
            let start = event.time_seconds;
            let end = start + event.transition_seconds;
            if !start.is_finite() || !end.is_finite() || start < previous_end ||
                end <= start || end > duration {
                return Err(format!("invalid or overlapping landmark transition: {}", event.id));
            }
            if let Reference::Fixed { offset } = event.target {
                if !valid_point(offset) {
                    return Err(format!("invalid fixed camera reference: {}", event.id));
                }
            }
            if let Reference::InverseBranch { branch } = event.target {
                if !matches!(self.version.as_str(), INVERSE_VERSION | MOVING_VERSION) {
                    return Err("inverse references require landmark-camera/2".into());
                }
                branch.sample(branch.initial_c)?;
            }
            if let Reference::MovingInverse { branch } = event.target {
                if self.version != MOVING_VERSION {
                    return Err("moving inverse references require landmark-camera/3".into());
                }
                branch.validate()?;
            }
            previous_end = end;
        }
        Ok(())
    }

    /// Install an event into a draft only. The Project validator additionally
    /// checks global persistent identities. No history-dependent replay state.
    pub fn insert(&mut self, event: ReferenceEvent, duration: f64) -> Result<(), String> {
        let mut next = self.clone();
        if event.target.is_moving() && matches!(next.version.as_str(), VERSION | INVERSE_VERSION) {
            next.version = MOVING_VERSION.into();
        } else if event.target.is_inverse() && next.version == VERSION {
            next.version = INVERSE_VERSION.into();
        }
        next.events.push(event);
        next.events.sort_by(|a,b| a.time_seconds.total_cmp(&b.time_seconds));
        next.validate(duration)?;
        *self = next;
        Ok(())
    }

    pub fn evaluate(&self, time: f64, c: [f64; 2], framing: [f64; 2]) -> Result<CameraFrame, String> {
        self.evaluate_with_atlas(time,c,framing,|_,_,_|Err("moving landmark requires its compiled path atlas".into()))
    }

    /// The event index identifies a distinct path lift even when two events
    /// have identical initial branch words. Ordinary references retain their
    /// exact original evaluator.
    pub fn evaluate_with_atlas(&self,time:f64,c:[f64;2],framing:[f64;2],
        mut atlas:impl FnMut(usize,f64,[f64;2])->Result<[f64;2],String>) -> Result<CameraFrame,String> {
        let mut resolve=|index:usize| {
            let target=self.events[index].target;
            if target.is_moving() {atlas(index,time,c)} else {target.resolve(c)}
        };
        if !time.is_finite() || !valid_point(c) || !valid_point(framing) {
            return Err("invalid landmark camera input".into());
        }
        let index = self.events.partition_point(|event| event.time_seconds <= time);
        let mut transitioning = false;
        let (reference, offset) = if index == 0 {
            (ORIGIN, [0.0, 0.0])
        } else {
            let event = &self.events[index - 1];
            let target = resolve(index-1)?;
            if time < event.time_seconds + event.transition_seconds {
                transitioning = true;
                let from = if index > 1 { resolve(index-2)? } else { ORIGIN.resolve(c)? };
                let u = (time - event.time_seconds) / event.transition_seconds;
                // Symmetric evaluation prevents near-one cancellation. The
                // first three derivatives vanish at each endpoint.
                let w = blend(u);
                let offset = if w == 0.0 { from } else {
                    std::array::from_fn(|axis| from[axis] + w * (target[axis] - from[axis]))
                };
                (event.target, offset)
            } else {
                (event.target, target)
            }
        };
        let center = if offset == [0.0, 0.0] { framing } else {
            std::array::from_fn(|axis| framing[axis] + offset[axis])
        };
        if !valid_point(center) {
            return Err("resolved landmark camera exceeds supported coordinates".into());
        }
        Ok(CameraFrame { reference, transitioning, reference_offset: offset, center })
    }
}

fn blend(u: f64) -> f64 {
    fn half(x: f64) -> f64 {
        x.powi(4) * (35.0 + x * (-84.0 + x * (70.0 - 20.0 * x)))
    }
    if u <= 0.5 { half(u) } else { 1.0 - half(1.0 - u) }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Candidate {
    pub landmark: LandmarkSample,
    /// Right/down displacement from viewport center, in units of its minimum
    /// dimension. The host performs only the CSS pixel placement.
    pub viewport_offset: [f64; 2],
}

pub fn candidates(c: [f64; 2], center: [f64; 2], zoom: f64, rotation: f64) -> Result<Vec<Candidate>, String> {
    if !valid_point(c) || !valid_point(center) || !zoom.is_finite() || zoom <= 0.0 || !rotation.is_finite() {
        return Err("invalid landmark preview pose".into());
    }
    Ok(LANDMARKS.into_iter().filter_map(|id| {
        let landmark = id.sample(c).ok()?;
        let viewport_offset = viewport_offset(landmark.position, center, zoom, rotation).ok()?;
        Some(Candidate { landmark, viewport_offset })
    }).collect())
}

/// Inverse of the native shader's clockwise camera rotation (presentation
/// rotation is zero). CSS y points downward. Shared by both catalogs.
pub(crate) fn viewport_offset(position: [f64; 2], center: [f64; 2], zoom: f64, rotation: f64) -> Result<[f64; 2], String> {
    if !valid_point(position) || !valid_point(center) || !zoom.is_finite() || zoom <= 0.0 || !rotation.is_finite() {
        return Err("invalid landmark preview pose".into());
    }
    let relative = (complex(position) - complex(center)) * Complex64::from_polar(1.0, rotation) * (zoom / SPAN);
    if !relative.norm().is_finite() {
        return Err("nonfinite landmark viewport offset".into());
    }
    Ok([relative.re, -relative.im])
}
