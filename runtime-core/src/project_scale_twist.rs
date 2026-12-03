//! Marked inverse-return coordinates for native Map authoring.
//!
//! This is a coordinate chart, not a replacement Map metric. The intrinsic
//! path compiler still works on the same surface in its c chart. Here
//! `S = -ln |m|`, `T = -arg(m)`, and `m = 1 - sqrt(1 - 4c)` is the existing
//! marked repelling multiplier. The positive real multiplier ray never meets
//! `Re(m) < 1, |m| > 1`, so choosing `-2π < T < 0` gives a continuous real lift
//! across the negative real multiplier axis. The branch, lift and finite
//! numeric support are explicit; user input is never wrapped or clipped.
//!
//! Signal depths are natural-log scale and radians. Signed route amounts add
//! in these coordinates, then the exact inverse formula `c = m(2-m)/4` maps
//! the cumulative stack back to the Map. These are analytic inverse-return
//! observables, not claims about finite-depth rendered image measurements.

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::model_io::marked_repelling_multiplier;
use crate::project_map_drive::{
    self, DriveAxis, DriveContribution, DriveSample, MapDriveFrame, MAX_COMPLEX_COORDINATE,
};

pub const CHART_VERSION: &str = "julia-scale-twist/1";
pub const COMPOSITION_VERSION: &str = "scale-twist-additive/1";
pub const TWIST_MIN: f64 = -std::f64::consts::TAU;
pub const TWIST_MAX: f64 = 0.0;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ScaleTwistAxis {
    Scale,
    Twist,
}

impl ScaleTwistAxis {
    pub fn index(self) -> usize {
        match self {
            Self::Scale => 0,
            Self::Twist => 1,
        }
    }
}

impl From<DriveAxis> for ScaleTwistAxis {
    fn from(value: DriveAxis) -> Self {
        match value {
            DriveAxis::Scale => Self::Scale,
            DriveAxis::Turn => Self::Twist,
        }
    }
}

impl From<ScaleTwistAxis> for DriveAxis {
    fn from(value: ScaleTwistAxis) -> Self {
        match value {
            ScaleTwistAxis::Scale => Self::Scale,
            ScaleTwistAxis::Twist => Self::Turn,
        }
    }
}

fn validate_complex(c: [f64; 2]) -> Result<(), String> {
    if c.iter()
        .any(|v| !v.is_finite() || v.abs() > MAX_COMPLEX_COORDINATE)
    {
        return Err("Scale/Twist c exceeds finite supported complex coordinates".into());
    }
    if c[1] == 0.0 && c[0] >= 0.25 {
        return Err(
            "Scale/Twist c touches the marked fixed-point branch cut [1/4, infinity)".into(),
        );
    }
    Ok(())
}

/// Convert a supported c to its unique coordinates on the versioned marked
/// repelling chart. In particular, negative real multipliers have T = -π;
/// crossing that axis is continuous and never causes a 2π timeline jump.
pub fn to_coordinates(c: [f64; 2]) -> Result<[f64; 2], String> {
    validate_complex(c)?;
    let m = marked_repelling_multiplier(Complex64::new(c[0], c[1]))
        .filter(|m| m.re < 1.0)
        .ok_or_else(|| {
            "Scale/Twist requires a strictly repelling marked fixed point (|m| > 1, Re(m) < 1)"
                .to_string()
        })?;
    // Center atan2 around the negative multiplier ray instead of introducing
    // the principal-log seam exactly where many useful Map paths cross.
    let coordinates = [-m.norm().ln(), m.im.atan2(-m.re) - std::f64::consts::PI];
    validate_coordinates(coordinates)?;
    Ok(coordinates)
}

fn validate_coordinates(w: [f64; 2]) -> Result<(), String> {
    if w.iter().any(|v| !v.is_finite()) {
        return Err("Scale/Twist coordinates must be finite".into());
    }
    if w[0] >= 0.0 {
        return Err("Scale must be negative on the strictly repelling marked chart (S < 0)".into());
    }
    if !(TWIST_MIN < w[1] && w[1] < TWIST_MAX) {
        return Err("Twist must stay in the saved continuous lift (-2π, 0); wrapping or changing sheets is not implicit".into());
    }
    Ok(())
}

/// Inverse chart in natural-log/radian coordinates. This checks the selected
/// multiplier half-plane as well as the repelling condition. S < 0 and a
/// valid angle alone do not establish that the selected branch is retained.
pub fn to_complex(w: [f64; 2]) -> Result<[f64; 2], String> {
    validate_coordinates(w)?;
    let radius = (-w[0]).exp();
    // This equivalent phase choice retains exactly real c for T = -π.
    let (sin, cos) = (w[1] + std::f64::consts::PI).sin_cos();
    let m = Complex64::new(-radius * cos, radius * sin);
    if !m.re.is_finite() || !m.im.is_finite() || m.norm() <= 1.0 {
        return Err(
            "Scale/Twist multiplier is nonfinite or too close to the neutral boundary".into(),
        );
    }
    if m.re >= 1.0 {
        return Err(
            "Scale/Twist coordinates leave the marked multiplier half-plane Re(m) < 1".into(),
        );
    }
    // Factor the imaginary part before evaluating, avoiding subtraction of
    // nearly equal products near the branch boundary Re(m) = 1.
    let c = [
        0.25 * (m.re * (2.0 - m.re) + m.im * m.im),
        0.5 * m.im * (1.0 - m.re),
    ];
    validate_complex(c)?;
    // A rounded result must still have an observable on the declared chart.
    // Do not accept an input that rounds onto its neutral or branch boundary.
    to_coordinates(c)?;
    Ok(c)
}

/// Conservatively certify a whole c rectangle in this chart, using the
/// existing outward-rounded marked-branch certificate. This certifies chart
/// membership of supplied whole-span bounds, not the accuracy of the raster
/// metric or the future range of arbitrary external signal modulation.
pub fn certify_complex_bounds(min: [f64; 2], max: [f64; 2]) -> Result<(), String> {
    project_map_drive::certify_frame_bounds(min, max)
        .map_err(|error| error.replace("Scale/Turn", "Scale/Twist"))
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ScaleTwistContribution {
    pub route_id: String,
    pub source_id: String,
    pub axis: ScaleTwistAxis,
    pub amount: f64,
    /// Actual cumulative Scale/Twist endpoints for the signed area chart.
    pub lower: [f64; 2],
    pub upper: [f64; 2],
    /// Images of those same endpoints for the Mandelbrot overlay.
    pub lower_c: [f64; 2],
    pub upper_c: [f64; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ScaleTwistFrame {
    pub authored: [f64; 2],
    pub resolved: [f64; 2],
    pub authored_c: [f64; 2],
    pub resolved_c: [f64; 2],
    pub contributions: Vec<ScaleTwistContribution>,
}

impl ScaleTwistFrame {
    /// Shared c-preview payload. Every c layer is the actual nonlinear image
    /// of its Scale/Twist endpoints. The c deltas telescope by construction;
    /// there is no unreported nonlinear correction or linear-heading model.
    pub fn complex_projection(&self) -> MapDriveFrame {
        MapDriveFrame {
            authored: self.authored_c,
            resolved: self.resolved_c,
            scale_direction: None,
            turn_direction: None,
            contributions: self
                .contributions
                .iter()
                .map(|layer| DriveContribution {
                    route_id: layer.route_id.clone(),
                    source_id: layer.source_id.clone(),
                    axis: layer.axis.into(),
                    amount: layer.amount,
                    delta: [
                        layer.upper_c[0] - layer.lower_c[0],
                        layer.upper_c[1] - layer.lower_c[1],
                    ],
                    lower: layer.lower_c,
                    upper: layer.upper_c,
                })
                .collect(),
            correction: [0.0, 0.0],
        }
    }
}

/// Add signed route amounts in the authored chart and map each cumulative
/// layer to c. Route IDs determine a stable stack order. Each visible layer
/// must retain the declared chart, including layers canceled by later routes.
/// These are instantaneous checks; they are not a whole-time signal proof.
pub fn resolve(authored_c: [f64; 2], samples: &[DriveSample]) -> Result<ScaleTwistFrame, String> {
    let authored = to_coordinates(authored_c)?;
    let mut ordered: Vec<&DriveSample> = samples.iter().collect();
    ordered.sort_unstable_by(|a, b| a.route_id.cmp(&b.route_id));
    for (i, sample) in ordered.iter().enumerate() {
        if sample.route_id.trim().is_empty() || sample.source_id.trim().is_empty() {
            return Err("Scale/Twist inputs require persistent route and source IDs".into());
        }
        if i > 0 && ordered[i - 1].route_id == sample.route_id {
            return Err(format!(
                "duplicate Scale/Twist route ID: {}",
                sample.route_id
            ));
        }
        if !sample.amount.is_finite() {
            return Err(format!(
                "Scale/Twist route {} has a nonfinite amount",
                sample.route_id
            ));
        }
    }
    let mut resolved = authored;
    let mut resolved_c = authored_c;
    let mut contributions = Vec::with_capacity(ordered.len());
    for sample in ordered {
        let axis = ScaleTwistAxis::from(sample.axis);
        let lower = resolved;
        let lower_c = resolved_c;
        let mut upper = lower;
        if sample.amount != 0.0 {
            upper[axis.index()] += sample.amount;
        }
        let upper_c = if upper == lower {
            // Bypass/zero and sub-ULP offsets preserve the evaluator's exact
            // c, avoiding an unnecessary chart round trip at every frame.
            lower_c
        } else if upper == authored {
            authored_c
        } else {
            to_complex(upper)
                .map_err(|error| format!("Scale/Twist route {}: {error}", sample.route_id))?
        };
        contributions.push(ScaleTwistContribution {
            route_id: sample.route_id.clone(),
            source_id: sample.source_id.clone(),
            axis,
            amount: sample.amount,
            lower,
            upper,
            lower_c,
            upper_c,
        });
        resolved = upper;
        resolved_c = upper_c;
    }
    Ok(ScaleTwistFrame {
        authored,
        resolved,
        authored_c,
        resolved_c,
        contributions,
    })
}
