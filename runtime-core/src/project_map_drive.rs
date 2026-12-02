//! Native signal ports for local Julia Scale and Turn directions.
//!
//! Both headings come from the marked repelling fixed-point inverse-return
//! response in `model_io`. They are Euclidean unit vectors in the c chart,
//! evaluated at the authored position. A route depth therefore measures a
//! displacement in complex coordinates, not a finite change in Julia scale,
//! an angle, or distance in the Map metric.
//!
//! Version 1 uses the graph-chart retraction: add the requested tangent
//! coordinates to c and derive its Map embedding from that position. This
//! retains the historical local-direction technique without importing its
//! lobe limiter or silently claiming to integrate an exact scale/turn flow.
//! There is no clipping, wrapping, frame fallback, or source-dependent axis.
//! On a valid chart the composition is C³ whenever its authored inputs are C³.
//! `certify_frame_bounds` lets a compiled path certify the whole authored domain;
//! a runtime check remains in place for callers outside the project compiler.
//!
//! Stacked chart layers are output of this evaluator, never project state.
//! Every signed layer records its actual lower and upper Cartesian endpoints,
//! in route-ID order. The same result drives playback, export and preview.

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::model_io::fixed_point_effect_headings;

pub const MAP_DRIVE_VERSION: &str = "map-drive/1";
pub const MAX_COMPLEX_COORDINATE: f64 = 1.0e6;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DriveAxis {
    Scale,
    Turn,
}

/// A normalized source times the physical route depth, after the native
/// routing evaluator has applied the route's enabled state and source policy.
#[derive(Clone, Debug, PartialEq)]
pub struct DriveSample {
    pub route_id: String,
    pub source_id: String,
    pub axis: DriveAxis,
    pub amount: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DriveContribution {
    pub route_id: String,
    pub source_id: String,
    pub axis: DriveAxis,
    pub amount: f64,
    pub delta: [f64; 2],
    pub lower: [f64; 2],
    pub upper: [f64; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MapDriveFrame {
    pub authored: [f64; 2],
    pub resolved: [f64; 2],
    pub scale_direction: Option<[f64; 2]>,
    pub turn_direction: Option<[f64; 2]>,
    pub contributions: Vec<DriveContribution>,
    /// Reserved decomposition term. The v1 chart retraction has no nonlinear
    /// correction; a future composition must expose any correction explicitly.
    pub correction: [f64; 2],
}

/// Resolve local direction inputs and return the exact signed chart stack.
/// Inputs are sorted by route ID, so graph storage order cannot change rounding
/// or the displayed decomposition. Duplicate IDs are rejected.
pub fn resolve(authored: [f64; 2], samples: &[DriveSample]) -> Result<MapDriveFrame, String> {
    validate_coordinate(authored, "authored c")?;
    let mut ordered: Vec<&DriveSample> = samples.iter().collect();
    ordered.sort_unstable_by(|left, right| left.route_id.cmp(&right.route_id));
    for (index, sample) in ordered.iter().enumerate() {
        if sample.route_id.trim().is_empty() || sample.source_id.trim().is_empty() {
            return Err("Scale/Turn inputs require persistent route and source IDs".into());
        }
        if index > 0 && ordered[index - 1].route_id == sample.route_id {
            return Err(format!(
                "duplicate Scale/Turn route ID: {}",
                sample.route_id
            ));
        }
        if !sample.amount.is_finite() {
            return Err(format!(
                "Scale/Turn route {} has a nonfinite amount",
                sample.route_id
            ));
        }
    }

    let headings = fixed_point_effect_headings(Complex64::new(authored[0], authored[1]));
    if ordered.iter().any(|sample| sample.amount != 0.0) && headings.is_none() {
        return Err(format!(
            "Scale/Turn directions are unavailable at c = ({}, {}): the marked repelling fixed-point chart is invalid",
            authored[0], authored[1]
        ));
    }
    let scale_direction = headings.map(|h| [h[0], h[1]]);
    let turn_direction = headings.map(|h| [h[2], h[3]]);
    let mut resolved = authored;
    let mut contributions = Vec::with_capacity(ordered.len());
    for sample in ordered {
        let delta = if sample.amount == 0.0 {
            // A zero or bypassed route is neutral even outside this chart.
            [0.0, 0.0]
        } else {
            let direction = match sample.axis {
                DriveAxis::Scale => scale_direction,
                DriveAxis::Turn => turn_direction,
            }
            .expect("nonzero requests require a valid frame above");
            [sample.amount * direction[0], sample.amount * direction[1]]
        };
        let lower = resolved;
        let upper = [lower[0] + delta[0], lower[1] + delta[1]];
        validate_coordinate(
            upper,
            &format!("Scale/Turn route {} result", sample.route_id),
        )?;
        contributions.push(DriveContribution {
            route_id: sample.route_id.clone(),
            source_id: sample.source_id.clone(),
            axis: sample.axis,
            amount: sample.amount,
            delta,
            lower,
            upper,
        });
        resolved = upper;
    }
    Ok(MapDriveFrame {
        authored,
        resolved,
        scale_direction,
        turn_direction,
        contributions,
        correction: [0.0, 0.0],
    })
}

fn validate_coordinate(point: [f64; 2], label: &str) -> Result<(), String> {
    if point
        .iter()
        .any(|value| !value.is_finite() || value.abs() > MAX_COMPLEX_COORDINATE)
    {
        return Err(format!(
            "{label} exceeds finite supported complex coordinates"
        ));
    }
    Ok(())
}

/// Certify that every c in the closed rectangle belongs to the smooth chart of
/// the marked repelling branch. The caller supplies whole-span curve bounds,
/// for example outward Bernstein hulls, rather than sampled extrema.
///
/// All arithmetic is enclosed with outward f64 rounding; square roots receive
/// an additional one-ULP guard. This is a conservative floating-point domain
/// check, not a machine-checked proof of the platform math library. A box that
/// cannot be certified is an error even if sampled points appear acceptable.
pub fn certify_frame_bounds(min: [f64; 2], max: [f64; 2]) -> Result<(), String> {
    validate_coordinate(min, "Scale/Turn chart bound")?;
    validate_coordinate(max, "Scale/Turn chart bound")?;
    if min[0] > max[0] || min[1] > max[1] {
        return Err("Scale/Turn chart bounds are reversed".into());
    }
    // The principal square-root cut in c coordinates is [1/4, +infinity).
    // Requiring strict separation also excludes the branch point itself.
    if !(max[0] < 0.25 || min[1] > 0.0 || max[1] < 0.0) {
        return Err("Scale/Turn path bounds touch the marked fixed-point branch cut".into());
    }
    let real = Interval::new(min[0], max[0]);
    let imag = Interval::new(min[1], max[1]);
    let one = Interval::point(1.0);
    let four = Interval::point(4.0);
    let two = Interval::point(2.0);
    let discriminant_real = one.sub(four.mul(real));
    let discriminant_imag = Interval::point(0.0).sub(four.mul(imag));
    let magnitude = discriminant_real
        .square()
        .add(discriminant_imag.square())
        .sqrt();
    // For sqrt(z)=u+iv on the principal chart,
    // u²=(|z|+Re(z))/2 and v²=(|z|-Re(z))/2.
    let root_real = magnitude.add(discriminant_real).div_positive(two).sqrt();
    let root_imag_squared = magnitude
        .sub(discriminant_real)
        .div_positive(two)
        .nonnegative();
    let multiplier_squared = one.sub(root_real).square().add(root_imag_squared);
    if !multiplier_squared.lo.is_finite() || multiplier_squared.lo <= 1.0 {
        return Err("Scale/Turn path bounds do not certify a strictly repelling marked fixed point; refine the path or choose another region".into());
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    fn new(lo: f64, hi: f64) -> Self {
        Self { lo, hi }
    }
    fn point(value: f64) -> Self {
        Self::new(value, value)
    }
    fn add(self, other: Self) -> Self {
        Self::new(
            (self.lo + other.lo).next_down(),
            (self.hi + other.hi).next_up(),
        )
    }
    fn sub(self, other: Self) -> Self {
        Self::new(
            (self.lo - other.hi).next_down(),
            (self.hi - other.lo).next_up(),
        )
    }
    fn mul(self, other: Self) -> Self {
        let products = [
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        ];
        Self::new(
            products
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                .next_down(),
            products
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
                .next_up(),
        )
    }
    fn square(self) -> Self {
        let a = self.lo * self.lo;
        let b = self.hi * self.hi;
        Self::new(
            if self.lo <= 0.0 && self.hi >= 0.0 {
                0.0
            } else {
                a.min(b).next_down().max(0.0)
            },
            a.max(b).next_up(),
        )
    }
    fn div_positive(self, other: Self) -> Self {
        debug_assert!(other.lo > 0.0);
        self.mul(Self::new(
            other.hi.recip().next_down(),
            other.lo.recip().next_up(),
        ))
    }
    fn nonnegative(self) -> Self {
        Self::new(self.lo.max(0.0), self.hi.max(0.0))
    }
    fn sqrt(self) -> Self {
        Self::new(
            self.lo.max(0.0).sqrt().next_down().max(0.0),
            self.hi.max(0.0).sqrt().next_up(),
        )
    }
}

/// A visual-only Mandelbrot background. It is a finite escape-time image, not
/// a membership certificate, distance field, or source of path geometry.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MandelbrotViewport {
    pub min_re: f64,
    pub max_re: f64,
    pub min_im: f64,
    pub max_im: f64,
}

impl MandelbrotViewport {
    pub fn validate(&self) -> Result<(), String> {
        validate_coordinate([self.min_re, self.min_im], "Mandelbrot viewport")?;
        validate_coordinate([self.max_re, self.max_im], "Mandelbrot viewport")?;
        if self.max_re <= self.min_re || self.max_im <= self.min_im {
            return Err("Mandelbrot viewport must have positive finite spans".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct MandelbrotRaster {
    pub viewport: MandelbrotViewport,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Choose the viewport once at pointer-down, then keep passing it unchanged
/// while dragging. Points should cover the selected node and adjacent spans.
pub fn viewport_for_points(points: &[[f64; 2]], aspect: f64) -> Result<MandelbrotViewport, String> {
    if points.is_empty() || !aspect.is_finite() || !(0.25..=4.0).contains(&aspect) {
        return Err(
            "Mandelbrot preview needs points and an aspect ratio between 0.25 and 4".into(),
        );
    }
    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    for point in points {
        validate_coordinate(*point, "Mandelbrot preview point")?;
        for axis in 0..2 {
            min[axis] = min[axis].min(point[axis]);
            max[axis] = max[axis].max(point[axis]);
        }
    }
    let center = [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5];
    let height = ((max[1] - min[1]) * 1.35)
        .max((max[0] - min[0]) * 1.35 / aspect)
        .max(0.02);
    let width = height * aspect;
    let viewport = MandelbrotViewport {
        min_re: center[0] - width * 0.5,
        max_re: center[0] + width * 0.5,
        min_im: center[1] - height * 0.5,
        max_im: center[1] + height * 0.5,
    };
    viewport.validate()?;
    Ok(viewport)
}

/// Produce row-major RGBA pixels, top row at maximum imaginary coordinate.
/// Work limits keep a preview request from blocking the native worker for an
/// unbounded amount of time. Pixel centers use the caller's stable viewport.
pub fn render_mandelbrot(
    viewport: MandelbrotViewport,
    width: u32,
    height: u32,
    max_iter: u32,
) -> Result<MandelbrotRaster, String> {
    viewport.validate()?;
    if width == 0 || height == 0 || width > 512 || height > 512 {
        return Err("Mandelbrot preview dimensions must be between 1 and 512 pixels".into());
    }
    if !(16..=2048).contains(&max_iter)
        || u64::from(width) * u64::from(height) * u64::from(max_iter) > 134_217_728
    {
        return Err("Mandelbrot preview exceeds its iteration/work limit".into());
    }
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height {
        let im = viewport.max_im
            - (f64::from(y) + 0.5) / f64::from(height) * (viewport.max_im - viewport.min_im);
        for x in 0..width {
            let re = viewport.min_re
                + (f64::from(x) + 0.5) / f64::from(width) * (viewport.max_re - viewport.min_re);
            let inside = crate::visual_metrics::mandelbrot_membership(
                Complex64::new(re, im),
                max_iter as usize,
            );
            // Muted background keeps the authored and driven path overlays legible.
            rgba.extend_from_slice(if inside {
                &[9, 15, 22, 255]
            } else {
                &[42, 57, 70, 255]
            });
        }
    }
    Ok(MandelbrotRaster {
        viewport,
        width,
        height,
        rgba,
    })
}
