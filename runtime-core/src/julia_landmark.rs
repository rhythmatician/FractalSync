//! Continuation of the marked rehearsal period-two root.
//!
//! The mathematical disk and motion bounds are proved in
//! the research referenced by issue #291. That proof is not present in this checkout. Floating-point
//! arithmetic is not covered by that proof; `ROUNDING_ALLOWANCE` is an
//! operational allowance, not an interval-arithmetic certificate.
use num_complex::Complex64;

const C0: Complex64 = Complex64::new(-0.745, 0.113);
const P0: Complex64 = Complex64::new(-0.7324979197513622, 0.2430129269991843);
const PARAMETER_RADIUS: f64 = 0.0005;
const ROOT_RADIUS: f64 = 0.001;
const ROUNDING_ALLOWANCE: f64 = 1e-13;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Held,
    Predictor,
    Corrected,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pixels_per_unit: f64,
}
impl View {
    pub fn new(height: u32, zoom: f64, span: f64) -> Option<Self> {
        let scale = f64::from(height) * zoom / span;
        if height == 0
            || !zoom.is_finite()
            || zoom <= 0.0
            || !span.is_finite()
            || span <= 0.0
            || !scale.is_finite()
        {
            return None;
        }
        Some(Self {
            pixels_per_unit: scale,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub parameter: Complex64,
    pub anchor: Complex64,
    /// Conservative operational estimate, including floating-point allowance.
    pub error_pixels: f64,
    /// Parameter displacement since the last corrected root, not elapsed time.
    pub stale_distance: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackingError {
    OutsideCertificate,
    RootNotIsolated,
    InvalidNumber,
}

#[derive(Clone, Debug)]
pub struct Tracker {
    frame: Frame,
    reference_c: Complex64,
    reference_p: Complex64,
}
impl Tracker {
    pub fn new() -> Result<Self, TrackingError> {
        let p = correct(C0, P0)?;
        Ok(Self {
            frame: Frame {
                parameter: C0,
                anchor: p,
                error_pixels: 0.0,
                stale_distance: 0.0,
            },
            reference_c: C0,
            reference_p: p,
        })
    }
    pub fn frame(&self) -> Frame {
        self.frame
    }
    /// Computes a complete frame before changing any published state.
    pub fn update(&mut self, c: Complex64, mode: Mode, view: View) -> Result<Frame, TrackingError> {
        if !c.re.is_finite() || !c.im.is_finite() {
            return Err(TrackingError::InvalidNumber);
        }
        // Leave room for rounding in the disk membership calculation.
        if (c - C0).norm() + ROUNDING_ALLOWANCE > PARAMETER_RADIUS {
            return Err(TrackingError::OutsideCertificate);
        }
        let delta = c - self.reference_c;
        let distance = delta.norm();
        let (anchor, error) = match mode {
            Mode::Held => (self.reference_p, 1.5 * distance + ROUNDING_ALLOWANCE),
            Mode::Predictor => (
                self.reference_p - delta / (2.0 * self.reference_p + 1.0),
                27.0 / 8.0 * distance * distance + ROUNDING_ALLOWANCE,
            ),
            Mode::Corrected => {
                let predicted = self.reference_p - delta / (2.0 * self.reference_p + 1.0);
                (correct(c, predicted)?, ROUNDING_ALLOWANCE)
            }
        };
        let error_pixels = error * view.pixels_per_unit;
        if !anchor.re.is_finite() || !anchor.im.is_finite() || !error_pixels.is_finite() {
            return Err(TrackingError::InvalidNumber);
        }
        let frame = Frame {
            parameter: c,
            anchor,
            error_pixels,
            stale_distance: if mode == Mode::Corrected {
                0.0
            } else {
                distance
            },
        };
        if mode == Mode::Corrected {
            self.reference_c = c;
            self.reference_p = anchor;
        }
        self.frame = frame;
        Ok(frame)
    }
}

fn correct(c: Complex64, mut p: Complex64) -> Result<Complex64, TrackingError> {
    for _ in 0..4 {
        let derivative = 2.0 * p + 1.0;
        if derivative.norm() < 0.1 {
            return Err(TrackingError::RootNotIsolated);
        }
        p -= (p * p + p + c + 1.0) / derivative;
    }
    let residual = (p * p + p + c + 1.0).norm();
    // The residual and distance to the other quadratic root must leave room
    // inside the proved isolating disk, including numerical allowance.
    if !residual.is_finite()
        || residual > 1e-14
        || (p - P0).norm() + ROUNDING_ALLOWANCE >= ROOT_RADIUS
        || (2.0 * p + 1.0).norm() <= 2.0 * ROOT_RADIUS
    {
        return Err(TrackingError::RootNotIsolated);
    }
    Ok(p)
}

