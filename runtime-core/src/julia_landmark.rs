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
    Synchronous,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pixels_per_unit: f64,
    localization_error: f64,
}
impl View {
    pub fn new(height: u32, zoom: f64, span: f64) -> Option<Self> {
        Self::with_localization_error(height, zoom, span, 0.0)
    }
    /// Include external localization and output rounding error in world-coordinate units.
    pub fn with_localization_error(
        height: u32,
        zoom: f64,
        span: f64,
        localization_error: f64,
    ) -> Option<Self> {
        let scale = f64::from(height) * zoom / span;
        if height == 0
            || !zoom.is_finite()
            || zoom <= 0.0
            || !span.is_finite()
            || span <= 0.0
            || !scale.is_finite()
            || scale <= 0.0
            || !localization_error.is_finite()
            || localization_error < 0.0
        {
            return None;
        }
        Some(Self {
            pixels_per_unit: scale,
            localization_error,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Confidence {
    NumericalEstimate,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub parameter: Complex64,
    pub anchor: Complex64,
    /// Operational estimate, including floating-point and caller allowances.
    /// Infinite until the first update supplies a view.
    pub error_pixels: f64,
    pub confidence: Confidence,
    pub residual: f64,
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
                error_pixels: f64::INFINITY,
                confidence: Confidence::NumericalEstimate,
                residual: (p * p + p + C0 + 1.0).norm(),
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
            Mode::Synchronous => {
                let p = -(Complex64::new(1.0, 0.0) + (Complex64::new(-3.0, 0.0) - 4.0 * c).sqrt())
                    / 2.0;
                {
                    let root = correct(c, p)?;
                    (root, root_error(c, root))
                }
            }
            Mode::Corrected => {
                let predicted = self.reference_p - delta / (2.0 * self.reference_p + 1.0);
                {
                    let root = correct(c, predicted)?;
                    (root, root_error(c, root))
                }
            }
        };
        let error_pixels =
            ((error + view.localization_error) * view.pixels_per_unit).max(f64::from_bits(1));
        if !anchor.re.is_finite() || !anchor.im.is_finite() || !error_pixels.is_finite() {
            return Err(TrackingError::InvalidNumber);
        }
        let frame = Frame {
            parameter: c,
            anchor,
            error_pixels,
            confidence: Confidence::NumericalEstimate,
            residual: (anchor * anchor + anchor + c + 1.0).norm(),
            stale_distance: if matches!(mode, Mode::Corrected | Mode::Synchronous) {
                0.0
            } else {
                distance
            },
        };
        if matches!(mode, Mode::Corrected | Mode::Synchronous) {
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

// Residual divided by a lower bound on distance to the other root estimates root error.
fn root_error(c: Complex64, p: Complex64) -> f64 {
    (p * p + p + c + 1.0).norm() / 0.66 + ROUNDING_ALLOWANCE
}
