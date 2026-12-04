//! Opt-in acoustic center-frequency layouts on the conventional ERB-rate scale.
//!
//! The rounded Glasberg--Moore expressions used here are
//! `ERB_N(f) = 24.7 * (1 + 0.00437*f)` Hz and
//! `E(f) = 21.4 * log10(1 + 0.00437*f)` Cams, with `f` in Hz.
//! See Glasberg and Moore (1990), doi:10.1016/0378-5955(90)90170-T, and
//! Moore (2014), equations 1--2, doi:10.1177/2331216514550620.
//!
//! These are nominal auditory widths at moderate levels for normal hearing,
//! not measured equivalent noise bandwidths of an `AnalyticBand` kernel.
//! This module chooses neither a kernel nor decimation, establishes no image
//! or alias rejection, and does not make a layout a validated auditory model.
//! Callers supply those choices when constructing an analytic bank.

use serde::{Deserialize, Serialize};
use std::f64::consts::LN_10;

pub const AUDITORY_LAYOUT_VERSION: &str = "auditory-layout/1";

/// Resource ceiling for this small experimental layout helper, not an
/// auditory-resolution recommendation. Each request also sets its own budget.
pub const MAX_ERB_CHANNELS: usize = 4096;

const ERB_SLOPE_PER_HZ: f64 = 0.00437;
const ERB_RATE_SCALE: f64 = 21.4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuditoryLayoutError {
    InvalidConfig(&'static str),
    ChannelLimitExceeded { limit: usize },
    UnrepresentableSpacing,
    AllocationFailed,
}

impl std::fmt::Display for AuditoryLayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid ERB layout: {message}"),
            Self::ChannelLimitExceeded { limit } => {
                write!(f, "ERB layout exceeds the requested {limit}-channel limit")
            }
            Self::UnrepresentableSpacing => {
                write!(
                    f,
                    "ERB spacing does not produce distinct representable centers"
                )
            }
            Self::AllocationFailed => write!(f, "ERB layout allocation failed"),
        }
    }
}

impl std::error::Error for AuditoryLayoutError {}

fn require_nonnegative_finite(value: f64, name: &'static str) -> Result<(), AuditoryLayoutError> {
    if !value.is_finite() || value < 0.0 {
        return Err(AuditoryLayoutError::InvalidConfig(name));
    }
    Ok(())
}

/// Conventional nominal auditory ERB_N in Hz. This is not a filter cutoff,
/// passband half-width, or measured equivalent noise bandwidth.
pub fn nominal_erb_width_hz(frequency_hz: f64) -> Result<f64, AuditoryLayoutError> {
    require_nonnegative_finite(frequency_hz, "frequency must be finite and nonnegative")?;
    Ok(24.7 * (1.0 + ERB_SLOPE_PER_HZ * frequency_hz))
}

/// Convert acoustic Hz to conventional ERB-rate (Cams). `ln_1p` avoids
/// cancellation near zero; the formula is the rounded 21.4*log10 expression.
pub fn hz_to_erb_rate(frequency_hz: f64) -> Result<f64, AuditoryLayoutError> {
    require_nonnegative_finite(frequency_hz, "frequency must be finite and nonnegative")?;
    Ok((ERB_SLOPE_PER_HZ * frequency_hz).ln_1p() * (ERB_RATE_SCALE / LN_10))
}

/// Inverse of the conventional ERB-rate expression, retaining precision near
/// zero with `exp_m1`. Values whose inverse overflows f64 are rejected.
pub fn erb_rate_to_hz(erb_rate: f64) -> Result<f64, AuditoryLayoutError> {
    require_nonnegative_finite(erb_rate, "ERB-rate must be finite and nonnegative")?;
    let frequency_hz = (erb_rate * (LN_10 / ERB_RATE_SCALE)).exp_m1() / ERB_SLOPE_PER_HZ;
    if !frequency_hz.is_finite() {
        return Err(AuditoryLayoutError::InvalidConfig(
            "ERB-rate has no finite representable frequency",
        ));
    }
    Ok(frequency_hz)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ErbLayoutConfig {
    pub source_sample_rate: u32,
    /// Included exactly as the first center; zero is allowed for diagnostics.
    pub min_center_hz: f64,
    /// Inclusive bound on computed centers, strictly below source Nyquist.
    pub max_center_hz: f64,
    /// Positive spacing on the ERB-rate axis, not a frequency spacing in Hz.
    pub step_erb: f64,
    /// Explicit allocation/output budget, in 1..=MAX_ERB_CHANNELS.
    pub max_channels: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct ErbBand {
    pub center_hz: f64,
    pub erb_rate: f64,
    /// Nominal full auditory ERB_N width, not an AnalyticBand kernel parameter.
    pub nominal_erb_hz: f64,
}

impl ErbLayoutConfig {
    /// Generate `E_min + k*step_erb` in increasing index order, without
    /// cumulative stepping drift. The first center is the exact configured
    /// lower bound; subsequent centers are inverse-transformed grid points.
    /// The upper bound is never appended or snapped to complete a partial
    /// interval. Boundary comparisons use the computed f64 values.
    ///
    /// Invalid or over-budget layouts fail as a whole. At most max_channels
    /// records are allocated, and at most max_channels+1 candidates evaluated.
    /// No returned band implies that its eventual filter fits below Nyquist.
    pub fn bands(&self) -> Result<Vec<ErbBand>, AuditoryLayoutError> {
        let invalid = AuditoryLayoutError::InvalidConfig;
        if self.source_sample_rate == 0 {
            return Err(invalid("source sample rate must be positive"));
        }
        require_nonnegative_finite(
            self.min_center_hz,
            "minimum center must be finite and nonnegative",
        )?;
        require_nonnegative_finite(
            self.max_center_hz,
            "maximum center must be finite and nonnegative",
        )?;
        if self.max_center_hz < self.min_center_hz {
            return Err(invalid(
                "maximum center must be at least the minimum center",
            ));
        }
        if self.max_center_hz >= f64::from(self.source_sample_rate) / 2.0 {
            return Err(invalid(
                "maximum center must be strictly below source Nyquist",
            ));
        }
        if !self.step_erb.is_finite() || self.step_erb <= 0.0 {
            return Err(invalid("ERB-rate spacing must be finite and positive"));
        }
        if !(1..=MAX_ERB_CHANNELS).contains(&self.max_channels) {
            return Err(invalid("channel budget is outside 1..=MAX_ERB_CHANNELS"));
        }
        let first_rate = hz_to_erb_rate(self.min_center_hz)?;
        let last_rate = hz_to_erb_rate(self.max_center_hz)?;
        let mut bands: Vec<ErbBand> = Vec::new();
        bands
            .try_reserve_exact(self.max_channels)
            .map_err(|_| AuditoryLayoutError::AllocationFailed)?;
        for index in 0..=self.max_channels {
            let erb_rate = first_rate + index as f64 * self.step_erb;
            if !erb_rate.is_finite() || erb_rate > last_rate {
                break;
            }
            let center_hz = if index == 0 {
                self.min_center_hz
            } else {
                erb_rate_to_hz(erb_rate)?
            };
            if center_hz > self.max_center_hz {
                break;
            }
            if let Some(previous) = bands.last() {
                if erb_rate <= previous.erb_rate || center_hz <= previous.center_hz {
                    return Err(AuditoryLayoutError::UnrepresentableSpacing);
                }
            }
            if index == self.max_channels {
                return Err(AuditoryLayoutError::ChannelLimitExceeded {
                    limit: self.max_channels,
                });
            }
            bands.push(ErbBand {
                center_hz,
                erb_rate,
                nominal_erb_hz: nominal_erb_width_hz(center_hz)?,
            });
            if center_hz == self.max_center_hz {
                break;
            }
        }
        Ok(bands)
    }
}
