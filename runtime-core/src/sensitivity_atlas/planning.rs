//! A versioned metric-only projection of the quartic response field.
//! No signed distance, resolution claim, force, or legacy provider selection.
//! Evidence concerns the unregularized marked response, not the operational
//! metric's derivatives or pixel-level fidelity.

use super::{field::SensitivityJet, shore_field::quartic_preimage_jet, PreparedAtlas};
use num_complex::Complex64;

pub const QUARTIC_METRIC_PROVIDER_VERSION: &str =
    "experimental-quartic-response-field/1;conformal";

/// The caller explicitly decides whether the formula may be used without
/// whole-Julia value evidence. A required atlas query never falls back.
pub enum SensitivityMetricPolicy<'a> {
    OperationalContinuation,
    RequireAtlas(&'a PreparedAtlas),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SensitivityMetricEvidence {
    /// The selected formula is evaluable; no maximum-Julia fidelity is claimed.
    OperationalOnly,
    /// Mathematical envelope 1 <= k/|B| <= residual_upper, for the natural
    /// (unregularized) response factor. Does not include IEEE evaluator error.
    NaturalGainValueBound {
        residual_upper: f64,
        intersected_tiles: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensitivityMetricSample {
    pub provider_version: &'static str,
    /// h=log K and its Cartesian derivatives at fixed positive epsilon.
    pub log_gain_jet: SensitivityJet,
    /// G = exp(2h) I. This is a conformal metric, not the signed-distance graph.
    pub metric: [[f64; 2]; 2],
    pub evidence: SensitivityMetricEvidence,
}

/// Metric-only seam for future trajectory planners. The supported operational
/// region is Re(c)<0, subject to numeric representability, not the raster
/// provider's disk. Outside the atlas, continuation must be explicitly chosen.
/// This function does not change the active signed-distance provider.
pub fn query_quartic_sensitivity_metric(
    c: Complex64,
    epsilon: f64,
    policy: SensitivityMetricPolicy<'_>,
) -> Result<SensitivityMetricSample, &'static str> {
    let log_gain_jet = quartic_preimage_jet(c, epsilon)?;
    let g = (2.0 * log_gain_jet.log_gain).exp();
    if !g.is_finite() || g <= 0.0 || !g.recip().is_finite() {
        return Err("quartic metric coefficient or inverse is not representable");
    }
    let evidence = match policy {
        SensitivityMetricPolicy::OperationalContinuation => SensitivityMetricEvidence::OperationalOnly,
        SensitivityMetricPolicy::RequireAtlas(atlas) => {
            let sample = atlas.query(c)?;
            SensitivityMetricEvidence::NaturalGainValueBound {
                residual_upper: sample.residual_upper,
                intersected_tiles: sample.intersected_tiles,
            }
        }
    };
    Ok(SensitivityMetricSample {
        provider_version: QUARTIC_METRIC_PROVIDER_VERSION,
        log_gain_jet,
        metric: [[g, 0.0], [0.0, g]],
        evidence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry_provider::{query_authoring_geometry, GeometryValidity, AUTHORING_GEOMETRY_PROVIDER_VERSION};

    #[test]
    fn analytic_metric_is_independent_of_authoring_raster_domain_and_identity() {
        for c in [Complex64::new(-10.0, 0.0), Complex64::new(-2.0, 0.0)] {
            let raster = query_authoring_geometry(c, 0.25).unwrap();
            assert_eq!(raster.validity, GeometryValidity::OutsideDomain);
            assert_eq!(raster.provider_version, AUTHORING_GEOMETRY_PROVIDER_VERSION);
            let sample = query_quartic_sensitivity_metric(c, 0.25,
                SensitivityMetricPolicy::OperationalContinuation).unwrap();
            assert_eq!(sample.evidence, SensitivityMetricEvidence::OperationalOnly);
            assert_eq!(sample.provider_version, QUARTIC_METRIC_PROVIDER_VERSION);
            assert_eq!(sample.log_gain_jet, quartic_preimage_jet(c, 0.25).unwrap());
            assert!(sample.metric[0][0] > 0.0);
            assert_eq!(sample.metric[0][0], sample.metric[1][1]);
            assert_eq!(sample.metric[0][1], 0.0);
            if c.re == -2.0 {
                assert!((sample.metric[0][0] - 16.0).abs() < 1e-12);
            }
            let after = query_authoring_geometry(c, 0.25).unwrap();
            assert_eq!(after.provider_version, raster.provider_version);
            assert_eq!(after.validity, raster.validity);
        }
    }

    #[test]
    fn unsupported_and_unrepresentable_metrics_refuse_without_a_fallback() {
        let policy = SensitivityMetricPolicy::OperationalContinuation;
        assert!(query_quartic_sensitivity_metric(Complex64::new(0.1, 0.0), 0.25, policy).is_err());
        for epsilon in [0.0, f64::NAN, -0.1, 1e200] {
            assert!(query_quartic_sensitivity_metric(Complex64::new(-2.0, 0.0), epsilon,
                SensitivityMetricPolicy::OperationalContinuation).is_err());
        }
    }
}
