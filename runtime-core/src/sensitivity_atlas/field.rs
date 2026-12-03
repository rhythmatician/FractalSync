//! One analytic sensitivity factor and its coherent Cartesian derivatives.
//!
//! This is the response of the marked preimage `A -> -p -> p`, not an
//! evaluation of the supremum over all Julia points. An atlas value certificate
//! can bound the missing factor. It does not certify agreement of derivatives
//! with the possibly nonsmooth supremum.

use num_complex::Complex64;

/// Cartesian derivatives of the logarithm of a positive operational gain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensitivityJet {
    pub log_gain: f64,
    pub gradient: [f64; 2],
    pub hessian: [[f64; 2]; 2],
}

impl SensitivityJet {
    fn is_finite(&self) -> bool {
        self.log_gain.is_finite()
            && self.gradient.iter().all(|x| x.is_finite())
            && self.hessian.iter().flatten().all(|x| x.is_finite())
    }

    /// Apply a spatially constant floor to the reciprocal gain.
    ///
    /// If `h = log(k)`, this returns the jet of
    /// `h_eff = log(k / sqrt(1 + epsilon^2 * k^2))`. The floor is not part of
    /// the cached natural factor. Its spatial derivatives are zero in this
    /// operation; a time-varying floor additionally requires the explicit
    /// time derivatives in the dynamical equations.
    ///
    /// Log-domain evaluation avoids forming either `k^2` or `epsilon^2`.
    pub fn regularize(&self, epsilon: f64) -> Result<Self, &'static str> {
        if !self.is_finite() || !epsilon.is_finite() || epsilon < 0.0 {
            return Err("nonfinite sensitivity jet or invalid regularization floor");
        }
        if epsilon == 0.0 {
            return Ok(*self);
        }

        let log_epsilon = epsilon.ln();
        let r = log_epsilon + self.log_gain;
        let (log_gain, first, complement) = if r > 0.0 {
            let e = (-2.0 * r).exp();
            (
                -log_epsilon - 0.5 * e.ln_1p(),
                e / (1.0 + e),
                1.0 / (1.0 + e),
            )
        } else {
            let e = (2.0 * r).exp();
            (
                self.log_gain - 0.5 * e.ln_1p(),
                1.0 / (1.0 + e),
                e / (1.0 + e),
            )
        };
        let second = -2.0 * first * complement;
        let mut result = Self {
            log_gain,
            gradient: self.gradient.map(|x| first * x),
            hessian: [[0.0; 2]; 2],
        };
        for i in 0..2 {
            for j in 0..2 {
                result.hessian[i][j] =
                    first * self.hessian[i][j] + (second * self.gradient[i]) * self.gradient[j];
            }
        }
        if result.is_finite() {
            Ok(result)
        } else {
            Err("regularized sensitivity jet is not representable")
        }
    }
}

fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

fn usable_denominator(z: Complex64) -> bool {
    // Complex division squares the denominator components. Reject numerical
    // underflow rather than manufacturing a finite result at a singularity.
    finite(z) && z.norm() >= f64::MIN_POSITIVE.sqrt()
}

/// Evaluate the response factor `B(c) = A'(c)` of a genuine marked preimage.
///
/// `p = (1 + sqrt(1 - 4c))/2` and `A = sqrt(-p-c)` use the principal roots.
/// The accepted branch region is `Re(c) < 0` with both radicands in the open
/// right half-plane. The atlas builder checks the stronger uniform
/// inverse-contraction conditions needed for its whole-Julia certificates.
/// These numerical branch guards alone do not certify that construction.
///
/// `log|B|` is harmonic on this nonzero holomorphic branch, so one analytic
/// calculation supplies the value, gradient, and Hessian with no finite
/// difference stencil or tile-dependent interpolation.
pub fn exterior_preimage_jet(c: Complex64) -> Result<SensitivityJet, &'static str> {
    if !finite(c) || c.re >= 0.0 {
        return Err("parameter is outside the marked exterior branch region");
    }
    let one = Complex64::new(1.0, 0.0);
    let discriminant = one - 4.0 * c;
    if !finite(discriminant) || discriminant.re <= 0.0 {
        return Err("fixed-point square root is unavailable");
    }
    let d = discriminant.sqrt();
    if !usable_denominator(d) {
        return Err("fixed-point response denominator is unavailable");
    }
    let p = (one + d) * 0.5;
    let a_squared = -p - c;
    if !finite(a_squared) || a_squared.re <= 0.0 {
        return Err("preimage square root is outside the marked branch region");
    }
    let a = a_squared.sqrt();
    if !usable_denominator(a) {
        return Err("preimage response denominator is unavailable");
    }

    let d_inv = one / d;
    let d_inv_squared = d_inv * d_inv;
    let p_first = -d_inv;
    let p_second = -2.0 * d_inv * d_inv_squared;
    let p_third = -12.0 * d_inv * d_inv_squared * d_inv_squared;
    // Differentiate A^2 = -p-c through order three. B, B', B'' are the
    // first, second and third derivatives of that same marked point.
    let b = (-p_first - one) / (2.0 * a);
    if !usable_denominator(b) {
        return Err("analytic sensitivity factor is zero or unrepresentable");
    }
    let b_first = (-p_second - 2.0 * b * b) / (2.0 * a);
    let b_second = (-p_third - 6.0 * b * b_first) / (2.0 * a);
    let log_first = b_first / b;
    let log_second = b_second / b - log_first * log_first;
    let result = SensitivityJet {
        log_gain: b.norm().ln(),
        gradient: [log_first.re, -log_first.im],
        hessian: [
            [log_second.re, -log_second.im],
            [-log_second.im, -log_second.re],
        ],
    };
    if result.is_finite() {
        Ok(result)
    } else {
        Err("analytic sensitivity jet is not representable")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual={actual:.16e}, expected={expected:.16e}, tolerance={tolerance:.3e}"
        );
    }

    #[test]
    fn real_exterior_factor_matches_the_exact_gain_formula() {
        for c_abs in [45.0 / 16.0, 3.0, 5.0, 10.0, 20.0, 100.0] {
            let r = (1.0_f64 + (1.0_f64 + 4.0 * c_abs).sqrt()) / 2.0;
            let a = (c_abs - r).sqrt();
            let expected = (r - 1.0) / ((2.0 * r - 1.0) * a);
            let jet = exterior_preimage_jet(Complex64::new(-c_abs, 0.0)).unwrap();
            close(jet.log_gain.exp(), expected, 4e-16);
            assert_eq!(jet.gradient[1], 0.0);
            assert_eq!(jet.hessian[0][1], 0.0);
        }
    }

    #[test]
    fn cartesian_jets_match_independent_centered_value_differences() {
        // The implementation has no numerical differentiation. This check
        // differentiates its scalar output independently in both coordinates.
        let points = [
            Complex64::new(-3.0, 0.2),
            Complex64::new(-5.0, 2.0),
            Complex64::new(-10.0, -1.0),
        ];
        let step = 1e-4;
        for c in points {
            let jet = exterior_preimage_jet(c).unwrap();
            assert_eq!(jet.hessian[0][1], jet.hessian[1][0]);
            assert_eq!(jet.hessian[0][0] + jet.hessian[1][1], 0.0);
            for axis in 0..2 {
                let shift = if axis == 0 {
                    Complex64::new(step, 0.0)
                } else {
                    Complex64::new(0.0, step)
                };
                let plus = exterior_preimage_jet(c + shift).unwrap().log_gain;
                let minus = exterior_preimage_jet(c - shift).unwrap().log_gain;
                close(jet.gradient[axis], (plus - minus) / (2.0 * step), 2e-8);
                close(
                    jet.hessian[axis][axis],
                    (plus - 2.0 * jet.log_gain + minus) / (step * step),
                    2e-7,
                );
            }
            let dx = Complex64::new(step, 0.0);
            let dy = Complex64::new(0.0, step);
            let mixed = (exterior_preimage_jet(c + dx + dy).unwrap().log_gain
                - exterior_preimage_jet(c + dx - dy).unwrap().log_gain
                - exterior_preimage_jet(c - dx + dy).unwrap().log_gain
                + exterior_preimage_jet(c - dx - dy).unwrap().log_gain)
                / (4.0 * step * step);
            close(jet.hessian[0][1], mixed, 1e-7);
        }
    }

    #[test]
    fn conjugate_parameters_have_conjugate_cartesian_jets() {
        let upper = exterior_preimage_jet(Complex64::new(-10.0, 1.0)).unwrap();
        let lower = exterior_preimage_jet(Complex64::new(-10.0, -1.0)).unwrap();
        assert_eq!(upper.log_gain, lower.log_gain);
        assert_eq!(upper.gradient[0], lower.gradient[0]);
        assert_eq!(upper.gradient[1], -lower.gradient[1]);
        assert_eq!(upper.hessian[0][0], lower.hessian[0][0]);
        assert_eq!(upper.hessian[0][1], -lower.hessian[0][1]);
    }

    #[test]
    fn regularization_preserves_the_zero_floor_and_bounds_gain() {
        let jet = exterior_preimage_jet(Complex64::new(-10.0, 1.0)).unwrap();
        assert_eq!(jet.regularize(0.0).unwrap(), jet);
        for epsilon in [1e-200, 0.01, 0.25, 10.0, 1e200] {
            let regularized = jet.regularize(epsilon).unwrap();
            assert!(regularized.log_gain <= jet.log_gain);
            assert!(regularized.log_gain <= -epsilon.ln());
            let r = epsilon * jet.log_gain.exp();
            if r.is_finite() && r * r < f64::MAX {
                close(
                    regularized.log_gain,
                    jet.log_gain - 0.5 * (r * r).ln_1p(),
                    2e-14,
                );
            }
        }
    }

    #[test]
    fn regularized_jets_match_spatial_value_differences() {
        let c = Complex64::new(-5.0, 2.0);
        let epsilon = 4.0;
        let jet = exterior_preimage_jet(c)
            .unwrap()
            .regularize(epsilon)
            .unwrap();
        let step = 1e-4;
        for axis in 0..2 {
            let shift = if axis == 0 {
                Complex64::new(step, 0.0)
            } else {
                Complex64::new(0.0, step)
            };
            let plus = exterior_preimage_jet(c + shift)
                .unwrap()
                .regularize(epsilon)
                .unwrap()
                .log_gain;
            let minus = exterior_preimage_jet(c - shift)
                .unwrap()
                .regularize(epsilon)
                .unwrap()
                .log_gain;
            close(jet.gradient[axis], (plus - minus) / (2.0 * step), 2e-9);
            close(
                jet.hessian[axis][axis],
                (plus - 2.0 * jet.log_gain + minus) / (step * step),
                2e-7,
            );
        }
        let dx = Complex64::new(step, 0.0);
        let dy = Complex64::new(0.0, step);
        let value = |point| {
            exterior_preimage_jet(point)
                .unwrap()
                .regularize(epsilon)
                .unwrap()
                .log_gain
        };
        let mixed = (value(c + dx + dy) - value(c + dx - dy) - value(c - dx + dy)
            + value(c - dx - dy))
            / (4.0 * step * step);
        close(jet.hessian[0][1], mixed, 1e-7);
    }

    #[test]
    fn log_domain_regularization_avoids_exponential_overflow() {
        let large = SensitivityJet {
            log_gain: 1000.0,
            gradient: [1.0, -2.0],
            hessian: [[3.0, 4.0], [4.0, -3.0]],
        };
        let limited = large.regularize(0.25).unwrap();
        assert_eq!(limited.log_gain, -(0.25_f64).ln());
        assert_eq!(limited.gradient, [0.0, 0.0]);
        assert_eq!(limited.hessian, [[0.0; 2]; 2]);
        let small = SensitivityJet {
            log_gain: -1000.0,
            ..large
        };
        assert_eq!(small.regularize(0.25).unwrap(), small);
    }

    #[test]
    fn unsupported_or_unrepresentable_inputs_are_refused() {
        for c in [
            Complex64::new(f64::NAN, 0.0),
            Complex64::new(-10.0, f64::INFINITY),
            Complex64::new(0.0, 0.0),
            Complex64::new(-1.0, 0.0),
            Complex64::new(-f64::MAX, 0.0),
        ] {
            assert!(exterior_preimage_jet(c).is_err());
        }
        let jet = exterior_preimage_jet(Complex64::new(-10.0, 0.0)).unwrap();
        for epsilon in [-0.1, f64::NAN, f64::INFINITY] {
            assert!(jet.regularize(epsilon).is_err());
        }
        let invalid = SensitivityJet {
            log_gain: f64::NAN,
            ..jet
        };
        assert!(invalid.regularize(0.0).is_err());
    }
}
