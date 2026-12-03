//! Smooth operational continuation of the analytic preimage response factor.
//!
//! On the original exterior branch, Z=1/B^2 and the squared reciprocal ruler
//! is |Z|. A quadratic reciprocal floor retains that modulus cusp at c=-2.
//! The quartic floor uses |Z|^2 instead, giving a smooth positive operational
//! field through that point. This does not extend the atlas's whole-Julia
//! sensitivity certificate to the Shore, or make Z a signed Shore ruler.

use super::field::SensitivityJet;
use num_complex::Complex64;

/// Analytic derivatives of the squared reciprocal response, Z=1/B^2.
/// Unlike B itself, this expression extends analytically through c=-2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReciprocalSquareJet {
    pub value: Complex64,
    pub first: Complex64,
    pub second: Complex64,
    pub third: Complex64,
}

fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

fn usable_denominator(z: Complex64) -> bool {
    finite(z) && z.norm() >= f64::MIN_POSITIVE.sqrt()
}

/// Evaluate Z and its first three complex derivatives on Re(c)<0.
///
/// Put d=sqrt(1-4c), p=(1+d)/2, q=A^2=-p-c. Then
/// Z=4q/(q')^2. The algebraically equivalent
/// q=-(c+2)p/(p+1) avoids subtractive cancellation near c=-2 and evaluates
/// its zero exactly. On this half-plane Re(d)>1, so q'=1/d-1 is nonzero.
///
/// This is an analytic continuation of a marked response expression. Only
/// separately certified atlas domains carry a maximum-Julia-gain guarantee.
pub fn reciprocal_square_jet(c: Complex64) -> Result<ReciprocalSquareJet, &'static str> {
    if !finite(c) || c.re >= 0.0 {
        return Err("parameter is outside the reciprocal-response branch region");
    }
    let one = Complex64::new(1.0, 0.0);
    let discriminant = one - 4.0 * c;
    if !finite(discriminant) || discriminant.re <= 0.0 {
        return Err("fixed-point square root is unavailable");
    }
    let d = discriminant.sqrt();
    if !usable_denominator(d) {
        return Err("fixed-point derivative denominator is unavailable");
    }
    let p = (one + d) * 0.5;
    if !usable_denominator(p + one) {
        return Err("stable preimage expression is unavailable");
    }
    let q = -(c + 2.0) * (p / (p + one));
    let d_inv = one / d;
    let d_inv_squared = d_inv * d_inv;
    let t = d_inv - one;
    if !usable_denominator(t) {
        return Err("reciprocal-response denominator is unavailable");
    }
    let u = 2.0 * d_inv * d_inv_squared;
    let v = 12.0 * d_inv * d_inv_squared * d_inv_squared;
    let w = 120.0 * d_inv * d_inv_squared * d_inv_squared * d_inv_squared;
    let t_inv = one / t;
    let t_inv_squared = t_inv * t_inv;
    let t_inv_cubed = t_inv_squared * t_inv;
    let t_inv_fourth = t_inv_squared * t_inv_squared;
    let t_inv_fifth = t_inv_fourth * t_inv;
    let result = ReciprocalSquareJet {
        value: 4.0 * q * t_inv_squared,
        first: 4.0 * t_inv - 8.0 * q * u * t_inv_cubed,
        second: -12.0 * u * t_inv_squared - 8.0 * q * v * t_inv_cubed
            + 24.0 * q * u * u * t_inv_fourth,
        third: -20.0 * v * t_inv_squared + 48.0 * u * u * t_inv_cubed - 8.0 * q * w * t_inv_cubed
            + 72.0 * q * u * v * t_inv_fourth
            - 96.0 * q * u * u * u * t_inv_fifth,
    };
    if [result.value, result.first, result.second, result.third]
        .into_iter()
        .all(finite)
    {
        Ok(result)
    } else {
        Err("reciprocal-response jet is not representable")
    }
}

/// Return the spatial jet and fixed-position derivative with respect to log(epsilon).
fn quartic_jet(
    z: ReciprocalSquareJet,
    epsilon: f64,
) -> Result<(SensitivityJet, f64), &'static str> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err("quartic reciprocal floor must be finite and strictly positive");
    }
    let log_z_squared = 2.0 * z.value.norm().ln();
    let log_epsilon_fourth = 4.0 * epsilon.ln();
    let largest = log_z_squared.max(log_epsilon_fourth);
    let log_denominator =
        largest + ((log_z_squared - largest).exp() + (log_epsilon_fourth - largest).exp()).ln();
    // s=sqrt(|Z|^2+epsilon^4). Scaling before products avoids forming either
    // |Z|^2 or epsilon^4 directly. All coefficient derivatives are at fixed epsilon.
    let inverse_s = (-0.5 * log_denominator).exp();
    let value = z.value * inverse_s;
    let first = z.first * inverse_s;
    let second = z.second * inverse_s;
    let product = value.conj() * first;
    let second_product = value.conj() * second;
    let first_norm_squared = first.norm_sqr();
    let u = [product.re, -product.im];
    let result = SensitivityJet {
        log_gain: -0.25 * log_denominator,
        gradient: [-0.5 * u[0], -0.5 * u[1]],
        hessian: [
            [
                u[0] * u[0] - 0.5 * (first_norm_squared + second_product.re),
                u[0] * u[1] + 0.5 * second_product.im,
            ],
            [
                u[0] * u[1] + 0.5 * second_product.im,
                u[1] * u[1] - 0.5 * (first_norm_squared - second_product.re),
            ],
        ],
    };
    let log_floor_derivative = -(log_epsilon_fourth - log_denominator).exp();
    if result.log_gain.is_finite()
        && result.gradient.iter().all(|x| x.is_finite())
        && result.hessian.iter().flatten().all(|x| x.is_finite())
        && log_floor_derivative.is_finite()
    {
        Ok((result, log_floor_derivative))
    } else {
        Err("quartic operational jet is not representable")
    }
}

/// Coherent Cartesian jet of h=-1/4 log(|Z|^2+epsilon^4), Re(c)<0, epsilon>0.
///
/// The gain is positive, at most 1/epsilon, and equals 1/epsilon at c=-2.
/// At fixed positive epsilon this expression is real-analytic throughout the
/// declared half-plane. It supplies an operational field, not a new assertion
/// about smoothness or derivative fidelity of maximum Julia sensitivity.
/// Its domain is not constrained by the unrelated legacy radius-two profile.
pub fn quartic_preimage_jet(c: Complex64, epsilon: f64) -> Result<SensitivityJet, &'static str> {
    Ok(quartic_jet(reciprocal_square_jet(c)?, epsilon)?.0)
}

/// Fixed-position partial derivative dh/depsilon for the same quartic field.
///
/// For a prescribed epsilon(t), h_t is this derivative times epsilon_dot.
/// The relative metric rate is 2 h_t and obeys |G_t|/G <= 2|epsilon_dot|/epsilon.
/// This helper supplies a coefficient only; it does not implement actuation,
/// integrate state, or account for the resulting metric-modulation work.
pub fn quartic_log_gain_epsilon_derivative(
    c: Complex64,
    epsilon: f64,
) -> Result<f64, &'static str> {
    let (_, derivative) = quartic_jet(reciprocal_square_jet(c)?, epsilon)?;
    let result = derivative / epsilon;
    if result.is_finite() {
        Ok(result)
    } else {
        Err("quartic floor derivative is not representable")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensitivity_atlas::field::exterior_preimage_jet;

    fn close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual={actual:.16e}, expected={expected:.16e}, tolerance={tolerance:.3e}"
        );
    }

    #[test]
    fn reciprocal_square_has_the_exact_shore_zero_and_derivative_fixtures() {
        let z = reciprocal_square_jet(Complex64::new(-2.0, 0.0)).unwrap();
        assert_eq!(z.value, Complex64::new(0.0, 0.0));
        close(z.first.re, -6.0, 2e-15);
        close(z.second.re, -2.0, 2e-15);
        close(z.third.re, -28.0 / 9.0, 5e-15);
        assert_eq!(z.first.im, 0.0);
        assert_eq!(z.second.im, 0.0);
        assert_eq!(z.third.im, 0.0);
        for direction in [f64::next_up, f64::next_down] {
            let point = Complex64::new(direction(-2.0), 0.0);
            let nearby = reciprocal_square_jet(point).unwrap();
            close(nearby.value.re / (point.re + 2.0), -6.0, 3e-14);
        }
    }

    #[test]
    fn quartic_field_has_finite_coherent_shore_jets_and_the_requested_peak_gain() {
        let c = Complex64::new(-2.0, 0.0);
        for epsilon in [0.05_f64, 0.25, 0.5, 1.0, 4.0] {
            let jet = quartic_preimage_jet(c, epsilon).unwrap();
            close(jet.log_gain, -epsilon.ln(), 1e-15);
            assert_eq!(jet.gradient, [0.0, 0.0]);
            let expected = -18.0 / epsilon.powi(4);
            close(jet.hessian[0][0], expected, 2e-14 * expected.abs());
            close(jet.hessian[1][1], expected, 2e-14 * expected.abs());
            assert_eq!(jet.hessian[0][1], 0.0);
            close(
                quartic_log_gain_epsilon_derivative(c, epsilon).unwrap(),
                -1.0 / epsilon,
                1e-14,
            );
        }
    }

    #[test]
    fn quartic_jets_match_scalar_differences_on_both_sides_and_at_the_shore() {
        let epsilon = 0.5;
        let step = 1e-5;
        for c in [
            Complex64::new(-2.1, 0.03),
            Complex64::new(-2.0, 0.0),
            Complex64::new(-1.9, -0.02),
            Complex64::new(-10.0, 0.1),
        ] {
            let jet = quartic_preimage_jet(c, epsilon).unwrap();
            let value = |point| quartic_preimage_jet(point, epsilon).unwrap().log_gain;
            for axis in 0..2 {
                let shift = if axis == 0 {
                    Complex64::new(step, 0.0)
                } else {
                    Complex64::new(0.0, step)
                };
                let plus = value(c + shift);
                let minus = value(c - shift);
                close(jet.gradient[axis], (plus - minus) / (2.0 * step), 5e-7);
                close(
                    jet.hessian[axis][axis],
                    (plus - 2.0 * jet.log_gain + minus) / (step * step),
                    1e-4,
                );
            }
            let dx = Complex64::new(step, 0.0);
            let dy = Complex64::new(0.0, step);
            let mixed = (value(c + dx + dy) - value(c + dx - dy) - value(c - dx + dy)
                + value(c - dx - dy))
                / (4.0 * step * step);
            close(jet.hessian[0][1], mixed, 1e-4);
        }
    }

    #[test]
    fn far_exterior_values_match_the_quartic_response_formula_and_attenuation_order() {
        for c in [
            Complex64::new(-10.0, 0.1),
            Complex64::new(-3.0, 0.1),
            Complex64::new(-2.01, 0.0),
        ] {
            let natural = exterior_preimage_jet(c).unwrap();
            let z = reciprocal_square_jet(c).unwrap();
            close(-0.5 * z.value.norm().ln(), natural.log_gain, 3e-14);
            for epsilon in [0.01, 0.5, 4.0] {
                let quartic = quartic_preimage_jet(c, epsilon).unwrap();
                let r = epsilon * natural.log_gain.exp();
                close(
                    quartic.log_gain,
                    natural.log_gain - 0.25 * r.powi(4).ln_1p(),
                    3e-14,
                );
                let quadratic = natural.regularize(epsilon).unwrap();
                assert!(quartic.log_gain <= natural.log_gain + 3e-14);
                assert!(quartic.log_gain <= -epsilon.ln() + 3e-14);
                assert!(quartic.log_gain + 3e-14 >= quadratic.log_gain);
            }
        }
    }

    #[test]
    fn epsilon_partial_matches_scalar_differences_and_relative_rate_bound() {
        for c in [
            Complex64::new(-2.0, 0.0),
            Complex64::new(-1.9, 0.1),
            Complex64::new(-10.0, 0.0),
        ] {
            let epsilon = 0.5;
            let step = 1e-5;
            let derivative = quartic_log_gain_epsilon_derivative(c, epsilon).unwrap();
            let plus = quartic_preimage_jet(c, epsilon + step).unwrap().log_gain;
            let minus = quartic_preimage_jet(c, epsilon - step).unwrap().log_gain;
            close(derivative, (plus - minus) / (2.0 * step), 1e-8);
            assert!(derivative <= 0.0);
            assert!(derivative >= -1.0 / epsilon - 2e-15);
        }
    }

    #[test]
    fn conjugation_and_curvature_agree_with_independent_identities() {
        for c in [
            Complex64::new(-2.0, 0.0),
            Complex64::new(-2.1, 0.1),
            Complex64::new(-1.8, 0.2),
        ] {
            let epsilon: f64 = 0.5;
            let upper = quartic_preimage_jet(c, epsilon).unwrap();
            let lower = quartic_preimage_jet(c.conj(), epsilon).unwrap();
            assert_eq!(upper.log_gain, lower.log_gain);
            assert_eq!(upper.gradient[0], lower.gradient[0]);
            assert_eq!(upper.gradient[1], -lower.gradient[1]);
            assert_eq!(upper.hessian[0][0], lower.hessian[0][0]);
            assert_eq!(upper.hessian[0][1], -lower.hessian[0][1]);
            let z = reciprocal_square_jet(c).unwrap();
            let denominator = z.value.norm_sqr() + epsilon.powi(4);
            let curvature = epsilon.powi(4) * z.first.norm_sqr() / denominator.powf(1.5);
            let from_hessian =
                -(-2.0 * upper.log_gain).exp() * (upper.hessian[0][0] + upper.hessian[1][1]);
            close(from_hessian, curvature, 1e-11);
            assert!(from_hessian > 0.0);
        }
    }

    #[test]
    fn unsupported_domains_and_unrepresentable_jets_are_refused() {
        for c in [
            Complex64::new(0.0, 0.0),
            Complex64::new(f64::NAN, 0.0),
            Complex64::new(-f64::MAX, 0.0),
        ] {
            assert!(quartic_preimage_jet(c, 0.5).is_err());
        }
        for epsilon in [0.0, -0.5, f64::INFINITY, f64::NAN, 1e-200] {
            assert!(quartic_preimage_jet(Complex64::new(-2.0, 0.0), epsilon).is_err());
        }
        let large = quartic_preimage_jet(Complex64::new(-2.0, 0.0), 1e200).unwrap();
        close(large.log_gain, -(1e200_f64).ln(), 1e-12);
        assert_eq!(large.gradient, [0.0, 0.0]);
        assert_eq!(large.hessian, [[0.0; 2]; 2]);
    }
}
