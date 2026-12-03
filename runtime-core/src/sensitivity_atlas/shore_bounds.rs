//! Offline derivative bounds for the smooth quartic operational field.
//!
//! These are bounds on the specified analytic continuation, not fidelity
//! certificates for the maximum Julia response or a signed Shore ruler.
//! Exact outward intervals enclose the holomorphic invariant Z and its first
//! three derivatives on an entire rectangle. Conventional real chain-rule
//! estimates then bound the logarithmic field and its Hessian variation.
//! The executable arithmetic is tested, not formally verified in Lean.

use super::interval::{ComplexInterval, Interval, IntervalError, Rational};
use num_traits::Zero;
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShoreBoundsError {
    InvalidParameterBounds,
    OutsideAnalyticDomain,
    InvalidFloor,
    Arithmetic(IntervalError),
}

impl fmt::Display for ShoreBoundsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameterBounds => write!(f, "invalid parameter rectangle"),
            Self::OutsideAnalyticDomain => write!(f, "rectangle must lie strictly in Re(c)<0"),
            Self::InvalidFloor => write!(f, "quartic floor must be positive"),
            Self::Arithmetic(error) => write!(f, "operational-field enclosure failed: {error}"),
        }
    }
}
impl std::error::Error for ShoreBoundsError {}
impl From<IntervalError> for ShoreBoundsError {
    fn from(value: IntervalError) -> Self {
        Self::Arithmetic(value)
    }
}

/// Enclose Z, Z', Z'', Z''' throughout the input rectangle.
///
/// With p=(1+sqrt(1-4c))/2, q=-p-c and t=q', use Z=4q/t².
/// Its modulus equals |B|^-2 on the original preimage branch. Z itself
/// extends holomorphically across c=-2, where q vanishes. The stable identity
/// q=-(c+2)p/(p+1) avoids subtracting nearly equal order-one quantities.
pub fn enclose_reciprocal_square_jet(
    c: &ComplexInterval,
) -> Result<[ComplexInterval; 4], ShoreBoundsError> {
    if !c.is_valid() {
        return Err(ShoreBoundsError::InvalidParameterBounds);
    }
    if c.re.hi >= Rational::zero() {
        return Err(ShoreBoundsError::OutsideAnalyticDomain);
    }
    let one = ComplexInterval::integer(1);
    let d = one.sub(&c.scale(4)).sqrt_positive()?;
    let p = one.add(&d).div(&ComplexInterval::integer(2))?;
    let q = c
        .add(&ComplexInterval::integer(2))
        .neg()
        .mul(&p)
        .div(&p.add(&one))?;
    let inverse_d = one.div(&d)?;
    let inverse_d_squared = inverse_d.mul(&inverse_d);
    let inverse_d_cubed = inverse_d.mul(&inverse_d_squared);
    let inverse_d_fifth = inverse_d_cubed.mul(&inverse_d_squared);
    let inverse_d_seventh = inverse_d_fifth.mul(&inverse_d_squared);
    let t = inverse_d.sub(&one);
    let u = inverse_d_cubed.scale(2);
    let v = inverse_d_fifth.scale(12);
    let w = inverse_d_seventh.scale(120);
    let inverse_t = one.div(&t)?;
    let inverse_t_squared = inverse_t.mul(&inverse_t);
    let inverse_t_cubed = inverse_t_squared.mul(&inverse_t);
    let inverse_t_fourth = inverse_t_cubed.mul(&inverse_t);
    let inverse_t_fifth = inverse_t_fourth.mul(&inverse_t);
    let u_squared = u.mul(&u);
    let z = q.mul(&inverse_t_squared).scale(4);
    let first = inverse_t
        .scale(4)
        .sub(&q.mul(&u).mul(&inverse_t_cubed).scale(8));
    let second = u
        .mul(&inverse_t_squared)
        .scale(-12)
        .sub(&q.mul(&v).mul(&inverse_t_cubed).scale(8))
        .add(&q.mul(&u_squared).mul(&inverse_t_fourth).scale(24));
    let third = v
        .mul(&inverse_t_squared)
        .scale(-20)
        .add(&u_squared.mul(&inverse_t_cubed).scale(48))
        .sub(&q.mul(&w).mul(&inverse_t_cubed).scale(8))
        .add(&q.mul(&u).mul(&v).mul(&inverse_t_fourth).scale(72))
        .sub(&q.mul(&u_squared).mul(&u).mul(&inverse_t_fifth).scale(96));
    Ok([z, first, second, third])
}

/// Uniform real-calculus bounds for h=-1/4 log(|Z|²+epsilon⁴).
///
/// Norms are Euclidean vector norms and their induced multilinear operator
/// norms. On the convex input rectangle, `hessian_lipschitz_upper` bounds
/// ||Hh(x)-Hh(y)|| / ||x-y||, since it bounds the actual third derivative.
/// The metric is G=exp(2h) I; its two eigenvalues share the returned interval.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuarticFieldBounds {
    pub invariant_derivative_abs_upper: [Rational; 4],
    pub metric_coefficient: Interval,
    pub gradient_norm_upper: Rational,
    pub hessian_norm_upper: Rational,
    pub hessian_lipschitz_upper: Rational,
    pub curvature_upper: Rational,
}

/// Bound the smooth operational field over an entire parameter rectangle.
///
/// For f(w)=-1/4 log(|w|²+epsilon⁴),
/// ||Df||<=1/(4epsilon²), ||D²f||<=1/(2epsilon⁴),
/// ||D³f||<=2/epsilon⁶. Applying the real chain rule to f composed with
/// holomorphic Z gives the bounds below. Positive epsilon does not assert
/// any extension of the natural Julia supremum through the Shore.
pub fn quartic_field_bounds(
    c: &ComplexInterval,
    epsilon: &Rational,
) -> Result<QuarticFieldBounds, ShoreBoundsError> {
    if epsilon <= &Rational::zero() {
        return Err(ShoreBoundsError::InvalidFloor);
    }
    let jet = enclose_reciprocal_square_jet(c)?;
    let magnitudes = [
        jet[0].magnitude()?,
        jet[1].magnitude()?,
        jet[2].magnitude()?,
        jet[3].magnitude()?,
    ];
    let derivative_caps = magnitudes.map(|value| value.hi);
    let m1 = Interval::point(derivative_caps[1].clone());
    let m2 = Interval::point(derivative_caps[2].clone());
    let m3 = Interval::point(derivative_caps[3].clone());
    let epsilon_squared = Interval::point(epsilon.clone()).square();
    let epsilon_fourth = epsilon_squared.square();
    let epsilon_sixth = epsilon_fourth.mul(&epsilon_squared);
    let denominator = jet[0].norm_squared().add(&epsilon_fourth);
    let metric_coefficient = Interval::integer(1).div(&denominator.sqrt()?)?;
    let gradient = m1.div(&epsilon_squared.scale(4))?;
    let hessian = m1
        .square()
        .div(&epsilon_fourth.scale(2))?
        .add(&m2.div(&epsilon_squared.scale(4))?);
    let third = m1
        .square()
        .mul(&m1)
        .scale(2)
        .div(&epsilon_sixth)?
        .add(&m1.mul(&m2).scale(3).div(&epsilon_fourth.scale(2))?)
        .add(&m3.div(&epsilon_squared.scale(4))?);
    // K=epsilon⁴ |Z'|² / (|Z|²+epsilon⁴)^(3/2) >= 0.
    let curvature = m1.square().div(&epsilon_squared)?;
    Ok(QuarticFieldBounds {
        invariant_derivative_abs_upper: derivative_caps,
        metric_coefficient,
        gradient_norm_upper: gradient.hi,
        hessian_norm_upper: hessian.hi,
        hessian_lipschitz_upper: third.hi,
        curvature_upper: curvature.hi,
    })
}

#[cfg(test)]
mod tests {
    use super::super::shore_field::{quartic_preimage_jet, reciprocal_square_jet};
    use super::*;
    use num_complex::Complex64;
    use num_traits::ToPrimitive;

    fn rational(n: i64, d: i64) -> Rational {
        Rational::new(n.into(), d.into())
    }

    fn crossing_box() -> ComplexInterval {
        ComplexInterval::new(
            Interval::new(rational(-17, 8), rational(-15, 8)).unwrap(),
            Interval::new(rational(-1, 8), rational(1, 8)).unwrap(),
        )
    }

    fn contains_with_rounding_slack(upper: &Rational, measured: f64) {
        let limit = upper.to_f64().unwrap();
        assert!(
            measured <= limit + 1e-12 * limit.max(1.0),
            "measured {measured} exceeds mathematical upper {limit}"
        );
    }

    #[test]
    fn exact_shore_invariant_derivatives_are_enclosed() {
        let jet = enclose_reciprocal_square_jet(&ComplexInterval::integer(-2)).unwrap();
        let expected = [
            rational(0, 1),
            rational(-6, 1),
            rational(-2, 1),
            rational(-28, 9),
        ];
        for (value, expected) in jet.iter().zip(expected) {
            assert!(value.re.contains(&expected));
            assert!(value.im.contains(&Rational::zero()));
        }
        assert_eq!(jet[0], ComplexInterval::integer(0));
    }

    #[test]
    fn crossing_rectangle_has_positive_metric_and_finite_differential_bounds() {
        let bounds = quartic_field_bounds(&crossing_box(), &rational(1, 4)).unwrap();
        assert!(bounds.metric_coefficient.lo > Rational::zero());
        assert_eq!(bounds.metric_coefficient.hi, rational(16, 1));
        assert!(bounds.hessian_norm_upper >= rational(4608, 1));
        assert!(bounds.curvature_upper >= rational(576, 1));
        for x in [-2.125, -2.03125, -2.0, -1.96875, -1.875] {
            for y in [-0.125, 0.0, 0.125] {
                let c = Complex64::new(x, y);
                let invariant = reciprocal_square_jet(c).unwrap();
                for (value, upper) in [
                    invariant.value,
                    invariant.first,
                    invariant.second,
                    invariant.third,
                ]
                .iter()
                .zip(&bounds.invariant_derivative_abs_upper)
                {
                    contains_with_rounding_slack(upper, value.norm());
                }
                let jet = quartic_preimage_jet(c, 0.25).unwrap();
                let gain_squared = (2.0 * jet.log_gain).exp();
                assert!(gain_squared >= bounds.metric_coefficient.lo.to_f64().unwrap() - 1e-12);
                contains_with_rounding_slack(&bounds.metric_coefficient.hi, gain_squared);
                contains_with_rounding_slack(
                    &bounds.gradient_norm_upper,
                    jet.gradient[0].hypot(jet.gradient[1]),
                );
                let half_trace = (jet.hessian[0][0] + jet.hessian[1][1]) * 0.5;
                let radius =
                    ((jet.hessian[0][0] - jet.hessian[1][1]) * 0.5).hypot(jet.hessian[0][1]);
                let operator_norm = (half_trace + radius).abs().max((half_trace - radius).abs());
                contains_with_rounding_slack(&bounds.hessian_norm_upper, operator_norm);
                let curvature = -(jet.hessian[0][0] + jet.hessian[1][1]) / gain_squared;
                assert!(curvature >= -1e-12);
                contains_with_rounding_slack(&bounds.curvature_upper, curvature);
            }
        }
    }

    #[test]
    fn larger_floor_reduces_operational_derivative_caps() {
        let small = quartic_field_bounds(&crossing_box(), &rational(1, 8)).unwrap();
        let large = quartic_field_bounds(&crossing_box(), &rational(1, 4)).unwrap();
        assert!(large.gradient_norm_upper < small.gradient_norm_upper);
        assert!(large.hessian_norm_upper < small.hessian_norm_upper);
        assert!(large.hessian_lipschitz_upper < small.hessian_lipschitz_upper);
        assert!(large.curvature_upper < small.curvature_upper);
    }

    #[test]
    fn invalid_domain_or_floor_cannot_produce_bounds() {
        assert_eq!(
            quartic_field_bounds(&crossing_box(), &Rational::zero()),
            Err(ShoreBoundsError::InvalidFloor)
        );
        assert_eq!(
            quartic_field_bounds(&crossing_box(), &rational(-1, 4)),
            Err(ShoreBoundsError::InvalidFloor)
        );
        let touches_zero = ComplexInterval::new(
            Interval::new(rational(-1, 1), rational(0, 1)).unwrap(),
            Interval::integer(0),
        );
        assert_eq!(
            enclose_reciprocal_square_jet(&touches_zero),
            Err(ShoreBoundsError::OutsideAnalyticDomain)
        );
        let reversed = ComplexInterval::new(
            Interval {
                lo: rational(-1, 1),
                hi: rational(-2, 1),
            },
            Interval::integer(0),
        );
        assert_eq!(
            enclose_reciprocal_square_jet(&reversed),
            Err(ShoreBoundsError::InvalidParameterBounds)
        );
    }
}
