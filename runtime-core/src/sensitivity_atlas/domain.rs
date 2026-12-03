//! Whole-tile holomorphic-motion guards, separate from interval tail supports.
//!
//! A varying invariant disk proves a common analytic address family over a
//! parameter tile. It does not justify propagating one Cartesian tail box over
//! that entire tile. Prefix enclosures retain their stronger common-disk guard.

use super::certificate::{validate_domain, CertificateError};
use super::interval::{ComplexInterval, Interval, Rational};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionDomainGuard {
    /// Original sufficient condition: one invariant disk for the whole box.
    #[default]
    CommonDisk,
    /// One consistent address alphabet with parameter-dependent invariant disks.
    PointwiseDisks,
}

/// Check the analytic premise used by the boundary maximum principle.
///
/// Put x=-Re(c), C=|c|, R(C)=(1+sqrt(1+4C))/2. For x>2,
/// x>R(C) iff x^3(x-2)>Im(c)^2. The latter has a monotone left side,
/// so endpoint bounds prove the principal inverse-root sheet for the full box.
/// C-R(C) is increasing; checking it at C_min gives a uniform contraction
/// q<1 on the varying disks. Finite inverse compositions are holomorphic on
/// the same strict parameter neighborhood and successive differences are
/// bounded by 2 R_max q^n. Their limits therefore define one holomorphic motion.
pub fn validate_motion_domain(
    c: &ComplexInterval,
    guard: MotionDomainGuard,
) -> Result<(), CertificateError> {
    if guard == MotionDomainGuard::CommonDisk {
        return validate_domain(c).map(|_| ());
    }
    if !c.is_valid() {
        return Err(CertificateError::InvalidParameterBounds);
    }
    let two = Rational::from_integer(2.into());
    let x_min = -&c.re.hi;
    if x_min <= two {
        return Err(CertificateError::OutsideCommonMotionDomain);
    }
    let y_max = c.im.abs().hi;
    if &x_min * &x_min * &x_min * (&x_min - &two) <= &y_max * &y_max {
        return Err(CertificateError::OutsideCommonMotionDomain);
    }
    let c_min = c.magnitude()?.lo;
    let radius_at_min = Interval::integer(1)
        .add(
            &Interval::integer(1)
                .add(&Interval::point(c_min.clone()).scale(4))
                .sqrt()?,
        )
        .div(&Interval::integer(2))?;
    if c_min - radius_at_min.hi <= Rational::new(1.into(), 4.into()) {
        return Err(CertificateError::OutsideCommonMotionDomain);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn integer(value: i64) -> Rational {
        Rational::from_integer(value.into())
    }

    fn rectangle(x0: i64, x1: i64, y0: Rational, y1: Rational) -> ComplexInterval {
        ComplexInterval::new(
            Interval::new(integer(x0), integer(x1)).unwrap(),
            Interval::new(y0, y1).unwrap(),
        )
    }

    #[test]
    fn whole_corridor_has_a_common_motion_without_a_single_tail_disk() {
        let q = Rational::new(1.into(), 4.into());
        let c = rectangle(-12, -3, -&q, q);
        assert!(validate_motion_domain(&c, MotionDomainGuard::PointwiseDisks).is_ok());
        assert!(validate_motion_domain(&c, MotionDomainGuard::CommonDisk).is_err());
        // The arithmetic certifier must still reject that same whole tail box.
        assert!(validate_domain(&c).is_err());
    }

    #[test]
    fn strict_branch_and_contraction_conditions_are_independent() {
        let branch_ok = rectangle(-4, -3, integer(-5), integer(5));
        let branch_bad = rectangle(-4, -3, integer(-6), integer(6));
        assert!(validate_motion_domain(&branch_ok, MotionDomainGuard::PointwiseDisks).is_ok());
        assert!(validate_motion_domain(&branch_bad, MotionDomainGuard::PointwiseDisks).is_err());
        let near_shore = ComplexInterval::new(
            Interval::point(Rational::new((-9).into(), 4.into())),
            Interval::integer(0),
        );
        assert!(validate_motion_domain(&near_shore, MotionDomainGuard::PointwiseDisks).is_err());
        let boundary = rectangle(-3, -2, integer(0), integer(0));
        assert!(validate_motion_domain(&boundary, MotionDomainGuard::PointwiseDisks).is_err());
    }

    #[test]
    fn exact_root_sheet_equality_is_refused_and_modulus_lower_bound_is_used() {
        let equality = ComplexInterval::new(
            Interval::point(Rational::new((-9).into(), 4.into())),
            Interval::point(Rational::new(27.into(), 16.into())),
        );
        assert!(validate_motion_domain(&equality, MotionDomainGuard::PointwiseDisks).is_err());
        let off_axis = ComplexInterval::new(
            Interval::new(
                Rational::new((-226).into(), 100.into()),
                Rational::new((-9).into(), 4.into()),
            )
            .unwrap(),
            Interval::new(
                Rational::new(99.into(), 100.into()),
                Rational::new(101.into(), 100.into()),
            )
            .unwrap(),
        );
        assert!(validate_motion_domain(&off_axis, MotionDomainGuard::PointwiseDisks).is_ok());
    }
}
