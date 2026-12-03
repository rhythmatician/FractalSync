//! Conservative floating-point coordinate membership for runtime tile lookup.
//!
//! The multiplier square root is only an initial estimate. An outward-rounded
//! forward residual encloses the exact inverse coordinate, so a query near a
//! tile boundary must consider every intersected tile. This is an arithmetic
//! construction under ordinary IEEE round-to-nearest assumptions, not a
//! mechanically verified floating-point proof.

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateChart {
    Cartesian,
    /// The marked coordinate `m = 1 - sqrt(1-4c)` on `Re(c) < 0`.
    Multiplier,
}

fn next_up(x: f64) -> Result<f64, &'static str> {
    if !x.is_finite() {
        return Err("nonfinite coordinate enclosure arithmetic");
    }
    let next = if x == 0.0 {
        f64::from_bits(1)
    } else if x > 0.0 {
        f64::from_bits(x.to_bits() + 1)
    } else {
        f64::from_bits(x.to_bits() - 1)
    };
    if next.is_finite() {
        Ok(next)
    } else {
        Err("coordinate enclosure overflow")
    }
}

fn next_down(x: f64) -> Result<f64, &'static str> {
    Ok(-next_up(-x)?)
}

#[derive(Clone, Copy)]
struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    fn point(value: f64) -> Self {
        Self {
            lo: value,
            hi: value,
        }
    }

    fn add(self, other: Self) -> Result<Self, &'static str> {
        Ok(Self {
            lo: next_down(self.lo + other.lo)?,
            hi: next_up(self.hi + other.hi)?,
        })
    }

    fn sub(self, other: Self) -> Result<Self, &'static str> {
        Ok(Self {
            lo: next_down(self.lo - other.hi)?,
            hi: next_up(self.hi - other.lo)?,
        })
    }

    fn mul(self, other: Self) -> Result<Self, &'static str> {
        let products = [
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        ];
        if products.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite coordinate enclosure product");
        }
        Ok(Self {
            lo: next_down(products.iter().copied().fold(f64::INFINITY, f64::min))?,
            hi: next_up(products.iter().copied().fold(f64::NEG_INFINITY, f64::max))?,
        })
    }

    fn magnitude_upper(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }
}

/// Enclose the exact chart coordinates of the represented input parameter.
///
/// Returns `[[real_lower, real_upper], [imaginary_lower, imaginary_upper]]`.
/// Cartesian coordinates are exact points. In the multiplier chart, put
/// `P(m)=m(2-m)/4` and let `q` be the computed inverse estimate. Because
/// `Re(c)<0`, the exact principal root of `1-4c` has real part greater than
/// one, and hence the exact `m` has negative real part. Therefore
///
/// `|m-q| = 4|P(q)-c|/|2-m-q| <= 4|P(q)-c|/(2-Re(q))`.
///
/// The polynomial residual is enclosed with outward basic arithmetic; its
/// componentwise L1 norm bounds its modulus without another square root.
/// Every lower/upper endpoint is rounded outward. The proof does not require
/// a particular error bound for the initial complex square-root estimate.
pub fn coordinate_box(c: Complex64, chart: CoordinateChart) -> Result<[[f64; 2]; 2], &'static str> {
    if !c.re.is_finite() || !c.im.is_finite() {
        return Err("nonfinite parameter coordinate");
    }
    if chart == CoordinateChart::Cartesian {
        return Ok([[c.re, c.re], [c.im, c.im]]);
    }
    if c.re >= 0.0 {
        return Err("parameter is outside the marked multiplier chart");
    }
    let q = Complex64::new(1.0, 0.0) - (Complex64::new(1.0, 0.0) - 4.0 * c).sqrt();
    if !q.re.is_finite() || !q.im.is_finite() || q.re >= 1.0 {
        return Err("marked multiplier estimate is unavailable");
    }

    let re = Interval::point(q.re);
    let im = Interval::point(q.im);
    let two = Interval::point(2.0);
    let quarter = Interval::point(0.25);
    let residual_re = re
        .mul(two.sub(re)?)?
        .add(im.mul(im)?)?
        .mul(quarter)?
        .sub(Interval::point(c.re))?;
    let residual_im = im
        .mul(two.sub(two.mul(re)?)?)?
        .mul(quarter)?
        .sub(Interval::point(c.im))?;
    let residual_l1 = next_up(residual_re.magnitude_upper() + residual_im.magnitude_upper())?;
    let denominator = next_down(2.0 - q.re)?;
    if denominator <= 0.0 {
        return Err("multiplier residual denominator is unavailable");
    }
    let radius = next_up(next_up(4.0 * residual_l1)? / denominator)?;
    Ok([
        [next_down(q.re - radius)?, next_up(q.re + radius)?],
        [next_down(q.im - radius)?, next_up(q.im + radius)?],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_float_directions_include_zero_and_binade_boundaries() {
        assert_eq!(next_up(0.0).unwrap(), f64::from_bits(1));
        assert_eq!(next_up(-0.0).unwrap(), f64::from_bits(1));
        assert_eq!(next_down(0.0).unwrap(), -f64::from_bits(1));
        assert_eq!(next_down(f64::from_bits(1)).unwrap(), 0.0);
        for value in [-10.0, -1.0, -0.5, 0.5, 1.0, 10.0] {
            assert!(next_down(value).unwrap() < value);
            assert!(next_up(value).unwrap() > value);
        }
        assert!(next_up(f64::MAX).is_err());
        assert!(next_down(-f64::MAX).is_err());
    }

    #[test]
    fn cartesian_membership_is_the_exact_input_point() {
        let c = Complex64::new(-10.0, 0.25);
        assert_eq!(
            coordinate_box(c, CoordinateChart::Cartesian).unwrap(),
            [[-10.0, -10.0], [0.25, 0.25]]
        );
    }

    #[test]
    fn marked_multiplier_encloses_exact_dyadic_roundtrips() {
        // These small dyadic inputs and their quadratic images are exactly
        // representable. Re(m)<0 identifies the requested inverse branch,
        // giving an oracle independent of the numerical square root.
        for real in [-8.0, -5.5, -2.0, -0.5, -0.125] {
            for imaginary in [-1.0, -0.25, 0.0, 0.25, 1.0] {
                let m = Complex64::new(real, imaginary);
                let c = m * (Complex64::new(2.0, 0.0) - m) * 0.25;
                if c.re >= 0.0 {
                    continue;
                }
                let bounds = coordinate_box(c, CoordinateChart::Multiplier).unwrap();
                assert!(bounds[0][0] <= m.re && m.re <= bounds[0][1]);
                assert!(bounds[1][0] <= m.im && m.im <= bounds[1][1]);
                assert!(bounds[0][1] - bounds[0][0] < 1e-12);
                assert!(bounds[1][1] - bounds[1][0] < 1e-12);
            }
        }
    }

    #[test]
    fn multiplier_membership_is_conjugation_symmetric() {
        let upper =
            coordinate_box(Complex64::new(-10.0, 1.0), CoordinateChart::Multiplier).unwrap();
        let lower =
            coordinate_box(Complex64::new(-10.0, -1.0), CoordinateChart::Multiplier).unwrap();
        assert_eq!(upper[0], lower[0]);
        assert_eq!(upper[1][0], -lower[1][1]);
        assert_eq!(upper[1][1], -lower[1][0]);
    }

    #[test]
    fn multiplier_membership_refuses_unsupported_and_overflowed_inputs() {
        for c in [
            Complex64::new(0.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(-f64::MAX, 0.0),
            Complex64::new(f64::NAN, 0.0),
            Complex64::new(-10.0, f64::INFINITY),
        ] {
            assert!(coordinate_box(c, CoordinateChart::Multiplier).is_err());
        }
    }
}
