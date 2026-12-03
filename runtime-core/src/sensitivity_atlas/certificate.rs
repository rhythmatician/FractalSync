//! Offline whole-address upper bounds for the exterior response residual.
//!
//! These bounds rely on the conventional common-disk contraction argument in
//! the accompanying research note. The executable interval arithmetic is not
//! machine-verified. `Certified` certifies values relative to the analytic
//! factor; it neither certifies natural-field derivatives nor removes maximizer
//! switches. Runtime evaluation must remain separate from this search.

use super::interval::{ComplexInterval, Interval, IntervalError, Rational};
use num_traits::{One, Zero};
use std::{cmp::Ordering, collections::BinaryHeap, fmt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SearchBudget {
    pub max_prefixes: usize,
    pub max_depth: usize,
}

impl Default for SearchBudget {
    fn default() -> Self {
        Self {
            max_prefixes: 4_000,
            max_depth: 16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Termination {
    Certified,
    BaselineExceedsTolerance,
    NodeBudget,
    DepthBudget,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CertificateError {
    InvalidParameterBounds,
    InvalidTarget,
    InvalidBudget,
    OutsideCommonMotionDomain,
    FactorEnclosureContainsZero,
    Arithmetic(IntervalError),
}

impl fmt::Display for CertificateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameterBounds => write!(f, "invalid parameter rectangle"),
            Self::InvalidTarget => write!(f, "residual upper target must be at least one"),
            Self::InvalidBudget => write!(f, "certificate search budgets must be positive"),
            Self::OutsideCommonMotionDomain => write!(
                f,
                "rectangle lacks the strict common left-exterior contraction guard"
            ),
            Self::FactorEnclosureContainsZero => write!(
                f,
                "reference response enclosure contains zero; refine the parameter box"
            ),
            Self::Arithmetic(error) => write!(f, "interval enclosure failed: {error}"),
        }
    }
}
impl std::error::Error for CertificateError {}
impl From<IntervalError> for CertificateError {
    fn from(value: IntervalError) -> Self {
        Self::Arithmetic(value)
    }
}

/// Strict sufficient conditions for a common holomorphic motion neighborhood.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainBounds {
    pub radius: Rational,
    pub contraction_upper: Rational,
    pub response_upper: Rational,
}

/// Guard the entire parameter rectangle, not only its four corners or edges.
///
/// `R` bounds every bounded orbit; `|z|^2 >= C_min - R > 1/4`
/// gives uniform inverse contraction. `-max Re(c) > R` fixes the same principal
/// square-root sheet over the whole disk and a neighborhood of the rectangle.
pub fn validate_domain(c: &ComplexInterval) -> Result<DomainBounds, CertificateError> {
    if !c.is_valid() {
        return Err(CertificateError::InvalidParameterBounds);
    }
    let magnitude = c.magnitude()?;
    let r = Interval::integer(1)
        .add(&Interval::integer(1).add(&magnitude.scale(4)).sqrt()?)
        .div(&Interval::integer(2))?;
    let radius = r.hi;
    let gap = &magnitude.lo - &radius;
    let quarter = Rational::new(1.into(), 4.into());
    if -&c.re.hi <= radius || gap <= quarter {
        return Err(CertificateError::OutsideCommonMotionDomain);
    }
    let a = Interval::point(gap).sqrt()?;
    let q = Interval::integer(1).div(&a.scale(2))?;
    if q.hi >= Rational::one() {
        return Err(CertificateError::OutsideCommonMotionDomain);
    }
    let response = q.div(&Interval::integer(1).sub(&q))?;
    Ok(DomainBounds {
        radius,
        contraction_upper: q.hi,
        response_upper: response.hi,
    })
}

/// Uniform bounds valid for every parameter in the requested rectangle.
///
/// `lower <= k(c)/|B(c)| <= upper`, where B=A' and
/// A=sqrt(-p-c), p=(1+sqrt(1-4c))/2. Exact endpoints are preserved. A small
/// upper/lower gap alone does not certify the analytic-only approximation:
/// acceptance always requires `upper <= requested_upper`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Certificate {
    pub lower: Rational,
    pub upper: Rational,
    pub evaluated_prefixes: usize,
    pub max_depth: usize,
    pub active_prefixes: usize,
    pub termination: Termination,
    pub witness_word: Vec<i8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Prefix {
    upper: Rational,
    word: Vec<i8>,
}
impl Ord for Prefix {
    fn cmp(&self, other: &Self) -> Ordering {
        self.upper
            .cmp(&other.upper)
            .then_with(|| self.word.cmp(&other.word))
    }
}
impl PartialOrd for Prefix {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct ExteriorEnclosure {
    c: ComplexInterval,
    domain: DomainBounds,
    p: ComplexInterval,
    inverse_factor: ComplexInterval,
    seed_response: ComplexInterval,
    normalized_upper: Rational,
}

impl ExteriorEnclosure {
    fn new(c: &ComplexInterval) -> Result<Self, CertificateError> {
        let domain = validate_domain(c)?;
        let one = ComplexInterval::integer(1);
        let two = ComplexInterval::integer(2);
        let p = one.add(&one.sub(&c.scale(4)).sqrt_positive()?).div(&two)?;
        let vp = one.div(&one.sub(&p.scale(2)))?;
        let a = p.neg().sub(c).sqrt_positive()?;
        let factor = vp.neg().sub(&one).div(&a.scale(2))?;
        if factor.norm_squared().lo <= Rational::zero() {
            return Err(CertificateError::FactorEnclosureContainsZero);
        }
        let inverse_factor = one.div(&factor)?;
        let normalized_upper = Interval::point(domain.response_upper.clone())
            .mul(&inverse_factor.magnitude()?)
            .hi;
        let seed_response = vp.div(&factor)?;
        Ok(Self {
            c: c.clone(),
            domain,
            p,
            inverse_factor,
            seed_response,
            normalized_upper,
        })
    }

    fn propagate(
        &self,
        word: &[i8],
        mut z: ComplexInterval,
        mut response: ComplexInterval,
    ) -> Result<Interval, CertificateError> {
        for sign in word.iter().rev() {
            z = z.sub(&self.c).sqrt_positive()?.scale(i64::from(*sign));
            // All actual states are in the invariant disk. Intersecting its
            // bounding square prevents harmless box wrapping from erasing the
            // right-half-plane condition on a later inverse step.
            z = z.intersect_square(&self.domain.radius)?;
            response = response
                .sub(&self.inverse_factor)
                .div(&z.scale(2))?
                .intersect_square(&self.normalized_upper)?;
        }
        Ok(response.magnitude()?)
    }

    fn prefix(&self, word: &[i8]) -> Result<(Rational, Rational), CertificateError> {
        let candidate = self.propagate(word, self.p.clone(), self.seed_response.clone())?;
        let tail_side = Interval::symmetric(self.domain.radius.clone())?;
        let response_side = Interval::symmetric(self.normalized_upper.clone())?;
        let bound = self.propagate(
            word,
            ComplexInterval::new(tail_side.clone(), tail_side),
            ComplexInterval::new(response_side.clone(), response_side),
        )?;
        Ok((candidate.lo, bound.hi.min(self.normalized_upper.clone())))
    }
}

/// Bound every inverse address with an adaptively refined complete prefix cover.
///
/// The outer sign changes both a point and its response by -1 and therefore
/// leaves the response magnitude unchanged. Starting with the `+` prefix covers
/// all magnitudes. Appending each possible tail sign preserves coverage; a prefix
/// is pruned only when its uniform upper bound cannot exceed a genuine uniform
/// lower witness. Budget exhaustion retains the unresolved upper bound.
pub fn certify(
    c: &ComplexInterval,
    requested_upper: &Rational,
    budget: SearchBudget,
) -> Result<Certificate, CertificateError> {
    if requested_upper < &Rational::one() {
        return Err(CertificateError::InvalidTarget);
    }
    if budget.max_prefixes == 0 || budget.max_depth == 0 {
        return Err(CertificateError::InvalidBudget);
    }
    let enclosure = ExteriorEnclosure::new(c)?;
    let (candidate_lower, upper) = enclosure.prefix(&[1])?;
    // The reference point itself is a genuine Julia point for every parameter.
    let mut witness_word = if candidate_lower > Rational::one() {
        vec![1]
    } else {
        vec![1, -1]
    };
    let mut lower = candidate_lower.max(Rational::one());
    let mut heap = BinaryHeap::from([Prefix {
        upper,
        word: vec![1],
    }]);
    let mut evaluated_prefixes = 1;
    let mut max_depth = 1;
    let termination;
    loop {
        let upper = heap
            .peek()
            .map_or_else(|| lower.clone(), |p| p.upper.clone().max(lower.clone()));
        if upper <= *requested_upper {
            termination = Termination::Certified;
            break;
        }
        if lower > *requested_upper {
            termination = Termination::BaselineExceedsTolerance;
            break;
        }
        if budget.max_prefixes.saturating_sub(evaluated_prefixes) < 2 {
            termination = Termination::NodeBudget;
            break;
        }
        let Some(prefix) = heap.peek() else {
            // The preceding upper/lower checks cover an empty heap.
            termination = Termination::BaselineExceedsTolerance;
            break;
        };
        if prefix.word.len() >= budget.max_depth {
            termination = Termination::DepthBudget;
            break;
        }
        // The heap was just inspected, and no intervening operation mutates it.
        let Some(prefix) = heap.pop() else { continue };
        for sign in [1, -1] {
            let mut word = prefix.word.clone();
            word.push(sign);
            let (candidate, upper) = enclosure.prefix(&word)?;
            evaluated_prefixes += 1;
            max_depth = max_depth.max(word.len());
            if candidate > lower {
                lower = candidate;
                witness_word = word.clone();
            }
            if upper > lower {
                heap.push(Prefix { upper, word });
            }
        }
    }
    let upper = heap
        .peek()
        .map_or_else(|| lower.clone(), |p| p.upper.clone().max(lower.clone()));
    Ok(Certificate {
        lower,
        upper,
        evaluated_prefixes,
        max_depth,
        active_prefixes: heap.len(),
        termination,
        witness_word,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ratio(n: i64, d: i64) -> Rational {
        Rational::new(n.into(), d.into())
    }
    fn point(x: i64, y: i64) -> ComplexInterval {
        ComplexInterval::new(Interval::integer(x), Interval::integer(y))
    }

    #[test]
    fn minus_ten_factor_has_a_complete_one_ppm_upper_certificate() {
        let target = ratio(1_000_001, 1_000_000);
        let cert = certify(&point(-10, 0), &target, SearchBudget::default()).unwrap();
        assert_eq!(cert.termination, Termination::Certified);
        assert!(cert.lower >= Rational::one());
        assert!(cert.upper <= target);
        assert!(cert.evaluated_prefixes < 100);
    }

    #[test]
    fn rectangular_bound_covers_an_entire_small_parameter_tile() {
        let c = ComplexInterval::new(
            Interval::new(ratio(-100001, 10000), ratio(-99999, 10000)).unwrap(),
            Interval::new(ratio(-1, 10000), ratio(1, 10000)).unwrap(),
        );
        let target = ratio(10002, 10000);
        let cert = certify(&c, &target, SearchBudget::default()).unwrap();
        assert_eq!(cert.termination, Termination::Certified);
        assert!(cert.upper <= target);
        // A tighter requested value tolerance must not be inferred from the
        // successful 200 ppm enclosure or from a finite parameter sample.
        let tighter = ratio(10001, 10000);
        let refused = certify(
            &c,
            &tighter,
            SearchBudget {
                max_prefixes: 4_000,
                max_depth: 12,
            },
        )
        .unwrap();
        assert_eq!(refused.termination, Termination::DepthBudget);
        assert_eq!(refused.max_depth, 12);
        assert!(refused.upper > tighter);
    }

    #[test]
    fn conjugate_parameters_have_identical_response_magnitude_certificates() {
        let target = ratio(1_000_001, 1_000_000);
        let upper = certify(&point(-10, 1), &target, SearchBudget::default()).unwrap();
        let lower = certify(&point(-10, -1), &target, SearchBudget::default()).unwrap();
        assert_eq!(upper, lower);
        assert_eq!(upper.termination, Termination::Certified);
    }

    #[test]
    fn genuine_competitor_prevents_false_analytic_baseline_acceptance() {
        let target = ratio(1001, 1000);
        let cert = certify(&point(-5, 5), &target, SearchBudget::default()).unwrap();
        assert_eq!(cert.termination, Termination::BaselineExceedsTolerance);
        assert!(cert.lower > target);
        assert!(cert.upper >= cert.lower);
    }

    #[test]
    fn unsupported_domains_and_invalid_requests_are_errors() {
        let target = ratio(1001, 1000);
        assert_eq!(
            certify(&point(-2, 0), &target, SearchBudget::default()),
            Err(CertificateError::OutsideCommonMotionDomain)
        );
        assert_eq!(
            certify(&point(-10, 0), &ratio(9, 10), SearchBudget::default()),
            Err(CertificateError::InvalidTarget)
        );
        assert_eq!(
            certify(
                &point(-10, 0),
                &target,
                SearchBudget {
                    max_prefixes: 0,
                    max_depth: 1
                }
            ),
            Err(CertificateError::InvalidBudget)
        );
    }

    #[test]
    fn budget_exhaustion_preserves_the_unresolved_prefix_upper_bound() {
        let target = ratio(1_000_001, 1_000_000);
        for (budget, expected) in [
            (
                SearchBudget {
                    max_prefixes: 1,
                    max_depth: 32,
                },
                Termination::NodeBudget,
            ),
            (
                SearchBudget {
                    max_prefixes: 100,
                    max_depth: 1,
                },
                Termination::DepthBudget,
            ),
        ] {
            let cert = certify(&point(-10, 0), &target, budget).unwrap();
            assert_eq!(cert.termination, expected);
            assert!(cert.upper > target);
            assert!(cert.upper >= cert.lower);
            assert!(cert.active_prefixes > 0);
        }
    }
}
