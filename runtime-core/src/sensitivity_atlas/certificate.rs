//! Offline whole-address upper bounds for the exterior response residual.
//!
//! The original modes use common-disk Euclidean contraction. CauchyBox instead
//! uses strict disk trapping, Schwarz-Pick contraction and a parameter collar.
//! These are conventional arguments; the executable interval arithmetic is not
//! machine-verified. `Certified` certifies values relative to the analytic
//! factor; it neither certifies natural-field derivatives nor removes maximizer
//! switches. Runtime evaluation must remain separate from this search.

use super::interval::{ComplexInterval, Interval, IntervalError, Rational};
use num_traits::{One, Zero};
use serde::{Deserialize, Serialize};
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

/// Construction method is persisted by the atlas, so replay can reproduce
/// either the original direct boxes or the stronger centered Taylor bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnclosureMethod {
    #[default]
    Box,
    CenteredTaylor,
    /// Direct prefix enclosures supported by a trapping-disk holomorphic
    /// neighborhood and Cauchy response bounds, including near c=-2.
    CauchyBox,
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
    OutsideTrappingMotionDomain,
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
            Self::OutsideTrappingMotionDomain => write!(
                f,
                "rectangle lacks a strict trapping-disk parameter neighborhood"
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

/// Bounds supplied by a common trapping disk and an explicit parameter collar.
/// These do not assume Euclidean one-step inverse contraction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CauchyDomainBounds {
    pub radius: Rational,
    pub expanded_radius: Rational,
    pub parameter_radius: Rational,
    pub response_upper: Rational,
}

fn escape_radius_upper(c: &ComplexInterval) -> Result<Rational, CertificateError> {
    Ok(Interval::integer(1)
        .add(&Interval::integer(1).add(&c.magnitude()?.scale(4)).sqrt()?)
        .div(&Interval::integer(2))?
        .hi)
}

/// Establish a common analytic address family on an expanded parameter box.
///
/// If R(C_max)<R_work<-max Re(c), both principal inverse branches send
/// D(R_work) into D(sqrt(C_max+R_work)) strictly inside it. Schwarz-Pick and
/// disk inclusion give hyperbolic contraction at most
/// sqrt(C_max+R_work)/R_work<1, even if Euclidean 1/(2a) exceeds one.
/// The first images lie in a compact subdisk of finite hyperbolic diameter,
/// so further contractions give uniform address limits. Disjoint inverse
/// images and shrinking cylinders make the bounded-orbit set a Cantor set,
/// hence equal to the Julia set. Every address limit is holomorphic on the
/// expanded box and is bounded by
/// its escape radius. Cauchy's formula on a radius-eta disk around every point
/// of the original box therefore gives |dH/dc| <= R_expanded/eta.
/// The collar also contains the vertical hull down to the real axis, so the
/// same cap bounds the segment used for the initial near-real state support.
pub fn validate_cauchy_domain(c: &ComplexInterval) -> Result<CauchyDomainBounds, CertificateError> {
    if !c.is_valid() {
        return Err(CertificateError::InvalidParameterBounds);
    }
    let radius = escape_radius_upper(c)?;
    let margin = -&c.re.hi - &radius;
    if margin <= Rational::zero() {
        return Err(CertificateError::OutsideTrappingMotionDomain);
    }
    let two = Rational::from_integer(2.into());
    let mut eta = margin / &two;
    let anchored_im = Interval::new(
        c.im.lo.clone().min(Rational::zero()),
        c.im.hi.clone().max(Rational::zero()),
    )?;
    // Exact halving is deterministic. A refusal remains explicit if outward
    // rounding prevents establishing a usable collar at this precision.
    for _ in 0..16 {
        let expanded = ComplexInterval::new(
            Interval::new(&c.re.lo - &eta, &c.re.hi + &eta)?,
            Interval::new(&anchored_im.lo - &eta, &anchored_im.hi + &eta)?,
        );
        let expanded_radius = escape_radius_upper(&expanded)?;
        if -&expanded.re.hi > expanded_radius {
            let response_upper = Interval::point(expanded_radius.clone())
                .div(&Interval::point(eta.clone()))?
                .hi;
            return Ok(CauchyDomainBounds {
                radius,
                expanded_radius,
                parameter_radius: eta,
                response_upper,
            });
        }
        eta /= &two;
    }
    Err(CertificateError::OutsideTrappingMotionDomain)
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
    radius: Rational,
    response_upper: Rational,
    imaginary_support: Option<Rational>,
    real_anchor_in_box: bool,
    factor_upper: Rational,
    p: ComplexInterval,
    inverse_factor: ComplexInterval,
    seed_response: ComplexInterval,
    normalized_upper: Rational,
}

impl ExteriorEnclosure {
    fn new(c: &ComplexInterval) -> Result<Self, CertificateError> {
        let domain = validate_domain(c)?;
        Self::from_bounds(c, domain.radius, domain.response_upper, false)
    }

    fn new_cauchy(c: &ComplexInterval) -> Result<Self, CertificateError> {
        let domain = validate_cauchy_domain(c)?;
        Self::from_bounds(c, domain.radius, domain.response_upper, true)
    }

    fn from_bounds(
        c: &ComplexInterval,
        radius: Rational,
        response_upper: Rational,
        real_anchor: bool,
    ) -> Result<Self, CertificateError> {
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
        let normalized_upper = Interval::point(response_upper.clone())
            .mul(&inverse_factor.magnitude()?)
            .hi;
        let seed_response = vp.div(&factor)?;
        let imaginary_support = real_anchor.then(|| {
            Interval::point(response_upper.clone())
                .mul(&c.im.abs())
                .hi
                .min(radius.clone())
        });
        Ok(Self {
            c: c.clone(),
            radius,
            response_upper,
            imaginary_support,
            real_anchor_in_box: c.im.contains_zero(),
            factor_upper: factor.magnitude()?.hi,
            p,
            inverse_factor,
            seed_response,
            normalized_upper,
        })
    }

    fn support(&self) -> Result<ComplexInterval, CertificateError> {
        let real = Interval::symmetric(self.radius.clone())?;
        let imaginary = Interval::symmetric(
            self.imaginary_support
                .as_ref()
                .unwrap_or(&self.radius)
                .clone(),
        )?;
        Ok(ComplexInterval::new(real, imaginary))
    }

    fn clip_state(&self, z: ComplexInterval) -> Result<ComplexInterval, CertificateError> {
        let z = z.intersect_square(&self.radius)?;
        if let Some(width) = &self.imaginary_support {
            Ok(ComplexInterval::new(
                z.re,
                z.im.intersect(&Interval::symmetric(width.clone())?)?,
            ))
        } else {
            Ok(z)
        }
    }

    /// An already valid complete-cover upper bound also bounds every normalized
    /// response. For a box spanning the real axis, H(x) is real by uniqueness
    /// of the real inverse-address limit, so |Im H(x+iy)| <= sup|H'| |y|.
    /// The entire vertical segment lies in the original parameter rectangle.
    fn tighten_from_complete_cover(&mut self, upper: &Rational) {
        self.normalized_upper = self.normalized_upper.clone().min(upper.clone());
        let response = Interval::point(upper.clone())
            .mul(&Interval::point(self.factor_upper.clone()))
            .hi;
        self.response_upper = self.response_upper.clone().min(response);
        // An off-axis box's new bound does not cover the omitted part of its
        // anchoring segment. Such a box retains the original collar's strip.
        if self.real_anchor_in_box {
            if let Some(width) = &mut self.imaginary_support {
                *width = width.clone().min(
                    Interval::point(self.response_upper.clone())
                        .mul(&self.c.im.abs())
                        .hi,
                );
            }
        }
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
            z = self.clip_state(z)?;
            response = response
                .sub(&self.inverse_factor)
                .div(&z.scale(2))?
                .intersect_square(&self.normalized_upper)?;
        }
        Ok(response.magnitude()?)
    }

    fn prefix(&self, word: &[i8]) -> Result<(Rational, Rational), CertificateError> {
        let candidate = self.propagate(word, self.p.clone(), self.seed_response.clone())?;
        let response_side = Interval::symmetric(self.normalized_upper.clone())?;
        let bound = self.propagate(
            word,
            self.support()?,
            ComplexInterval::new(response_side.clone(), response_side),
        )?;
        Ok((candidate.lo, bound.hi.min(self.normalized_upper.clone())))
    }
}

#[derive(Clone)]
struct PointJet {
    z: ComplexInterval,
    first: ComplexInterval,
    second: ComplexInterval,
    third: ComplexInterval,
}

struct RatioJet {
    value: ComplexInterval,
    first: ComplexInterval,
    second: ComplexInterval,
}

/// Full parameter derivatives of genuine address points. The derivative
/// supports are uniform over all addresses, not derivatives of interval boxes.
struct DifferentialEnclosure {
    c: ComplexInterval,
    domain: DomainBounds,
    caps: [Rational; 3],
    factor: [ComplexInterval; 3],
    factor_magnitudes: [Interval; 3],
    global_ratio_second: Rational,
}

impl DifferentialEnclosure {
    fn new(c: &ComplexInterval) -> Result<Self, CertificateError> {
        let domain = validate_domain(c)?;
        let one = ComplexInterval::integer(1);
        let p = one
            .add(&one.sub(&c.scale(4)).sqrt_positive()?)
            .div(&ComplexInterval::integer(2))?;
        let p_first = one.div(&one.sub(&p.scale(2)))?;
        let p_first_squared = p_first.mul(&p_first);
        let p_second = p_first.mul(&p_first_squared).scale(2);
        let p_third = p_first
            .mul(&p_first_squared)
            .mul(&p_first_squared)
            .scale(12);
        let a = p.neg().sub(c).sqrt_positive()?;
        let b = p_first.neg().sub(&one).div(&a.scale(2))?;
        if b.norm_squared().lo <= Rational::zero() {
            return Err(CertificateError::FactorEnclosureContainsZero);
        }
        let b_first = p_second.neg().sub(&b.mul(&b).scale(2)).div(&a.scale(2))?;
        let b_second = p_third
            .neg()
            .sub(&b.mul(&b_first).scale(6))
            .div(&a.scale(2))?;
        let factor_magnitudes = [b.magnitude()?, b_first.magnitude()?, b_second.magnitude()?];
        let mut result = Self {
            c: c.clone(),
            caps: [
                domain.response_upper.clone(),
                Rational::zero(),
                Rational::zero(),
            ],
            domain,
            factor: [b, b_first, b_second],
            factor_magnitudes,
            global_ratio_second: Rational::zero(),
        };
        result.recompute_derivative_caps()?;
        Ok(result)
    }

    fn recompute_derivative_caps(&mut self) -> Result<(), CertificateError> {
        // z_tail=z_new^2+c gives M2 <= q(M2+2M1^2) and
        // M3 <= q(M3+6M1 M2). Finiteness follows from Cauchy on the
        // common holomorphic-motion neighborhood, before rearranging.
        let q = Interval::point(self.domain.contraction_upper.clone());
        let denominator = Interval::integer(1).sub(&q);
        let m1 = Interval::point(self.caps[0].clone());
        let m2 = q.mul(&m1.square()).scale(2).div(&denominator)?;
        let m3 = q.mul(&m1).mul(&m2).scale(6).div(&denominator)?;
        self.caps[1] = m2.hi.clone();
        self.caps[2] = m3.hi.clone();
        let inverse_b = Interval::integer(1).div(&self.factor_magnitudes[0])?;
        let inverse_b_squared = inverse_b.square();
        let b1 = &self.factor_magnitudes[1];
        let b2 = &self.factor_magnitudes[2];
        // W=V1/B. This global bound is cheap; a prefix-specific second
        // derivative enclosure can sharpen it when the remainder is decisive.
        self.global_ratio_second = m3
            .mul(&inverse_b)
            .add(&m2.mul(b1).mul(&inverse_b_squared).scale(2))
            .add(&m1.mul(b2).mul(&inverse_b_squared))
            .add(
                &m1.mul(&b1.square())
                    .mul(&inverse_b_squared)
                    .mul(&inverse_b)
                    .scale(2),
            )
            .hi;
        Ok(())
    }

    fn tighten_response(&mut self, bound: &Rational) -> Result<(), CertificateError> {
        if bound < &self.caps[0] {
            self.caps[0] = bound.clone();
            self.recompute_derivative_caps()?;
        }
        Ok(())
    }

    fn tail(&self) -> Result<PointJet, CertificateError> {
        let square = |radius: &Rational| -> Result<ComplexInterval, IntervalError> {
            let side = Interval::symmetric(radius.clone())?;
            Ok(ComplexInterval::new(side.clone(), side))
        };
        Ok(PointJet {
            z: square(&self.domain.radius)?,
            first: square(&self.caps[0])?,
            second: square(&self.caps[1])?,
            third: square(&self.caps[2])?,
        })
    }

    fn ratio_prefix(&self, word: &[i8], second_order: bool) -> Result<RatioJet, CertificateError> {
        let mut state = self.tail()?;
        for sign in word.iter().rev() {
            let z = state
                .z
                .sub(&self.c)
                .sqrt_positive()?
                .scale(i64::from(*sign))
                .intersect_square(&self.domain.radius)?;
            let first = state
                .first
                .sub(&ComplexInterval::integer(1))
                .div(&z.scale(2))?
                .intersect_square(&self.caps[0])?;
            let second = state
                .second
                .sub(&first.mul(&first).scale(2))
                .div(&z.scale(2))?
                .intersect_square(&self.caps[1])?;
            let third = if second_order {
                state
                    .third
                    .sub(&first.mul(&second).scale(6))
                    .div(&z.scale(2))?
                    .intersect_square(&self.caps[2])?
            } else {
                ComplexInterval::integer(0)
            };
            state = PointJet {
                z,
                first,
                second,
                third,
            };
        }
        let value = state.first.div(&self.factor[0])?;
        let first = state
            .second
            .sub(&value.mul(&self.factor[1]))
            .div(&self.factor[0])?;
        let second = if second_order {
            state
                .third
                .sub(&first.mul(&self.factor[1]).scale(2))
                .sub(&value.mul(&self.factor[2]))
                .div(&self.factor[0])?
        } else {
            ComplexInterval::integer(0)
        };
        Ok(RatioJet {
            value,
            first,
            second,
        })
    }
}

struct TaylorEnclosure {
    whole: DifferentialEnclosure,
    center: DifferentialEnclosure,
    delta: ComplexInterval,
    half_radius_squared: Interval,
}

impl TaylorEnclosure {
    fn new(c: &ComplexInterval) -> Result<Self, CertificateError> {
        let two = Rational::from_integer(2.into());
        let center_parameter = ComplexInterval::new(
            Interval::point((&c.re.lo + &c.re.hi) / &two),
            Interval::point((&c.im.lo + &c.im.hi) / &two),
        );
        let delta = c.sub(&center_parameter);
        let half_radius_squared = delta.norm_squared().div(&Interval::integer(2))?;
        Ok(Self {
            whole: DifferentialEnclosure::new(c)?,
            center: DifferentialEnclosure::new(&center_parameter)?,
            delta,
            half_radius_squared,
        })
    }

    /// The pre-refinement heap upper is already a complete whole-address
    /// bound. It may safely improve M1 and consequently M2/M3; the requested
    /// acceptance target is never used as an assumed derivative bound.
    fn tighten_from_complete_cover(
        &mut self,
        residual_upper: &Rational,
    ) -> Result<(), CertificateError> {
        let response = Interval::point(residual_upper.clone())
            .mul(&self.whole.factor_magnitudes[0])
            .hi;
        self.whole.tighten_response(&response)?;
        self.center.tighten_response(&response)?;
        Ok(())
    }

    fn prefix_upper(
        &self,
        word: &[i8],
        original: Rational,
        target: &Rational,
    ) -> Result<Rational, CertificateError> {
        if original <= *target || self.half_radius_squared.hi.is_zero() {
            return Ok(original);
        }
        let center = self.center.ratio_prefix(word, false)?;
        let polynomial = center
            .value
            .add(&self.delta.mul(&center.first))
            .magnitude()?
            .hi;
        let remainder = self
            .half_radius_squared
            .mul(&Interval::point(self.whole.global_ratio_second.clone()));
        let mut upper = original.min(Interval::point(polynomial.clone()).add(&remainder).hi);
        if upper > *target && polynomial < *target {
            let local_second = self.whole.ratio_prefix(word, true)?.second.magnitude()?.hi;
            let remainder = self.half_radius_squared.mul(&Interval::point(local_second));
            upper = upper.min(Interval::point(polynomial).add(&remainder).hi);
        }
        Ok(upper)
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
    certify_with_method(c, requested_upper, budget, EnclosureMethod::Box)
}

/// The Taylor method intersects the direct enclosure with a holomorphic
/// centered expansion whose second derivative remainder covers the entire
/// parameter segment. CauchyBox retains direct enclosures with a separately
/// justified response cap when Euclidean one-step contraction is unavailable.
/// Every method retains complete inverse-address coverage.
pub fn certify_with_method(
    c: &ComplexInterval,
    requested_upper: &Rational,
    budget: SearchBudget,
    method: EnclosureMethod,
) -> Result<Certificate, CertificateError> {
    if requested_upper < &Rational::one() {
        return Err(CertificateError::InvalidTarget);
    }
    if budget.max_prefixes == 0 || budget.max_depth == 0 {
        return Err(CertificateError::InvalidBudget);
    }
    let mut enclosure = if method == EnclosureMethod::CauchyBox {
        ExteriorEnclosure::new_cauchy(c)?
    } else {
        ExteriorEnclosure::new(c)?
    };
    let mut taylor = match method {
        EnclosureMethod::Box | EnclosureMethod::CauchyBox => None,
        EnclosureMethod::CenteredTaylor => Some(TaylorEnclosure::new(c)?),
    };
    let (candidate_lower, direct_upper) = enclosure.prefix(&[1])?;
    let upper = if let Some(taylor) = &taylor {
        taylor.prefix_upper(&[1], direct_upper, requested_upper)?
    } else {
        direct_upper
    };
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
        if let Some(taylor) = &mut taylor {
            taylor.tighten_from_complete_cover(&upper)?;
        }
        if method == EnclosureMethod::CauchyBox {
            enclosure.tighten_from_complete_cover(&upper);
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
            let (candidate, direct_upper) = enclosure.prefix(&word)?;
            let upper = if let Some(taylor) = &taylor {
                taylor.prefix_upper(&word, direct_upper, requested_upper)?
            } else {
                direct_upper
            };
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

    #[test]
    fn centered_taylor_certifies_a_box_that_direct_wrapping_leaves_unresolved() {
        let c = ComplexInterval::new(
            Interval::new(ratio(-81, 8), ratio(-79, 8)).unwrap(),
            Interval::new(ratio(-1, 8), ratio(1, 8)).unwrap(),
        );
        let target = ratio(101, 100);
        let budget = SearchBudget {
            max_prefixes: 127,
            max_depth: 12,
        };
        let direct = certify_with_method(&c, &target, budget, EnclosureMethod::Box).unwrap();
        let taylor =
            certify_with_method(&c, &target, budget, EnclosureMethod::CenteredTaylor).unwrap();
        assert_ne!(direct.termination, Termination::Certified);
        assert_eq!(taylor.termination, Termination::Certified);
        assert!(taylor.upper <= target);
        assert!(taylor.evaluated_prefixes <= budget.max_prefixes);
    }

    #[test]
    fn centered_taylor_keeps_genuine_competitors_and_budget_refusals() {
        let target = ratio(1001, 1000);
        let competitor = certify_with_method(
            &point(-5, 5),
            &target,
            SearchBudget::default(),
            EnclosureMethod::CenteredTaylor,
        )
        .unwrap();
        assert_eq!(
            competitor.termination,
            Termination::BaselineExceedsTolerance
        );
        assert!(competitor.lower > target);
        let capped = certify_with_method(
            &point(-10, 0),
            &ratio(1_000_001, 1_000_000),
            SearchBudget {
                max_prefixes: 1,
                max_depth: 1,
            },
            EnclosureMethod::CenteredTaylor,
        )
        .unwrap();
        assert_ne!(capped.termination, Termination::Certified);
        assert!(capped.upper > ratio(1_000_001, 1_000_000));
    }

    #[test]
    fn off_axis_taylor_box_contains_independent_finite_preimage_witnesses() {
        let box_parameter = ComplexInterval::new(
            Interval::new(ratio(-161, 32), ratio(-159, 32)).unwrap(),
            Interval::new(ratio(63, 32), ratio(65, 32)).unwrap(),
        );
        let target = ratio(101, 100);
        let cert = certify_with_method(
            &box_parameter,
            &target,
            SearchBudget {
                max_prefixes: 255,
                max_depth: 16,
            },
            EnclosureMethod::CenteredTaylor,
        )
        .unwrap();
        assert_eq!(cert.termination, Termination::Certified);
        // These independent genuine-point enclosures exercise the box edges
        // and interior. They are regression witnesses, never the acceptance
        // argument: the certificate still covers every infinite address.
        for x in [-161, -160, -159] {
            for y in [63, 64, 65] {
                let c = ComplexInterval::new(
                    Interval::point(ratio(x, 32)),
                    Interval::point(ratio(y, 32)),
                );
                let direct = ExteriorEnclosure::new(&c).unwrap();
                for bits in 0..16 {
                    let word: Vec<i8> = (0..4)
                        .map(|i| if bits & (1 << i) == 0 { 1 } else { -1 })
                        .collect();
                    let witness = direct
                        .propagate(&word, direct.p.clone(), direct.seed_response.clone())
                        .unwrap();
                    assert!(
                        witness.hi <= cert.upper,
                        "a genuine point exceeded the whole-box Taylor envelope"
                    );
                }
            }
        }
        let conjugate = ComplexInterval::new(box_parameter.re.clone(), box_parameter.im.neg());
        let reflected = certify_with_method(
            &conjugate,
            &target,
            SearchBudget {
                max_prefixes: 255,
                max_depth: 16,
            },
            EnclosureMethod::CenteredTaylor,
        )
        .unwrap();
        assert_eq!(cert, reflected);
    }

    fn near_shore_box() -> ComplexInterval {
        let center = ratio(-65, 32);
        let h = ratio(1, 131072);
        ComplexInterval::new(
            Interval::new(&center - &h, &center + &h).unwrap(),
            Interval::new(-&h, &h * ratio(2, 1)).unwrap(),
        )
    }

    #[test]
    fn cauchy_parameter_collar_crosses_the_euclidean_contraction_cutoff() {
        let c = near_shore_box();
        assert!(validate_domain(&c).is_err());
        let bounds = validate_cauchy_domain(&c).unwrap();
        assert!(bounds.parameter_radius > Rational::zero());
        assert!(&bounds.response_upper * &bounds.parameter_radius >= bounds.expanded_radius);
        let expanded = ComplexInterval::new(
            Interval::new(
                &c.re.lo - &bounds.parameter_radius,
                &c.re.hi + &bounds.parameter_radius,
            )
            .unwrap(),
            Interval::new(
                &c.im.lo - &bounds.parameter_radius,
                &c.im.hi + &bounds.parameter_radius,
            )
            .unwrap(),
        );
        assert!(-expanded.re.hi > bounds.expanded_radius);
        assert_eq!(
            validate_cauchy_domain(&point(-2, 0)).unwrap_err(),
            CertificateError::OutsideTrappingMotionDomain
        );
        let touching_shore = ComplexInterval::new(
            Interval::new(ratio(-65, 32), ratio(-2, 1)).unwrap(),
            Interval::new(ratio(-1, 131072), ratio(1, 131072)).unwrap(),
        );
        assert!(validate_cauchy_domain(&touching_shore).is_err());
    }

    #[test]
    fn cauchy_box_certifies_a_two_dimensional_patch_near_minus_two() {
        let c = near_shore_box();
        let target = ratio(102, 100);
        let budget = SearchBudget {
            max_prefixes: 511,
            max_depth: 16,
        };
        let cert = certify_with_method(&c, &target, budget, EnclosureMethod::CauchyBox).unwrap();
        assert_eq!(cert.termination, Termination::Certified);
        assert!(cert.upper <= target);
        assert!(cert.evaluated_prefixes <= budget.max_prefixes);
        let conjugate = ComplexInterval::new(c.re.clone(), c.im.neg());
        let reflected =
            certify_with_method(&conjugate, &target, budget, EnclosureMethod::CauchyBox).unwrap();
        assert_eq!(cert, reflected);

        // Independent finite-preimage derivatives, without clipping to any
        // Cauchy/complete-cover cap, check corners, edges and the interior.
        for x in [c.re.lo.clone(), ratio(-65, 32), c.re.hi.clone()] {
            for y in [c.im.lo.clone(), Rational::zero(), c.im.hi.clone()] {
                let c = ComplexInterval::new(Interval::point(x.clone()), Interval::point(y));
                let one = ComplexInterval::integer(1);
                let p = one
                    .add(&one.sub(&c.scale(4)).sqrt_positive().unwrap())
                    .div(&ComplexInterval::integer(2))
                    .unwrap();
                let vp = one.div(&one.sub(&p.scale(2))).unwrap();
                let a = p.neg().sub(&c).sqrt_positive().unwrap();
                let b = vp.neg().sub(&one).div(&a.scale(2)).unwrap();
                for bits in 0..16 {
                    let mut z = p.clone();
                    let mut v = vp.clone();
                    for bit in 0..4 {
                        let sign = if bits & (1 << bit) == 0 { 1 } else { -1 };
                        z = z.sub(&c).sqrt_positive().unwrap().scale(sign);
                        v = v.sub(&one).div(&z.scale(2)).unwrap();
                    }
                    assert!(v.div(&b).unwrap().magnitude().unwrap().hi <= cert.upper);
                }
            }
        }
    }

    #[test]
    fn cauchy_mode_preserves_budget_refusal_and_genuine_competitors() {
        let target = ratio(102, 100);
        let capped = certify_with_method(
            &near_shore_box(),
            &target,
            SearchBudget {
                max_prefixes: 1,
                max_depth: 1,
            },
            EnclosureMethod::CauchyBox,
        )
        .unwrap();
        assert_eq!(capped.termination, Termination::NodeBudget);
        assert!(capped.upper > target);
        let competitor = certify_with_method(
            &point(-5, 5),
            &ratio(1001, 1000),
            SearchBudget::default(),
            EnclosureMethod::CauchyBox,
        )
        .unwrap();
        assert_eq!(
            competitor.termination,
            Termination::BaselineExceedsTolerance
        );
        assert!(competitor.lower > ratio(1001, 1000));
    }

    #[test]
    fn off_axis_edge_bootstrap_retains_the_cauchy_anchor_segment_bound() {
        let mut c = near_shore_box();
        c.im = Interval::point(ratio(1, 131072));
        let mut enclosure = ExteriorEnclosure::new_cauchy(&c).unwrap();
        let original_strip = enclosure.imaginary_support.clone();
        let original_response = enclosure.response_upper.clone();
        assert!(original_strip.as_ref().unwrap() > &Rational::zero());
        let cert = certify_with_method(
            &c,
            &ratio(102, 100),
            SearchBudget {
                max_prefixes: 511,
                max_depth: 16,
            },
            EnclosureMethod::CauchyBox,
        )
        .unwrap();
        assert_eq!(cert.termination, Termination::Certified);
        // This bound covers the edge, but not its vertical anchoring segment.
        // Tightening that omitted segment would be an unjustified inference.
        enclosure.tighten_from_complete_cover(&cert.upper);
        assert!(enclosure.response_upper < original_response);
        assert_eq!(enclosure.imaginary_support, original_strip);
        let reflected = ComplexInterval::new(c.re, c.im.neg());
        let conjugate = certify_with_method(
            &reflected,
            &ratio(102, 100),
            SearchBudget {
                max_prefixes: 511,
                max_depth: 16,
            },
            EnclosureMethod::CauchyBox,
        )
        .unwrap();
        assert_eq!(cert, conjugate);
    }
}
