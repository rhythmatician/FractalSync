//! Algebraic Julia landmarks for camera tracking.
//!
//! These functions identify periodic points; they do not establish that a
//! point is visually salient, belongs to a particular spiral, or remains
//! trackable in a renderer. Callers choose the landmark and continuation mode.
use num_complex::Complex64 as C;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Landmark {
    /// `(1 - sqrt(1 - 4c))/2`, the historical Chorus 2 framing branch.
    FixedPointMinus,
    /// `(-1 - sqrt(-3 - 4c))/2`, the historical Human period-two branch.
    PeriodTwoMinus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidLandmark {
    NonFinite,
    InvalidWeight,
    /// The straight edit crosses the principal square-root branch cut.
    BranchCutCrossing,
    /// The two algebraic branches coalesce and continuation is ill-conditioned.
    BranchPoint,
}

#[derive(Clone, Copy, Debug)]
pub struct LandmarkSample {
    pub position: C,
    /// Magnitude of the radicand: a conditioning indicator, not a perceptual
    /// confidence score or an estimate of image-tracking reliability.
    pub radicand_magnitude: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct TrackingEdit {
    pub center: C,
    pub tracking_delta: C,
    /// Minimum algebraic radicand magnitude of the reference and edit.
    /// This is not perceptual tracking confidence.
    pub minimum_radicand_magnitude: f64,
}

fn radicand(c: C, landmark: Landmark) -> C {
    match landmark {
        Landmark::FixedPointMinus => C::new(1., 0.) - 4. * c,
        Landmark::PeriodTwoMinus => C::new(-3., 0.) - 4. * c,
    }
}

fn position(root: C, landmark: Landmark) -> C {
    match landmark {
        Landmark::FixedPointMinus => (C::new(1., 0.) - root) * 0.5,
        Landmark::PeriodTwoMinus => (C::new(-1., 0.) - root) * 0.5,
    }
}

/// Historical principal-root evaluation. A minimum radicand magnitude is
/// supplied by the caller because acceptable conditioning depends on scale.
pub fn principal_landmark(c: C, landmark: Landmark, minimum_radicand: f64) -> Result<LandmarkSample, InvalidLandmark> {
    if !c.re.is_finite() || !c.im.is_finite() || !minimum_radicand.is_finite() || minimum_radicand < 0. {
        return Err(InvalidLandmark::NonFinite);
    }
    let d=radicand(c,landmark);
    let magnitude=d.norm();
    if !magnitude.is_finite() { return Err(InvalidLandmark::NonFinite); }
    if magnitude <= minimum_radicand { return Err(InvalidLandmark::BranchPoint); }
    let point=position(d.sqrt(),landmark);
    if !point.re.is_finite() || !point.im.is_finite() { return Err(InvalidLandmark::NonFinite); }
    Ok(LandmarkSample { position:point, radicand_magnitude:magnitude })
}

/// Reproduce the historical camera offset used during Human: preserve the
/// authored camera center while adding landmark displacement from an anchor.
pub fn anchored_camera_center(anchor_c:C, current_c:C, center:C, landmark:Landmark, minimum_radicand:f64) -> Result<C,InvalidLandmark> {
    if !center.re.is_finite() || !center.im.is_finite() { return Err(InvalidLandmark::NonFinite); }
    let anchor=principal_landmark(anchor_c,landmark,minimum_radicand)?.position;
    let current=principal_landmark(current_c,landmark,minimum_radicand)?.position;
    Ok(center+(current-anchor))
}

/// Compose a changed seed with a previously approved camera frame. This adds
/// only the landmark displacement weighted by the existing tracking share;
/// unchanged c returns the approved center bit-for-bit. For a release that
/// blends tracked and authored centers, `weight` is the tracked share.
/// This reproduces principal-root operations; continuity-based tracking is a
/// separate stateful choice and cannot be substituted silently.
pub fn apply_tracking_edit(
    reference_c:C, edited_c:C, recorded_center:C, landmark:Landmark,
    weight:f64, minimum_radicand:f64,
) -> Result<TrackingEdit,InvalidLandmark> {
    if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
        return Err(InvalidLandmark::InvalidWeight);
    }
    if !recorded_center.re.is_finite() || !recorded_center.im.is_finite() {
        return Err(InvalidLandmark::NonFinite);
    }
    let reference=principal_landmark(reference_c,landmark,minimum_radicand)?;
    let edited=principal_landmark(edited_c,landmark,minimum_radicand)?;
    let conditioning=reference.radicand_magnitude.min(edited.radicand_magnitude);
    if reference_c==edited_c || weight==0. {
        return Ok(TrackingEdit {center:recorded_center,tracking_delta:C::new(0.,0.),minimum_radicand_magnitude:conditioning});
    }
    let d0=radicand(reference_c,landmark);
    let d1=radicand(edited_c,landmark);
    if (d0.im<0. && d1.im>=0.) || (d0.im>0. && d1.im<=0.) || (d0.im==0. && d1.im!=0.) {
        let fraction=if d0.im==d1.im { 0. } else { -d0.im/(d1.im-d0.im) };
        if (0.0..=1.0).contains(&fraction) && d0.re+(d1.re-d0.re)*fraction<=0. {
            return Err(InvalidLandmark::BranchCutCrossing);
        }
    }
    let tracking_delta=(edited.position-reference.position)*weight;
    let center=recorded_center+tracking_delta;
    if !center.re.is_finite() || !center.im.is_finite() {
        return Err(InvalidLandmark::NonFinite);
    }
    Ok(TrackingEdit {center,tracking_delta,minimum_radicand_magnitude:conditioning})
}

/// Optional continuation across the principal square-root branch cut. The
/// first sample uses the historical principal branch; subsequent samples use
/// the root nearest the previous root. Reset explicitly on rebinding or seek.
#[derive(Clone, Debug)]
pub struct ContinuousLandmark {
    pub landmark: Landmark,
    pub minimum_radicand: f64,
    previous_root: Option<C>,
}
impl ContinuousLandmark {
    pub fn new(landmark:Landmark,minimum_radicand:f64)->Self { Self { landmark,minimum_radicand,previous_root:None } }
    pub fn reset(&mut self) { self.previous_root=None; }
    pub fn advance(&mut self,c:C)->Result<LandmarkSample,InvalidLandmark> {
        let sample=principal_landmark(c,self.landmark,self.minimum_radicand)?;
        let d=radicand(c,self.landmark);
        let mut root=d.sqrt();
        if let Some(previous)=self.previous_root {
            if (-root-previous).norm_sqr() < (root-previous).norm_sqr() { root=-root; }
        }
        self.previous_root=Some(root);
        Ok(LandmarkSample { position:position(root,self.landmark), radicand_magnitude:sample.radicand_magnitude })
    }
}
