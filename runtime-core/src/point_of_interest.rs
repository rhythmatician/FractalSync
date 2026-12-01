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
