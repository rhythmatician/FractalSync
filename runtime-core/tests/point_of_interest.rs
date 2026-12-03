use num_complex::Complex64 as C;
use runtime_core::point_of_interest::{anchored_camera_center, apply_tracking_edit, principal_landmark, ContinuousLandmark, InvalidLandmark, Landmark};

#[test]
fn reproduces_recovered_formulas_and_anchor_offset() {
    let c=C::new(-0.74,0.11);
    let anchor=C::new(-0.745,0.113);
    let center=C::new(-0.73,0.24);
    let fixed=principal_landmark(c,Landmark::FixedPointMinus,1e-12).unwrap().position;
    let period2=principal_landmark(c,Landmark::PeriodTwoMinus,1e-12).unwrap().position;
    assert_eq!(fixed, 0.5*(C::new(1.,0.)-(C::new(1.,0.)-4.*c).sqrt()));
    assert_eq!(period2, -0.5*(C::new(1.,0.)+(C::new(-3.,0.)-4.*c).sqrt()));
    let old=-0.5*(C::new(1.,0.)+(C::new(-3.,0.)-4.*anchor).sqrt());
    assert_eq!(anchored_camera_center(anchor,c,center,Landmark::PeriodTwoMinus,1e-12).unwrap(),center+(period2-old));
    assert_eq!(anchored_camera_center(anchor,anchor,center,Landmark::PeriodTwoMinus,1e-12).unwrap(),center);
    assert!((fixed*fixed+c-fixed).norm()<1e-14);
    assert!((period2*period2+period2+c+C::new(1.,0.)).norm()<1e-14);
}

#[test]
fn branch_cut_continuation_and_invalid_inputs_are_explicit() {
    let mut tracker=ContinuousLandmark::new(Landmark::FixedPointMinus,1e-9);
    let a=tracker.advance(C::new(0.5,-1e-6)).unwrap().position;
    let b=tracker.advance(C::new(0.5,1e-6)).unwrap().position;
    assert!((a-b).norm()<1e-4);
    tracker.reset();
    let reset=tracker.advance(C::new(0.5,1e-6)).unwrap().position;
    assert_eq!(reset,principal_landmark(C::new(0.5,1e-6),Landmark::FixedPointMinus,1e-9).unwrap().position);
    assert_eq!(principal_landmark(C::new(0.25,0.),Landmark::FixedPointMinus,1e-9).unwrap_err(),InvalidLandmark::BranchPoint);
    assert_eq!(principal_landmark(C::new(f64::NAN,0.),Landmark::FixedPointMinus,1e-9).unwrap_err(),InvalidLandmark::NonFinite);
    assert_eq!(apply_tracking_edit(C::new(0.,0.),C::new(0.,0.),C::new(0.,0.),Landmark::FixedPointMinus,1.1,1e-9).unwrap_err(),InvalidLandmark::InvalidWeight);
    assert_eq!(apply_tracking_edit(C::new(0.25,0.),C::new(0.25,0.),C::new(0.,0.),Landmark::FixedPointMinus,1.,1e-9).unwrap_err(),InvalidLandmark::BranchPoint);
    assert_eq!(apply_tracking_edit(C::new(0.5,-1e-5),C::new(0.5,1e-5),C::new(0.,0.),Landmark::FixedPointMinus,1.,1e-9).unwrap_err(),InvalidLandmark::BranchCutCrossing);
}
