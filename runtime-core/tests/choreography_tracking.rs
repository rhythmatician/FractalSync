use num_complex::Complex64 as C;
use runtime_core::choreography_tracking::{apply_recorded_tracking,TrackingTrace};
use runtime_core::point_of_interest::{apply_tracking_edit,Landmark};
use serde_json::Value;

#[test]
fn verified_tracking_follows_edited_seed_and_preserves_other_frames() {
    let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();
    let reference:Vec<[f64;10]>=serde_json::from_value(score["frames"].clone()).unwrap();
    let trace:TrackingTrace=serde_json::from_str(include_str!("../../docs/research/lateralus/poi-tracking-weights.json")).unwrap();
    let hash=trace.reference_sha256.clone();
    let mut untouched=reference.clone();
    apply_recorded_tracking(&reference,&mut untouched,60.,Some(&trace),&hash).unwrap();
    assert_eq!(untouched,reference);
    let mut output=reference.clone();
    let frames=[13980usize,14900,23980,24065,100];
    for i in frames { output[i][0]+=1e-6; }
    let old=output.clone();
    apply_recorded_tracking(&reference,&mut output,60.,Some(&trace),&hash).unwrap();
    for i in frames[..4].iter().copied() {
        let segment=trace.segments.iter().find(|s|i>=s.first_frame && i<s.first_frame+s.weights.len()).unwrap();
        let landmark=if i<20000 { Landmark::FixedPointMinus } else { Landmark::PeriodTwoMinus };
        let expected=apply_tracking_edit(C::new(reference[i][0],reference[i][1]),C::new(old[i][0],old[i][1]),C::new(old[i][2],old[i][3]),landmark,segment.weights[i-segment.first_frame],1e-12).unwrap();
        assert_eq!([output[i][2],output[i][3]],[expected.center.re,expected.center.im]);
    }
    assert_eq!(output[100],old[100]);
    assert_eq!(output[14000],reference[14000]);
    let mut missing=old.clone();
    assert!(apply_recorded_tracking(&reference,&mut missing,60.,None,&hash).is_err());
    let mut wrong=old;
    assert!(apply_recorded_tracking(&reference,&mut wrong,60.,Some(&trace),&"a".repeat(64)).is_err());
}
