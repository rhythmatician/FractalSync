use num_complex::Complex64 as C;
use runtime_core::point_of_interest::{anchored_camera_center, principal_landmark, Landmark};
use serde_json::Value;

fn value(row: &Value, i: usize) -> f64 { row[i].as_f64().unwrap() }

#[test]
fn recovered_chorus2_and_human_tracking_match_every_recorded_frame() {
    let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();
    let chorus:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/chorus2-solo-camera.json")).unwrap();
    let chorus=&chorus["chorus"];
    let first=chorus["first_frame"].as_u64().unwrap() as usize;
    let weights=chorus["tracking_weight"].as_array().unwrap();
    let mut chorus_error=0_f64;
    for (j,weight) in weights.iter().enumerate() {
        let row=&score["frames"][first+j];
        let c=C::new(value(row,0),value(row,1));
        let landmark=principal_landmark(c,Landmark::FixedPointMinus,1e-12).unwrap().position;
        let expected=landmark*weight.as_f64().unwrap();
        chorus_error=chorus_error.max((expected-C::new(value(row,2),value(row,3))).norm());
    }
    let human:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/human-held-camera.json")).unwrap();
    let prior=human["reference_seed_center"].as_array().unwrap();
    let current=human["seed_center"].as_array().unwrap();
    assert_eq!(prior.len(),current.len());
    let mut human_error=0_f64;
    for (old,new) in prior.iter().zip(current) {
        let center=anchored_camera_center(C::new(value(old,0),value(old,1)),C::new(value(new,0),value(new,1)),C::new(value(old,2),value(old,3)),Landmark::PeriodTwoMinus,1e-12).unwrap();
        human_error=human_error.max((center-C::new(value(new,2),value(new,3))).norm());
    }
    eprintln!("chorus frames {} max {chorus_error:e}; human frames {} max {human_error:e}",weights.len(),prior.len());
    assert!(chorus_error<1e-12);
    assert!(human_error<1e-12);
}

#[test]
fn recovered_human_release_tracks_and_blends() {
    let artifact:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/human-solo-camera.json")).unwrap();
    let release=&artifact["tracked_release"];
    let anchor=&release["anchor_seed"];
    let anchor_center=&release["anchor_center"];
    let seeds=release["seed"].as_array().unwrap();
    let prior=release["prior_center"].as_array().unwrap();
    let weights=release["release_weight"].as_array().unwrap();
    let camera=artifact["fill_camera"].as_array().unwrap();
    let mut max_error=0_f64;
    for i in 0..seeds.len() {
        let tracked=anchored_camera_center(C::new(value(anchor,0),value(anchor,1)),C::new(value(&seeds[i],0),value(&seeds[i],1)),C::new(value(anchor_center,0),value(anchor_center,1)),Landmark::PeriodTwoMinus,1e-12).unwrap();
        let old=C::new(value(&prior[i],0),value(&prior[i],1));
        let result=tracked+(old-tracked)*weights[i].as_f64().unwrap();
        max_error=max_error.max((result-C::new(value(&camera[i],0),value(&camera[i],1))).norm());
    }
    eprintln!("human release {} frames max {max_error:e}",seeds.len());
    assert!(max_error<1e-12);
}
