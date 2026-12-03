use num_complex::Complex64 as C;
use runtime_core::seeded_inverse_branch::{ContinuationError,ContinuationLimits,SeededInverseBranch};
use serde_json::Value;

fn c(v:&Value)->C { C::new(v[0].as_f64().unwrap(),v[1].as_f64().unwrap()) }
fn limits()->ContinuationLimits { ContinuationLimits { minimum_radicand:1e-5,minimum_choice_margin:1e-4,maximum_seed_step:0.04,maximum_initial_residual:1e-12 } }
fn state()->(C,Vec<C>) {
    let d:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/seeded-causal-spiral-assessment.json")).unwrap();
    (c(&d["first_seed"]),d["cached_initial_levels"].as_array().unwrap().iter().map(c).collect())
}
fn verify(seeds:&[Value], expected:&[Value]) {
    let (anchor,levels)=state();
    let mut processor=SeededInverseBranch::new(anchor,c(&seeds[0]),levels,limits()).unwrap();
    let mut max_error=0_f64;
    for (seed,target) in seeds.iter().zip(expected) {
        let value=processor.advance(c(seed)).unwrap();
        max_error=max_error.max((value.position-c(target)).norm());
    }
    eprintln!("{} frames, maximum error {max_error:e}",seeds.len());
    assert!(max_error<1e-11);
    processor.reset(anchor).unwrap();
    assert!((processor.advance(c(&seeds[0])).unwrap().position-c(&expected[0])).norm()<1e-11);
}
#[test]
fn original_and_perturbed_trajectories_match_offline_references() {
    let original:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/spiral-branch-landmark.json")).unwrap();
    verify(original["seeds"].as_array().unwrap(),original["landmark"].as_array().unwrap());
    let changed:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/seeded-causal-spiral-case.json")).unwrap();
    verify(changed["seeds"].as_array().unwrap(),changed["offline_landmark"].as_array().unwrap());
}
#[test]
fn mismatched_cache_bad_states_and_unsafe_updates_fail_closed() {
    let (anchor,levels)=state();
    assert_eq!(SeededInverseBranch::new(anchor,anchor+C::new(1e-8,0.),levels.clone(),limits()).unwrap_err(),ContinuationError::SeedMismatch);
    let mut bad=levels.clone();bad[1]+=C::new(0.1,0.);
    assert_eq!(SeededInverseBranch::new(anchor,anchor,bad,limits()).unwrap_err(),ContinuationError::InvalidInitialState);
    let mut p=SeededInverseBranch::new(anchor,anchor,levels.clone(),limits()).unwrap();
    assert_eq!(p.advance(anchor+C::new(0.2,0.)).unwrap_err(),ContinuationError::StepTooLarge);
    let after=p.advance(anchor).unwrap().position;
    let mut fresh=SeededInverseBranch::new(anchor,anchor,levels,limits()).unwrap();
    assert_eq!(after,fresh.advance(anchor).unwrap().position);
    assert_eq!(p.reset(anchor+C::new(1e-8,0.)).unwrap_err(),ContinuationError::SeedMismatch);
    let (_,levels)=state();
    let mut strict=limits(); strict.minimum_choice_margin=100.;
    let mut p=SeededInverseBranch::new(anchor,anchor,levels.clone(),strict).unwrap();
    assert_eq!(p.advance(anchor).unwrap_err(),ContinuationError::AmbiguousChoice);
    let mut strict=limits(); strict.minimum_radicand=100.;
    let mut p=SeededInverseBranch::new(anchor,anchor,levels,strict).unwrap();
    assert_eq!(p.advance(anchor).unwrap_err(),ContinuationError::BranchPoint);
}
