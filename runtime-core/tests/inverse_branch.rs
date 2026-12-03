use runtime_core::inverse_branch::{inverse_branch_path,InvalidBranchPath};
use num_complex::Complex64 as C;
use serde_json::Value;

fn complex(v:&Value)->C { C::new(v[0].as_f64().unwrap(),v[1].as_f64().unwrap()) }

#[test]
fn original_spiral_branch_matches_recorded_offline_trajectory() {
    let data:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/spiral-branch-landmark.json")).unwrap();
    let seeds:Vec<_>=data["seeds"].as_array().unwrap().iter().map(complex).collect();
    let expected:Vec<_>=data["landmark"].as_array().unwrap().iter().map(complex).collect();
    let signs:Vec<_>=data["signs"].as_array().unwrap().iter().map(|v|v.as_i64().unwrap() as i8).collect();
    let result=inverse_branch_path(complex(&data["anchor"]),&seeds,&signs,1e-10).unwrap();
    let max=result.iter().zip(&expected).map(|(a,b)|(*a-*b).norm()).fold(0_f64,f64::max);
    eprintln!("{} frames, {} branches, maximum landmark error {max:e}",result.len(),signs.len());
    assert_eq!(result.len(),expected.len());
    assert!(max<1e-10);
}

#[test]
fn rejects_ambiguous_or_invalid_input() {
    assert_eq!(inverse_branch_path(C::new(0.,0.),&[C::new(0.,0.)],&[0],1e-8).unwrap_err(),InvalidBranchPath::InvalidSign);
    assert_eq!(inverse_branch_path(C::new(f64::NAN,0.),&[],&[],1e-8).unwrap_err(),InvalidBranchPath::NonFinite);
    assert_eq!(inverse_branch_path(C::new(0.,0.),&[C::new(0.,0.)],&[1],100.).unwrap_err(),InvalidBranchPath::BranchPoint);
}
