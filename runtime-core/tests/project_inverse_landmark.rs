use num_complex::Complex64;
use runtime_core::project_inverse_landmark::{catalog, InverseBranch, MAX_CANDIDATES, MAX_DEPTH};
use runtime_core::project_landmark_camera::{Landmark, LandmarkCamera, Reference, ReferenceEvent};
use runtime_core::project::{CompiledProject, Project, parse_json};
use std::collections::BTreeMap;

const C: [f64; 2] = [-0.745, 0.186];

fn selected_branch() -> InverseBranch {
    let result = catalog(C, [0.0,0.0], 1.35, 0.0, 1000, 500).unwrap();
    assert!(!result.candidates.is_empty());
    result.candidates[0].branch
}

#[test]
fn generated_branches_are_preimages_and_reconstruct_exactly_from_saved_words() {
    let result = catalog(C, [0.0,0.0], 1.35, 0.0, 1000, 500).unwrap();
    assert!(!result.candidates.is_empty());
    assert!(result.candidates.len() <= MAX_CANDIDATES);
    for candidate in result.candidates {
        let encoded = serde_json::to_string(&candidate.branch).unwrap();
        let branch: InverseBranch = serde_json::from_str(&encoded).unwrap();
        let sample = branch.sample(C).unwrap();
        assert_eq!(sample.position,candidate.position);
        let c = Complex64::new(C[0],C[1]);
        let mut p = Complex64::new(sample.position[0],sample.position[1]);
        for _ in 0..branch.depth { p = p*p+c; }
        let anchor = branch.anchor.sample(C).unwrap().position;
        assert!((p-Complex64::new(anchor[0],anchor[1])).norm()<1e-8);
    }
}

#[test]
fn zoom_changes_depth_and_catalog_is_visible_bounded_and_deterministic() {
    let wide = catalog(C, [0.0,0.0], 1.0, 0.0, 900, 450).unwrap();
    let center = selected_branch().sample(C).unwrap().position;
    let deep = catalog(C, center, 64.0, 0.4, 900, 450).unwrap();
    assert!(deep.depth_limit > wide.depth_limit && deep.depth_limit <= MAX_DEPTH);
    assert!(deep.examined <= 2*(1usize<<MAX_DEPTH));
    assert!(deep.candidates.len()<=MAX_CANDIDATES);
    assert_eq!(deep,catalog(C,center,64.0,0.4,900,450).unwrap());
    for (i,a) in deep.candidates.iter().enumerate() {
        assert!(a.viewport_offset[0].abs()<=1.0 && a.viewport_offset[1].abs()<=0.5);
        for b in &deep.candidates[..i] {
            assert!((a.viewport_offset[0]-b.viewport_offset[0]).hypot(a.viewport_offset[1]-b.viewport_offset[1])*450.0>=20.0);
        }
    }
    assert!(catalog(C,center,64.0,0.4,0,450).is_err());
}

#[test]
fn branch_identity_does_not_depend_on_seek_order_and_invalid_disks_fail() {
    let branch=selected_branch();
    let c1=[C[0]-1e-7,C[1]+1e-7];
    let c2=[C[0]+2e-7,C[1]-1e-7];
    let s1=branch.sample(c1).unwrap();
    let s2=branch.sample(c2).unwrap();
    assert_ne!(s1.position,s2.position);
    assert_eq!(branch.sample(c1).unwrap(),s1);
    assert!(branch.sample([0.25,0.0]).is_err());
    assert!(InverseBranch {depth:0,..branch}.sample(C).is_err());
    assert!(InverseBranch {word:u16::MAX,..branch}.sample(C).is_err());
    assert!(InverseBranch {anchor:Landmark::RehearsalPeriodTwo,..branch}.sample(C).is_err());
}

#[test]
fn native_frame_and_saved_reference_use_identical_branch() {
    let mut project=Project::new("inverse","Inverse catalog",4.0).unwrap();
    let compiled=CompiledProject::compile(project.clone()).unwrap();
    let frame=compiled.evaluate(0.0,&BTreeMap::new()).unwrap();
    let c=[frame.parameters["julia.seed_real"],frame.parameters["julia.seed_imag"]];
    let branch=catalog(c,[0.0,0.0],1.35,0.0,1000,500).unwrap().candidates[0].branch;
    let mut track=LandmarkCamera::default();
    track.insert(ReferenceEvent{id:"inverse-latch".into(),time_seconds:1.0,transition_seconds:0.5,
        target:Reference::InverseBranch{branch}},4.0).unwrap();
    project.landmark_camera=Some(track);
    let saved=project.to_json().unwrap();
    let reopened=parse_json(&saved).unwrap();
    assert_eq!(reopened,project);
    let compiled=CompiledProject::compile(reopened).unwrap();
    let f=compiled.evaluate(3.0,&BTreeMap::new()).unwrap();
    assert_eq!(f.camera_tracking.unwrap().center,branch.sample(c).unwrap().position);
    assert_eq!(compiled.evaluate(1.0,&BTreeMap::new()).unwrap().camera_tracking.unwrap().center,[0.0,0.0]);
}
