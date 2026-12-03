use std::collections::BTreeMap;

use runtime_core::project::{parse_json, CompiledProject, Project};
use runtime_core::project_landmark_camera::{candidates, Landmark, LandmarkCamera, Reference, ReferenceEvent};

fn event(id: &str, time: f64, duration: f64, target: Reference) -> ReferenceEvent {
    ReferenceEvent { id: id.into(), time_seconds: time, transition_seconds: duration, target }
}
const C: [f64; 2] = [-0.745, 0.186];

#[test]
fn supported_roots_keep_identity_and_project_to_the_center() {
    let root = Landmark::MarkedFixedPoint.sample(C).unwrap();
    let opposite = Landmark::MarkedOppositePreimage.sample(C).unwrap();
    assert_eq!(opposite.position, root.position.map(|x| -x));
    assert!(root.residual < 1e-12 && opposite.residual < 1e-12);
    let choices = candidates(C, root.position, 64.0, 0.7).unwrap();
    let choice = choices.iter().find(|c| c.landmark.id == Landmark::MarkedFixedPoint).unwrap();
    assert_eq!(choice.viewport_offset, [0.0, 0.0]);
    assert!(Landmark::MarkedFixedPoint.sample([0.0, 0.0]).is_err());
    assert!(Landmark::RehearsalPeriodTwo.sample(C).is_err());
    assert!(Landmark::RehearsalPeriodTwo.sample([-0.745, 0.113]).is_ok());
}

#[test]
fn latch_retarget_release_are_seekable_and_preserve_independent_framing() {
    let a = Landmark::MarkedFixedPoint.sample(C).unwrap().position;
    let b = Landmark::MarkedOppositePreimage.sample(C).unwrap().position;
    let mut track = LandmarkCamera::default();
    track.insert(event("latch", 1.0, 1.0, Reference::Landmark { landmark: Landmark::MarkedFixedPoint }), 6.0).unwrap();
    track.insert(event("retarget", 3.0, 1.0, Reference::Landmark { landmark: Landmark::MarkedOppositePreimage }), 6.0).unwrap();
    track.insert(event("release", 5.0, 1.0, Reference::Fixed { offset: b }), 6.0).unwrap();
    let framing = [0.1, -0.2];
    assert_eq!(track.evaluate(1.0, C, framing).unwrap().center, framing);
    assert_eq!(track.evaluate(2.0, C, framing).unwrap().reference_offset, a);
    assert_eq!(track.evaluate(3.0, C, framing).unwrap().reference_offset, a);
    assert_eq!(track.evaluate(4.0, C, framing).unwrap().reference_offset, b);
    assert_eq!(track.evaluate(5.0, C, framing).unwrap().reference_offset, b);
    let fixed = track.evaluate(6.0, [-0.746, 0.187], framing).unwrap();
    assert_eq!(fixed.reference_offset, b);
    assert_eq!(fixed.center, [b[0] + framing[0], b[1] + framing[1]]);
    assert_ne!(track.evaluate(2.0, [-0.746, 0.187], framing).unwrap().reference_offset, a);
    let prior = track.clone();
    assert!(track.insert(event("overlap", 1.5, 0.1, Reference::Fixed { offset: b }), 6.0).is_err());
    assert_eq!(track, prior);
    assert!(track.evaluate(2.0, [0.0,0.0], framing).is_err());
}

#[test]
fn native_frames_keep_framing_channels_and_saved_reference_distinct() {
    let mut project = Project::new("landmark-project", "Landmark camera", 5.0).unwrap();
    let old = CompiledProject::compile(project.clone()).unwrap();
    let original = old.evaluate(3.0, &BTreeMap::new()).unwrap();
    assert!(original.camera_tracking.is_none());
    let mut camera = LandmarkCamera::default();
    camera.insert(event("latch", 1.0, 1.0, Reference::Landmark { landmark: Landmark::MarkedFixedPoint }), 5.0).unwrap();
    project.landmark_camera = Some(camera);
    let reloaded = parse_json(&project.to_json().unwrap()).unwrap();
    assert_eq!(reloaded, project);
    let compiled = CompiledProject::compile(reloaded).unwrap();
    let frame = compiled.evaluate(3.0, &BTreeMap::new()).unwrap();
    assert_eq!(frame.parameters, original.parameters);
    assert_eq!(frame.parameter_stacks, original.parameter_stacks);
    let anchor = Landmark::MarkedFixedPoint.sample([frame.parameters["julia.seed_real"],frame.parameters["julia.seed_imag"]]).unwrap().position;
    assert_eq!(frame.camera_tracking.unwrap().center, anchor);
    let start = compiled.evaluate(1.0, &BTreeMap::new()).unwrap();
    assert_eq!(start.camera_tracking.unwrap().center, [0.0,0.0]);
    assert_eq!(compiled.evaluate(3.0, &BTreeMap::new()).unwrap(), compiled.evaluate(3.0, &BTreeMap::new()).unwrap());
}
