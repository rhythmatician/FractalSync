use runtime_core::choreography::{apply_automation, Automation};
use serde_json::{json, Value};

#[test]
fn fitted_reference_replays_exactly_and_edit_is_scene_scoped() {
    let score: Value = serde_json::from_str(include_str!(
        "../../docs/research/lateralus/choreography-snapshot.json"
    ))
    .unwrap();
    let fit: Value = serde_json::from_str(include_str!(
        "../../docs/research/lateralus/choreography-brightness-base-fits.json"
    ))
    .unwrap();
    let frames: Vec<[f64; 10]> = serde_json::from_value(score["frames"].clone()).unwrap();
    let scenes: Vec<Value> = fit["scenes"].as_array().unwrap().iter().map(|scene| {
        json!({"start":scene["start"], "end":scene["end"], "lanes":[{
            "parameter":"brightness", "interpolation":scene["interpolation"], "reference_interpolation":scene["reference_interpolation"],
            "keyframes":scene["keyframes"], "reference_keyframes":scene["reference_keyframes"], "routes":[]
        }]})
    }).collect();
    let mut plan: Automation =
        serde_json::from_value(json!({"version":1,"scenes":scenes})).unwrap();
    assert_eq!(apply_automation(&frames, 60., &plan, None).unwrap(), frames);
    plan.scenes[0].lanes[0].keyframes[0].value += 0.05;
    let changed = apply_automation(&frames, 60., &plan, None).unwrap();
    assert_ne!(changed[0][7], frames[0][7]);
    assert_eq!(changed[0][..7], frames[0][..7]);
    assert_eq!(changed[0][8..], frames[0][8..]);
    let next_scene_frame = (plan.scenes[1].start * 60.).ceil() as usize;
    assert_eq!(changed[next_scene_frame..], frames[next_scene_frame..]);
}
