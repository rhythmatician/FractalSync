use runtime_core::choreography::{apply_automation, crossover_targets, Automation};
use serde_json::json;

#[test]
fn quintic_fade_uses_sparse_nodes_and_preserves_hold() {
    let plan: Automation = serde_json::from_value(json!({"version":1,"scenes":[{
        "start":0.0,"end":3.0,"lanes":[{"parameter":"brightness","interpolation":"quintic",
        "keyframes":[{"time":0.0,"value":0.0},{"time":1.0,"value":0.4},{"time":2.0,"value":0.4},{"time":3.0,"value":0.4}],"routes":[]}]}
    ]})).unwrap();
    let frames = vec![[0.1; 10]; 180];
    let out = apply_automation(&frames, 60., &plan, None).unwrap();
    assert!((out[15][7] - (0.1 + 0.4 * 0.103515625)).abs() < 1e-12);
    assert!((out[30][7] - 0.3).abs() < 1e-12);
    assert!((out[75][7] - 0.5).abs() < 1e-12);
}

#[test]
fn unchanged_quintic_reference_is_bit_exact() {
    let keys = json!([{"time":0.0,"value":0.0},{"time":1.0,"value":0.4},{"time":3.0,"value":0.4}]);
    let plan: Automation = serde_json::from_value(json!({"version":1,"scenes":[{
        "start":0.0,"end":3.0,"lanes":[{"parameter":"brightness","interpolation":"quintic",
        "reference_interpolation":"quintic","keyframes":keys,"reference_keyframes":keys,"routes":[]}]}
    ]}))
    .unwrap();
    let frames = vec![[0.1; 10]; 180];
    assert_eq!(apply_automation(&frames, 60., &plan, None).unwrap(), frames);
}

#[test]
fn quintic_crossover_uses_the_same_ease_as_preview_lanes() {
    let plan: Automation = serde_json::from_value(json!({"version":1,"scenes":[],"crossovers":{
        "low_hz":{"interpolation":"quintic","keyframes":[{"time":0.0,"value":180.0},{"time":1.0,"value":220.0}]},
        "high_hz":{"keyframes":[]}
    }})).unwrap();
    let targets = crossover_targets(&plan, 60., 120, 48_000.)
        .unwrap()
        .unwrap();
    assert!((targets[15][0] - (180. + 40. * 0.103515625)).abs() < 1e-12);
    assert_eq!(targets[15][1], 1600.);
}
