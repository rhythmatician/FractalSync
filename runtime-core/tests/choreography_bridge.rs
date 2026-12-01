use runtime_core::choreography_bridge::{apply_bridge_breathing, BridgeGain, BridgeTrace};

fn recorded() -> Vec<[f64; 10]> {
    vec![[0.0, 0.0, 0.0, 0.0, 2.0, 0.2, 0.7, 0.6, 0.0, 0.0]; 9]
}
fn trace() -> BridgeTrace {
    BridgeTrace {
        version: 1,
        reference_sha256: "a".repeat(64),
        fps: 2.0,
        first_frame: 2,
        end_frame_exclusive: 8,
        zoom_adjustment_gain: 0.1,
        eighth_seconds: 0.5,
        old_breath_period_eighths: 2,
        entry_fade_seconds: 0.5,
        phase_at_frame: vec![0.0; 6],
    }
}
fn settings(gain: f64) -> BridgeGain {
    BridgeGain {
        gain,
        reference_gain: 0.1,
        release_seconds: 1.0,
        window: None,
    }
}
#[test]
fn leaving_the_recovered_gain_unchanged_preserves_every_frame_without_a_trace() {
    let source = recorded();
    assert_eq!(
        apply_bridge_breathing(&source, 2.0, &settings(0.1), None, "").unwrap(),
        source
    );
}
#[test]
fn changing_gain_replaces_only_the_recovered_contribution_and_preserves_other_fields() {
    let source = recorded();
    let changed = apply_bridge_breathing(
        &source,
        2.0,
        &settings(0.2),
        Some(&trace()),
        &"a".repeat(64),
    )
    .unwrap();
    // At time 1.5: CycleBank breath=1, original six-eighth breath=0.
    assert!((changed[3][4] - 2.1).abs() < 1e-12);
    assert_eq!(changed[0], source[0]);
    assert_eq!(changed[8], source[8]);
    assert_eq!(changed[3][0], source[3][0]);
    assert_eq!(changed[3][5], source[3][5]);
    // The user-edit contribution eases out at the verified interval's end.
    assert!((changed[7][4] - 2.05).abs() < 1e-12);
}
#[test]
fn changing_gain_requires_the_correct_recorded_reference_and_trace() {
    let source = recorded();
    assert!(apply_bridge_breathing(&source, 2.0, &settings(0.2), None, &"a".repeat(64)).is_err());
    assert!(apply_bridge_breathing(
        &source,
        2.0,
        &settings(0.2),
        Some(&trace()),
        &"b".repeat(64)
    )
    .is_err());
    assert!(apply_bridge_breathing(
        &source,
        3.0,
        &settings(0.2),
        Some(&trace()),
        &"a".repeat(64)
    )
    .is_err());
}
#[test]
fn invalid_trace_and_nonpositive_zoom_are_rejected() {
    let source = recorded();
    let mut broken = trace();
    broken.phase_at_frame.pop();
    assert!(
        apply_bridge_breathing(&source, 2.0, &settings(0.2), Some(&broken), &"a".repeat(64))
            .is_err()
    );
    assert!(apply_bridge_breathing(
        &source,
        2.0,
        &settings(-4.0),
        Some(&trace()),
        &"a".repeat(64)
    )
    .is_err());
}

#[test]
fn recovered_studio_trace_can_remove_the_verified_breath_without_changing_other_regions() {
    use std::path::Path;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let score: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join("docs/research/lateralus/choreography-snapshot.json")).unwrap(),
    )
    .unwrap();
    let raw = std::fs::read(root.join("docs/research/lateralus/bridge-cyclebank-recovered.json"))
        .unwrap();
    let trace: BridgeTrace = serde_json::from_slice(&raw).unwrap();
    let evidence: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    let frames: Vec<[f64; 10]> = serde_json::from_value(score["frames"].clone()).unwrap();
    let reference = trace.reference_sha256.clone();
    let changed = apply_bridge_breathing(
        &frames,
        60.0,
        &BridgeGain {
            gain: 0.0,
            reference_gain: 0.1,
            release_seconds: 0.5,
            window: None,
        },
        Some(&trace),
        &reference,
    )
    .unwrap();
    let base = evidence["pre_edit_zoom"].as_array().unwrap();
    // The last half second intentionally fades the edit out before the
    // unverified 6:10–6:12 camera transition.
    let checked_end = trace.end_frame_exclusive - 30;
    let max_error = (trace.first_frame..checked_end)
        .map(|i| (changed[i][4] - base[i - trace.first_frame].as_f64().unwrap()).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_error < 1e-12, "error {max_error}");
    assert_eq!(
        changed[trace.first_frame - 1],
        frames[trace.first_frame - 1]
    );
    assert_eq!(
        changed[trace.end_frame_exclusive],
        frames[trace.end_frame_exclusive]
    );
}

#[test]
fn scene_window_only_changes_the_selected_bridge_section() {
    use runtime_core::choreography_bridge::BridgeEditWindow;
    let source = recorded();
    let mut gain = settings(0.2);
    gain.window = Some(BridgeEditWindow {
        start: 1.5,
        end: 3.5,
        attack_seconds: 0.5,
        release_seconds: 0.5,
    });
    let changed =
        apply_bridge_breathing(&source, 2.0, &gain, Some(&trace()), &"a".repeat(64)).unwrap();
    assert_eq!(changed[3], source[3]);
    assert!((changed[5][4] - 2.1).abs() < 1e-12);
    assert_eq!(changed[7], source[7]);
}

#[test]
fn automation_document_compiles_the_recorded_bridge_gain_and_fails_closed_without_trace() {
    use runtime_core::choreography::{apply_automation_with_sources, Automation};
    let source = recorded();
    let plan = Automation {
        version: 1,
        reference_sha256: Some("a".repeat(64)),
        bands_sha256: None,
        audio_sha256: None,
        crossovers: None,
        bridge_breathing: vec![settings(0.2)],
        finale_sawtooth: vec![], verse2_path: None,
        special_cases: vec![],
        scenes: vec![],
    };
    assert!(apply_automation_with_sources(&source, 2.0, &plan, None, None, None).is_err());
    let changed =
        apply_automation_with_sources(&source, 2.0, &plan, None, None, Some(&trace())).unwrap();
    assert!((changed[3][4] - 2.1).abs() < 1e-12);
}

#[test]
fn bridge_sections_may_be_edited_in_any_order_but_must_not_overlap() {
    use runtime_core::choreography::{apply_automation_with_sources, Automation};
    use runtime_core::choreography_bridge::BridgeEditWindow;
    let source = recorded();
    let mut early = settings(0.2);
    early.window = Some(BridgeEditWindow {
        start: 1.0,
        end: 2.0,
        attack_seconds: 0.2,
        release_seconds: 0.2,
    });
    let mut late = settings(0.2);
    late.window = Some(BridgeEditWindow {
        start: 2.0,
        end: 4.0,
        attack_seconds: 0.2,
        release_seconds: 0.2,
    });
    let mut plan = Automation {
        version: 1,
        reference_sha256: Some("a".repeat(64)),
        bands_sha256: None,
        audio_sha256: None,
        crossovers: None,
        bridge_breathing: vec![late, early],
        finale_sawtooth: vec![], verse2_path: None,
        special_cases: vec![],
        scenes: vec![],
    };
    assert!(apply_automation_with_sources(&source, 2.0, &plan, None, None, Some(&trace())).is_ok());
    plan.bridge_breathing[0].window.as_mut().unwrap().start = 1.5;
    assert!(
        apply_automation_with_sources(&source, 2.0, &plan, None, None, Some(&trace())).is_err()
    );
}
