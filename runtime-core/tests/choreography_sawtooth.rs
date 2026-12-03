use runtime_core::choreography_bridge::BridgeEditWindow;
use runtime_core::choreography_sawtooth::{apply_sawtooth, SawtoothGain, SawtoothTrace};

#[test]
fn default_is_exact_and_edit_is_scoped_and_hash_bound() {
    let hash = "a".repeat(64);
    let trace = SawtoothTrace { version: 1, reference_sha256: hash.clone(), cycle_seconds: 1.0588215, offsets: vec![[0.02, -0.01]; 721] };
    let mut edit = SawtoothGain { gain: 1.0, reference_gain: 1.0, window: BridgeEditWindow { start: 443.0, end: 449.97, attack_seconds: 0.2, release_seconds: 0.2 } };
    let original = vec![[0.4; 10]; 30000];
    let mut frames = original.clone();
    apply_sawtooth(&mut frames, 60.0, &edit, None, "").unwrap();
    assert_eq!(frames, original);
    edit.gain = 2.0;
    assert!(apply_sawtooth(&mut frames, 60.0, &edit, Some(&trace), &"b".repeat(64)).is_err());
    apply_sawtooth(&mut frames, 60.0, &edit, Some(&trace), &hash).unwrap();
    assert_eq!(frames[26580], original[26580]);
    assert_ne!(frames[26700][0], original[26700][0]);
    assert_eq!(frames[27000], original[27000]);
    assert_eq!(frames[26700][4], original[26700][4]);
}

#[test]
fn recovered_studio_trace_changes_the_actual_finale_only() {
    let trace: SawtoothTrace = serde_json::from_str(include_str!("../../docs/research/lateralus/finale-sawtooth-recovered.json")).unwrap();
    let mut frames = vec![[0.0; 10]; 30000];
    let edit = SawtoothGain { gain: 0.0, reference_gain: 1.0, window: BridgeEditWindow { start: 449.97, end: 483.21, attack_seconds: 0.2, release_seconds: 0.2 } };
    apply_sawtooth(&mut frames, 60.0, &edit, Some(&trace), &trace.reference_sha256).unwrap();
    assert!(frames[27500][0].abs() + frames[27500][1].abs() > 0.001);
    assert_eq!(frames[26900], [0.0; 10]);
    assert_eq!(frames[29000], [0.0; 10]);
}
