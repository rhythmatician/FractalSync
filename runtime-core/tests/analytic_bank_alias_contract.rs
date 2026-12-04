#![cfg(feature = "experimental-analytic-band")]

#[allow(dead_code)]
#[path = "support/analytic_bank_alias_fixture.rs"]
mod fixture;

/// This is an intentionally unsafe *experiment*, not an expected engine fix:
/// a downstream filter must expose the alias already present in its input.
#[test]
fn squared_envelope_can_alias_linearly_resolved_parent_components() {
    let cases = fixture::evaluate().unwrap();
    assert_eq!(cases.len(), 4);
    for case in &cases {
        assert!(case.root_rate_divisible_by_parent_decimation);
        assert!(case.input_offsets_are_linear_nyquist_safe);
        assert!(case.parent.first_history_ready_seconds < f64::from(fixture::PRE_ROLL_SECONDS));
        // The stationary positive-branch oracle excludes small residual
        // negative-frequency images, which are present in the real replay.
        assert!(
            case.parent.largest_branch_complex_error < 0.0003,
            "{}",
            case.name
        );
        assert!(
            case.power.sampled_component_relative_complex_error < 0.002,
            "{}",
            case.name
        );
        assert!(
            case.power.sampled_component_phase_error_radians.abs() < 0.002,
            "{}",
            case.name
        );
        assert!(
            (case.power.measured_dc - case.power.expected_dc).abs() < 0.001,
            "{}",
            case.name
        );
        let child_40 = case
            .children
            .iter()
            .find(|child| child.center_hz == 40.0)
            .unwrap();
        for child in &case.children {
            assert!(child.first_history_ready_seconds < f64::from(fixture::PRE_ROLL_SECONDS));
            assert!(child.scored_samples > 0);
            if let Some(error) = child.relative_complex_error {
                assert!(
                    error < 0.002,
                    "{} child {}: {error}",
                    case.name,
                    child.center_hz
                );
                assert!(child.phase_error_radians.unwrap().abs() < 0.002);
            }
        }
        if case.parent_sample_rate == 200 {
            assert_eq!(case.parent_decimation, 240);
            assert_eq!(case.folded_signed_power_beat_hz, -40.0);
            assert_eq!(case.power.sampled_positive_frequency_hz, 40.0);
            assert!(!case.child_160hz_admissible);
            assert_eq!(case.children.len(), 1);
            assert!(!case.declared_stop_edge_below_parent_nyquist);
            assert!(case.physical_beat_nyquist_margin_hz < 0.0);
            assert!((case.power.energy_at_40hz_relative_to_physical_beat - 1.0).abs() < 0.004);
            assert!(child_40.measured_origin_aligned_mean.magnitude > 0.49);
            assert_eq!(child_40.inherited_nominal_pass_half_width_hz, 2.5);
            let physical = case
                .power
                .physical_160hz_positive_branch_prediction
                .complex();
            let sampled = case.power.expected_sampled_component.complex();
            assert!(
                (sampled - physical.conj()).norm() < 1e-14,
                "folding reverses the positive-frequency phase"
            );
        } else {
            assert_eq!(case.parent_decimation, 60);
            assert_eq!(case.folded_signed_power_beat_hz, 160.0);
            assert_eq!(case.power.sampled_positive_frequency_hz, 160.0);
            assert!(case.child_160hz_admissible);
            assert!(case.declared_stop_edge_below_parent_nyquist);
            assert!(case.squared_declared_stop_support_nyquist_margin_hz > 0.0);
            assert!(case.power.energy_at_40hz_relative_to_physical_beat < 1e-12);
            assert!(child_40.rms_relative_to_physical_beat < 10.0_f64.powf(-65.0 / 20.0));
            assert_eq!(child_40.inherited_nominal_pass_half_width_hz, 10.0);
            let child_160 = case
                .children
                .iter()
                .find(|child| child.center_hz == 160.0)
                .unwrap();
            assert!(child_160.measured_origin_aligned_mean.magnitude > 0.49);
        }
    }
}
