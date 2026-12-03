use std::collections::BTreeSet;

use runtime_core::choreography_routing::{Authored, Bounds, Composition, Coordinate, Unit};
use runtime_core::project_registry::{
    audio_rms_descriptors, dsp_parameter_id, instrument_descriptors, instrument_parameters,
    validate_parameters, AudioRmsSetting, EvaluationRate, InstrumentBinding, ParameterTarget,
};

#[test]
fn defaults_preserve_the_v1_render_pose_and_seed_has_one_lane_per_component() {
    let parameters = instrument_parameters([-0.732, 0.22]);
    validate_parameters(&parameters).unwrap();
    assert_eq!(parameters.len(), 9);
    assert_eq!(parameters[0].id, "camera.zoom");
    assert_eq!(parameters[1].id, "color.brightness");
    for (id, value) in [
        ("camera.zoom", 1.35),
        ("color.brightness", 0.4),
        ("camera.center_real", 0.0),
        ("camera.center_imag", 0.0),
        ("camera.rotation", 0.0),
        ("julia.seed_real", -0.732),
        ("julia.seed_imag", 0.22),
        ("color.palette_phase", 0.0),
        ("color.saturation", 1.0),
    ] {
        assert_eq!(
            parameters
                .iter()
                .find(|entry| entry.id == id)
                .unwrap()
                .authored,
            Authored::Constant { value },
        );
    }
}

#[test]
fn capability_validation_rejects_mislabeled_semantics_missing_and_duplicate_controls() {
    let original = instrument_parameters([-0.745, 0.186]);
    let mut changed = original.clone();
    changed[4].unit = Unit::Turns;
    assert!(validate_parameters(&changed)
        .unwrap_err()
        .contains("camera.rotation"));
    changed = original.clone();
    changed[4].composition = Composition::MultiplyOnePlus;
    assert!(validate_parameters(&changed).is_err());
    changed = original.clone();
    changed[0].edit_coordinate = Coordinate::Linear;
    assert!(validate_parameters(&changed).is_err());
    changed = original.clone();
    changed.pop();
    assert!(validate_parameters(&changed)
        .unwrap_err()
        .contains("color.saturation"));
    changed = original.clone();
    changed.push(original[0].clone());
    assert!(validate_parameters(&changed)
        .unwrap_err()
        .contains("duplicate"));
    changed = original;
    changed[8].id = "renderer.unimplemented".into();
    assert!(validate_parameters(&changed)
        .unwrap_err()
        .contains("unsupported"));
}

#[test]
fn descriptor_edits_allow_narrower_ranges_and_presentation_without_widening_capabilities() {
    let mut parameters = instrument_parameters([-0.745, 0.186]);
    parameters[2].label = "Pan across the Julia plane".into();
    parameters[2].bounds = Bounds {
        min: -0.5,
        max: 0.5,
    };
    parameters[2].automation_eligible = false;
    parameters[2].modulation_eligible = false;
    parameters.reverse();
    validate_parameters(&parameters).unwrap();
    let center = parameters
        .iter_mut()
        .find(|entry| entry.id == "camera.center_real")
        .unwrap();
    center.bounds.max = 65.0;
    assert!(validate_parameters(&parameters).is_err());
    let center = parameters
        .iter_mut()
        .find(|entry| entry.id == "camera.center_real")
        .unwrap();
    center.bounds.max = f64::INFINITY;
    assert!(validate_parameters(&parameters).is_err());
}

#[test]
fn unwrapped_angles_and_domain_specific_depth_units_are_explicit() {
    let registry = instrument_descriptors([-0.745, 0.186]);
    let rotation = registry
        .iter()
        .find(|entry| entry.id == "camera.rotation")
        .unwrap();
    let phase = registry
        .iter()
        .find(|entry| entry.id == "color.palette_phase")
        .unwrap();
    assert_eq!(rotation.unit, Unit::Radians);
    assert_eq!(phase.unit, Unit::Turns);
    assert_eq!(rotation.edit_coordinate, Coordinate::Linear);
    assert_eq!(phase.edit_coordinate, Coordinate::Linear);
    assert!(rotation.bounds.max >= 100.0 * std::f64::consts::TAU);
    assert!(phase.bounds.max >= 100.0);
    assert_eq!(rotation.route_depth_unit, Some(Unit::Radians));
    assert_eq!(phase.route_depth_unit, Some(Unit::Turns));
    assert_eq!(registry[0].route_depth_unit, Some(Unit::Unitless));
    assert_eq!(registry[1].route_depth_unit, Some(Unit::Unitless));
    assert_eq!(registry[5].route_depth_unit, Some(Unit::ComplexCoordinate));
    assert!(registry
        .iter()
        .all(|entry| entry.preferred_bounds.min >= entry.bounds.min
            && entry.preferred_bounds.max <= entry.bounds.max));
    let json = serde_json::to_value(&registry).unwrap();
    assert_eq!(json[4]["target"]["binding"], "camera_rotation");
    assert_eq!(
        rotation.target,
        ParameterTarget::Instrument {
            binding: InstrumentBinding::CameraRotation
        }
    );
}

#[test]
fn dsp_registry_distinguishes_automatable_sample_targets_from_static_window_state() {
    let first = audio_rms_descriptors("bass-rms");
    let second = audio_rms_descriptors("treble-rms");
    let all_ids: BTreeSet<_> = first.iter().chain(&second).map(|entry| &entry.id).collect();
    assert_eq!(all_ids.len(), 8);
    for entry in &first {
        assert_eq!(entry.owner, "bass-rms");
        assert!(!entry.modulation_eligible);
        assert_eq!(entry.route_depth_unit, None);
        assert!(entry.default >= entry.bounds.min && entry.default <= entry.bounds.max);
    }
    let low = &first[0];
    let high = &first[1];
    assert!(low.automation_eligible && high.automation_eligible);
    assert_eq!(low.rate, EvaluationRate::CanonicalAudioSample);
    assert_eq!(low.unit, Unit::Hertz);
    assert!(low.bounds.min > 28.0 && high.bounds.max < 5700.0);
    assert_eq!(first[2].rate, EvaluationRate::AudioObservation);
    let window = first
        .iter()
        .find(|entry| entry.id.ends_with("rms_window_seconds"))
        .unwrap();
    assert!(!window.automation_eligible);
    assert_eq!(window.rate, EvaluationRate::Preparation);
    assert_eq!(window.authoring_forms.len(), 1);
    assert_eq!(
        dsp_parameter_id("bass-rms", AudioRmsSetting::NormalizationGain),
        "bass-rms.dsp.normalization_gain",
    );
}
