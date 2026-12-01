use runtime_core::choreography::{apply_automation, Automation, Keyframe, Lane, Parameter, Scene};

#[test]
fn crossover_output_gain_scales_only_the_edited_stream_before_route_smoothing() {
    use runtime_core::choreography::apply_automation_with_retuned;
    let mut plan: Automation = serde_json::from_value(serde_json::json!({
        "version": 1,
        "crossovers": {"low_hz": {"keyframes": []}, "high_hz": {"keyframes": []},
            "low_gain": {"keyframes": [{"time": 0.0, "value": 1.0}]}},
        "scenes": [{"start": 0.0, "end": 2.5, "lanes": [{
            "parameter": "brightness", "keyframes": [],
            "routes": [{"source": "low_rms", "gain": 1.0,
                "reference_gain": 1.0, "smoothing": 0.5}]
        }]}]
    })).unwrap();
    let frames = score();
    let bands = vec![[1.0, 0.5, 0.25]; frames.len()];
    assert_eq!(apply_automation(&frames, 2.0, &plan, Some(&bands)).unwrap(), frames);
    plan.crossovers.as_mut().unwrap().low_gain.keyframes[0].value = 2.0;
    let changed = apply_automation(&frames, 2.0, &plan, Some(&bands)).unwrap();
    assert!((changed[1][7] - frames[1][7] - 0.5).abs() < 1e-12);
    let retuned = vec![[2.0, 0.5, 0.25]; frames.len()];
    let combined = apply_automation_with_retuned(&frames, 2.0, &plan, Some(&bands), Some(&retuned)).unwrap();
    assert!((combined[1][7] - frames[1][7] - 1.5).abs() < 1e-12);
    plan.crossovers.as_mut().unwrap().low_gain.keyframes[0].value = -1.0;
    assert!(apply_automation(&frames, 2.0, &plan, Some(&bands)).is_err());
}

fn score() -> Vec<[f64; 10]> {
    vec![[0.0, 0.0, 0.0, 0.0, 2.0, 0.2, 0.7, 0.6, 0.0, 0.0]; 5]
}

#[test]
fn unedited_recording_is_preserved_exactly() {
    let frames = score();
    let plan = Automation {
        version: 1,
        bridge_breathing: vec![],
        finale_sawtooth: vec![], verse2_path: None,
        reference_sha256: None,
        bands_sha256: None,
        audio_sha256: None,
        crossovers: None,
        special_cases: vec![],
        scenes: vec![],
    };
    assert_eq!(apply_automation(&frames, 2.0, &plan, None).unwrap(), frames);
}

#[test]
fn user_can_edit_zoom_within_a_scene_without_affecting_other_controls() {
    let frames = score();
    let plan = Automation {
        version: 1,
        bridge_breathing: vec![],
        finale_sawtooth: vec![], verse2_path: None,
        reference_sha256: None,
        bands_sha256: None,
        audio_sha256: None,
        crossovers: None,
        special_cases: vec![],
        scenes: vec![Scene {
            start: 0.5,
            end: 2.0,
            lanes: vec![Lane {
                parameter: Parameter::Zoom,
                interpolation: Default::default(),
                reference_interpolation: None,
                reference_keyframes: vec![],
                carry_after: false,
                routes: vec![],
                keyframes: vec![
                    Keyframe {
                        time: 0.5,
                        value: 1.0,
                    },
                    Keyframe {
                        time: 1.5,
                        value: 3.0,
                    },
                ],
            }],
        }],
    };
    let result = apply_automation(&frames, 2.0, &plan, None).unwrap();
    assert_eq!(
        result.iter().map(|f| f[4]).collect::<Vec<_>>(),
        vec![2.0, 3.0, 4.0, 5.0, 2.0]
    );
    assert!(result.iter().all(|f| f[0] == 0.0 && f[5] == 0.2));
}

#[test]
fn rejects_out_of_order_keyframes() {
    let plan = Automation {
        version: 1,
        bridge_breathing: vec![],
        finale_sawtooth: vec![], verse2_path: None,
        reference_sha256: None,
        bands_sha256: None,
        audio_sha256: None,
        crossovers: None,
        special_cases: vec![],
        scenes: vec![Scene {
            start: 0.0,
            end: 2.0,
            lanes: vec![Lane {
                parameter: Parameter::Zoom,
                interpolation: Default::default(),
                reference_interpolation: None,
                reference_keyframes: vec![],
                carry_after: false,
                routes: vec![],
                keyframes: vec![
                    Keyframe {
                        time: 1.0,
                        value: 2.0,
                    },
                    Keyframe {
                        time: 0.5,
                        value: 3.0,
                    },
                ],
            }],
        }],
    };
    assert!(apply_automation(&score(), 2.0, &plan, None).is_err());
}

#[test]
fn low_rms_gain_is_added_to_recorded_zoom() {
    use runtime_core::choreography::{Route, Source};
    let plan = Automation {
        version: 1,
        bridge_breathing: vec![],
        finale_sawtooth: vec![], verse2_path: None,
        reference_sha256: None,
        bands_sha256: None,
        audio_sha256: None,
        crossovers: None,
        special_cases: vec![],
        scenes: vec![Scene {
            start: 0.0,
            end: 2.0,
            lanes: vec![Lane {
                parameter: Parameter::Zoom,
                interpolation: Default::default(),
                reference_interpolation: None,
                reference_keyframes: vec![],
                carry_after: false,
                keyframes: vec![],
                routes: vec![Route {
                    source: Source::LowRms,
                    gain: 2.0,
                    reference_gain: 0.0,
                    center: 0.0,
                    smoothing: None,
                    window: None,
                }],
            }],
        }],
    };
    let bands = vec![[0.25, 0.0, 0.0]; 5];
    let result = apply_automation(&score(), 2.0, &plan, Some(&bands)).unwrap();
    assert_eq!(result[0][4], 2.5);
    assert_eq!(result[4][4], 2.0);
    assert!(apply_automation(&score(), 2.0, &plan, None).is_err());
}

#[test]
fn recovered_gain_preserves_reference_until_user_changes_it() {
    use runtime_core::choreography::{Route, Source};
    let mut plan = Automation {
        version: 1,
        bridge_breathing: vec![],
        finale_sawtooth: vec![], verse2_path: None,
        reference_sha256: None,
        bands_sha256: None,
        audio_sha256: None,
        crossovers: None,
        special_cases: vec![],
        scenes: vec![Scene {
            start: 0.0,
            end: 2.0,
            lanes: vec![Lane {
                parameter: Parameter::Zoom,
                interpolation: Default::default(),
                reference_interpolation: None,
                reference_keyframes: vec![],
                carry_after: false,
                keyframes: vec![],
                routes: vec![Route {
                    source: Source::LowRms,
                    gain: 2.0,
                    reference_gain: 2.0,
                    center: 0.0,
                    smoothing: None,
                    window: None,
                }],
            }],
        }],
    };
    assert_eq!(
        apply_automation(&score(), 2.0, &plan, None).unwrap(),
        score()
    );
    plan.scenes[0].lanes[0].routes[0].gain = 3.0;
    let bands = vec![[0.25, 0.0, 0.0]; 5];
    let result = apply_automation(&score(), 2.0, &plan, Some(&bands)).unwrap();
    assert_eq!(result[0][4], 2.25);
}

#[test]
fn recovered_route_uses_its_full_audio_history_and_only_changes_its_window() {
    use runtime_core::choreography::{Route, Source, Window};
    let mut plan = Automation {
        version: 1,
        bridge_breathing: vec![],
        finale_sawtooth: vec![], verse2_path: None,
        reference_sha256: None,
        bands_sha256: None,
        audio_sha256: None,
        crossovers: None,
        special_cases: vec![],
        scenes: vec![Scene {
            start: 0.0,
            end: 2.5,
            lanes: vec![Lane {
                parameter: Parameter::SeedReal,
                interpolation: Default::default(),
                reference_interpolation: None,
                reference_keyframes: vec![],
                carry_after: false,
                keyframes: vec![],
                routes: vec![Route {
                    source: Source::LowRms,
                    gain: 2.0,
                    reference_gain: 1.0,
                    center: 0.0,
                    smoothing: Some(0.5),
                    window: Some(Window {
                        start: 0.0,
                        attack: 0.5,
                        release_start: 1.5,
                        end: 2.0,
                    }),
                }],
            }],
        }],
    };
    let bands = vec![[1.0, 0.0, 0.0]; 5];
    let result = apply_automation(&score(), 2.0, &plan, Some(&bands)).unwrap();
    assert_eq!(result[0][0], 0.0);
    assert_eq!(result[1][0], 0.5);
    assert_eq!(result[2][0], 0.75);
    assert_eq!(result[4][0], 0.0);
    plan.scenes[0].lanes[0].routes[0].gain = 1.0;
    assert_eq!(
        apply_automation(&score(), 2.0, &plan, None).unwrap(),
        score()
    );
}

#[test]
fn rejects_scenes_outside_recording() {
    let plan = Automation {
        version: 1,
        bridge_breathing: vec![],
        finale_sawtooth: vec![], verse2_path: None,
        reference_sha256: None,
        bands_sha256: None,
        audio_sha256: None,
        crossovers: None,
        special_cases: vec![],
        scenes: vec![Scene {
            start: 2.0,
            end: 3.0,
            lanes: vec![],
        }],
    };
    assert!(apply_automation(&score(), 2.0, &plan, None).is_err());
}

#[test]
fn rejects_non_finite_routed_results() {
    use runtime_core::choreography::{Route, Source};
    let plan = Automation {
        version: 1,
        bridge_breathing: vec![],
        finale_sawtooth: vec![], verse2_path: None,
        reference_sha256: None,
        bands_sha256: None,
        audio_sha256: None,
        crossovers: None,
        special_cases: vec![],
        scenes: vec![Scene {
            start: 0.0,
            end: 2.0,
            lanes: vec![Lane {
                parameter: Parameter::SeedReal,
                interpolation: Default::default(),
                reference_interpolation: None,
                reference_keyframes: vec![],
                carry_after: false,
                keyframes: vec![],
                routes: vec![Route {
                    source: Source::LowRms,
                    gain: f64::MAX,
                    reference_gain: 0.0,
                    center: 0.0,
                    smoothing: None,
                    window: None,
                }],
            }],
        }],
    };
    let bands = vec![[f64::MAX, 0.0, 0.0]; 5];
    assert!(apply_automation(&score(), 2.0, &plan, Some(&bands)).is_err());
}

#[test]
fn smooth_interpolation_eases_between_user_keyframes() {
    use runtime_core::choreography::Interpolation;
    let plan = Automation {
        version: 1,
        bridge_breathing: vec![],
        finale_sawtooth: vec![], verse2_path: None,
        reference_sha256: None,
        bands_sha256: None,
        audio_sha256: None,
        crossovers: None,
        special_cases: vec![],
        scenes: vec![Scene {
            start: 0.0,
            end: 1.25,
            lanes: vec![Lane {
                parameter: Parameter::Brightness,
                interpolation: Interpolation::Smooth,
                reference_interpolation: None,
                reference_keyframes: vec![],
                carry_after: false,
                routes: vec![],
                keyframes: vec![
                    Keyframe {
                        time: 0.0,
                        value: 0.0,
                    },
                    Keyframe {
                        time: 1.0,
                        value: 1.0,
                    },
                ],
            }],
        }],
    };
    let output = apply_automation(&score(), 4.0, &plan, None).unwrap();
    assert!((output[1][7] - 0.670556640625).abs() < 1e-12);
    assert!((output[2][7] - 1.1).abs() < 1e-12);
}

#[test]
fn recovered_palette_sweep_stays_continuous_after_its_scene() {
    use runtime_core::choreography::Interpolation;
    let mut plan = Automation {
        version: 1,
        bridge_breathing: vec![],
        finale_sawtooth: vec![], verse2_path: None,
        reference_sha256: None,
        bands_sha256: None,
        audio_sha256: None,
        crossovers: None,
        special_cases: vec![],
        scenes: vec![Scene {
            start: 0.5,
            end: 1.5,
            lanes: vec![Lane {
                parameter: Parameter::PalettePhase,
                interpolation: Interpolation::Smooth,
                reference_interpolation: None,
                keyframes: vec![
                    Keyframe {
                        time: 0.5,
                        value: 0.0,
                    },
                    Keyframe {
                        time: 1.5,
                        value: 2.5,
                    },
                ],
                reference_keyframes: vec![
                    Keyframe {
                        time: 0.5,
                        value: 0.0,
                    },
                    Keyframe {
                        time: 1.5,
                        value: 2.5,
                    },
                ],
                carry_after: true,
                routes: vec![],
            }],
        }],
    };
    assert_eq!(
        apply_automation(&score(), 2.0, &plan, None).unwrap(),
        score()
    );
    plan.scenes[0].lanes[0].keyframes[1].value = 3.5;
    let result = apply_automation(&score(), 2.0, &plan, None).unwrap();
    assert!((result[2][5] - 0.7).abs() < 1e-12);
    assert!((result[3][5] - 1.2).abs() < 1e-12);
    assert!((result[4][5] - 1.2).abs() < 1e-12);
}

#[test]
fn changing_recovered_curve_interpolation_keeps_original_reference_interpolation() {
    use runtime_core::choreography::Interpolation;
    let keys = vec![
        Keyframe {
            time: 0.0,
            value: 0.0,
        },
        Keyframe {
            time: 1.0,
            value: 1.0,
        },
    ];
    let plan = Automation {
        version: 1,
        bridge_breathing: vec![],
        finale_sawtooth: vec![], verse2_path: None,
        reference_sha256: None,
        bands_sha256: None,
        audio_sha256: None,
        crossovers: None,
        special_cases: vec![],
        scenes: vec![Scene {
            start: 0.0,
            end: 1.25,
            lanes: vec![Lane {
                parameter: Parameter::Brightness,
                interpolation: Interpolation::Linear,
                reference_interpolation: Some(Interpolation::Smooth),
                keyframes: keys.clone(),
                reference_keyframes: keys,
                carry_after: false,
                routes: vec![],
            }],
        }],
    };
    let result = apply_automation(&score(), 4.0, &plan, None).unwrap();
    assert!((result[1][7] - (0.6 + 0.25 - 0.070556640625)).abs() < 1e-12);
}

#[test]
fn changing_crossover_alters_recovered_route_even_at_original_gain() {
    use runtime_core::choreography::{apply_automation_with_retuned, Route, Source};
    let plan = Automation {
        version: 1,
        bridge_breathing: vec![],
        finale_sawtooth: vec![], verse2_path: None,
        reference_sha256: None,
        bands_sha256: None,
        audio_sha256: None,
        crossovers: None,
        special_cases: vec![],
        scenes: vec![Scene {
            start: 0.0,
            end: 2.0,
            lanes: vec![Lane {
                parameter: Parameter::Zoom,
                interpolation: Default::default(),
                reference_interpolation: None,
                keyframes: vec![],
                reference_keyframes: vec![],
                carry_after: false,
                routes: vec![Route {
                    source: Source::LowRms,
                    gain: 2.0,
                    reference_gain: 2.0,
                    center: 0.0,
                    smoothing: None,
                    window: None,
                }],
            }],
        }],
    };
    let original = vec![[0.25, 0.0, 0.0]; 5];
    let retuned = vec![[0.5, 0.0, 0.0]; 5];
    let result =
        apply_automation_with_retuned(&score(), 2.0, &plan, Some(&original), Some(&retuned))
            .unwrap();
    assert_eq!(result[0][4], 2.5);
    assert_eq!(result[4][4], 2.0);
    assert_eq!(
        apply_automation_with_retuned(&score(), 2.0, &plan, Some(&original), Some(&original))
            .unwrap(),
        score()
    );
}

#[test]
fn crossover_curves_are_song_wide_and_reject_crossed_frequencies() {
    use runtime_core::choreography::{
        crossover_targets, CrossoverAutomation, FrequencyLane, Interpolation,
    };
    let mut plan = Automation {
        version: 1,
        bridge_breathing: vec![],
        finale_sawtooth: vec![], verse2_path: None,
        reference_sha256: None,
        bands_sha256: None,
        audio_sha256: None,
        crossovers: Some(CrossoverAutomation {
            low_gain: FrequencyLane::default(),
            mid_gain: FrequencyLane::default(),
            high_gain: FrequencyLane::default(),
            low_hz: FrequencyLane {
                interpolation: Interpolation::Linear,
                keyframes: vec![],
            },
            high_hz: FrequencyLane {
                interpolation: Interpolation::Linear,
                keyframes: vec![],
            },
        }),
        special_cases: vec![],
        scenes: vec![],
    };
    assert!(crossover_targets(&plan, 2.0, 5, 48000.0).unwrap().is_none());
    plan.crossovers.as_mut().unwrap().low_hz.keyframes = vec![Keyframe {
        time: 0.5,
        value: 400.0,
    }];
    let values = crossover_targets(&plan, 2.0, 5, 48000.0).unwrap().unwrap();
    assert!(values.iter().all(|v| *v == [400.0, 1600.0]));
    plan.crossovers.as_mut().unwrap().low_hz.keyframes[0].value = 2000.0;
    assert!(crossover_targets(&plan, 2.0, 5, 48000.0).is_err());
}
