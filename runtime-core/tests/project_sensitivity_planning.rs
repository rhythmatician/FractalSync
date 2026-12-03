#[cfg(feature = "experimental-sensitivity-atlas")]
#[path = "support/legacy_map.rs"]
mod legacy_map;

use runtime_core::project_map_path::{
    CompiledMapPath, MapNode, MapPath, PlanningSensitivityMetric, PlanningSensitivityPolicy,
};

const PROVIDER: &str = "experimental-quartic-response-field/1;conformal";

fn metric(epsilon: f64) -> PlanningSensitivityMetric {
    PlanningSensitivityMetric {
        provider_version: PROVIDER.into(),
        epsilon,
        policy: PlanningSensitivityPolicy::OperationalContinuation,
    }
}

fn stopped_path(from: [f64; 2], to: [f64; 2]) -> MapPath {
    let mut path = MapPath::constant(from);
    path.geometry.sensitivity_metric = Some(metric(0.5));
    path.nodes.push(MapNode {
        id: "end".into(),
        time: 2.0,
        c: to,
        jets: None,
        incoming: None,
        outgoing: None,
    });
    path
}

#[test]
fn serialization_is_explicit_and_legacy_shape_is_unchanged() {
    let mut path = stopped_path([-1.85, 0.0], [-1.65, 0.0]);
    let value = serde_json::to_value(&path).unwrap();
    assert_eq!(value["geometry"]["sensitivity_metric"]["provider_version"], PROVIDER);
    assert_eq!(value["geometry"]["sensitivity_metric"]["policy"], "operational_continuation");
    assert_eq!(serde_json::from_value::<MapPath>(value.clone()).unwrap(), path);
    let mut invalid = value;
    invalid["geometry"]["sensitivity_metric"]["policy"] = serde_json::json!("require_atlas");
    assert!(serde_json::from_value::<MapPath>(invalid).is_err());
    path.geometry.sensitivity_metric = None;
    assert!(serde_json::to_value(&path).unwrap()["geometry"].get("sensitivity_metric").is_none());
}

#[cfg(not(feature = "experimental-sensitivity-atlas"))]
#[test]
fn explicit_selection_refuses_without_feature_even_for_a_hold() {
    let mut path = MapPath::constant([-1.7, 0.0]);
    path.geometry.sensitivity_metric = Some(metric(0.5));
    assert!(CompiledMapPath::compile(&path, 2.0).unwrap_err().contains("experimental-sensitivity-atlas"));
}

#[cfg(feature = "experimental-sensitivity-atlas")]
mod enabled {
    use super::*;
    use num_complex::Complex64;
    use runtime_core::distance_field::{global_test_mutex, load_builtin_distance_field};
    use runtime_core::geometry_provider::{query_quartic_sensitivity_metric, SensitivityMetricPolicy};
    use runtime_core::project_map_path::{MapControlPoint, MapJets};
    use runtime_core::project_transport::{AutomationClock, TempoChange};
    use runtime_core::project_scale_twist_path::ScaleTwistPath;
    use runtime_core::project::{CompiledProject, Project};
    use std::collections::BTreeMap;

    fn gain(c: [f64; 2], epsilon: f64) -> f64 {
        query_quartic_sensitivity_metric(Complex64::new(c[0], c[1]), epsilon,
            SensitivityMetricPolicy::OperationalContinuation).unwrap().metric[0][0].sqrt()
    }

    #[test]
    fn real_geodesic_uses_intrinsic_pacing_with_exact_clock_anchors() {
        let _lock = global_test_mutex().lock().unwrap_or_else(|p| p.into_inner());
        load_builtin_distance_field("mandelbrot_default").unwrap();
        let path = stopped_path([-1.85, 0.0], [-1.65, 0.0]);
        let compiled = CompiledMapPath::compile(&path, 2.0).unwrap();
        assert_eq!(compiled.evaluate(0.0).unwrap(), path.nodes[0].c);
        assert_eq!(compiled.evaluate(2.0).unwrap(), path.nodes[1].c);
        for time in [0.0, 2.0] {
            let jet = compiled.coordinate_jet(time).unwrap();
            assert!(jet.iter().all(|axis| axis[1..] == [0.0; 3]));
        }
        // Independent quadrature of exp(h) along the real interval (see note).
        let mid = compiled.evaluate(1.0).unwrap();
        assert!((mid[0] - (-1.7606298144710595)).abs() < 3e-6, "{mid:?}");
        assert!(mid[1].abs() < 1e-10);
        let expected_length = 0.16176461026603825;
        for t in [0.4_f64, 0.7, 1.0, 1.3, 1.6] {
            let jet = compiled.coordinate_jet(t).unwrap();
            let u = t / 2.0;
            let timing_rate = 140.0 * u.powi(3) * (1.0-u).powi(3) / 2.0;
            let actual_speed = gain([jet[0][0], jet[1][0]], 0.5) * jet[0][1].hypot(jet[1][1]);
            assert!((actual_speed / timing_rate - expected_length).abs() < 3e-5);
        }
        let d = &compiled.diagnostics()[0];
        assert_eq!(d.provider_version, PROVIDER);
        assert!(!d.raster_bridge);
        assert_eq!(d.unresolved_samples, 0);
        let reused = CompiledMapPath::compile_reusing(&path, 2.0, Some(&compiled)).unwrap();
        assert!(reused.diagnostics()[0].reused);
        let mut changed = path.clone();
        changed.geometry.sensitivity_metric = Some(metric(1.0));
        let other = CompiledMapPath::compile_reusing(&changed, 2.0, Some(&compiled)).unwrap();
        assert!(!other.diagnostics()[0].reused);
        assert!((other.evaluate(1.0).unwrap()[0] - mid[0]).abs() > 0.001);
        assert_eq!(other.evaluate(2.0).unwrap(), path.nodes[1].c);
    }

    #[test]
    fn off_axis_geodesic_bends_and_preserves_arrival() {
        let _lock = global_test_mutex().lock().unwrap_or_else(|p| p.into_inner());
        load_builtin_distance_field("mandelbrot_default").unwrap();
        let path = stopped_path([-1.7, -0.075], [-1.7, 0.075]);
        let compiled = CompiledMapPath::compile(&path, 2.0).unwrap();
        let mid = compiled.evaluate(1.0).unwrap();
        assert!((mid[0] + 1.7).abs() > 1e-4, "{mid:?}");
        assert!(mid[1].abs() < 2e-6);
        assert_eq!(compiled.evaluate(2.0).unwrap(), path.nodes[1].c);
    }

    #[test]
    fn native_scale_twist_control_polygon_uses_the_same_metric_and_clock() {
        let _lock = global_test_mutex().lock().unwrap_or_else(|p| p.into_inner());
        load_builtin_distance_field("mandelbrot_default").unwrap();
        // Small off-axis span in the chart's existing domain. Collapsed
        // endpoint handles specify rests, and unequal handle times shape pace.
        let a = [-1.1, 0.15];
        let end = [-1.105, 0.154];
        let mut map = MapPath::constant_bezier(a);
        map.geometry.sensitivity_metric = Some(metric(0.5));
        map.nodes[0].outgoing = Some(MapControlPoint { time: 0.4, c: a });
        map.nodes.push(MapNode {
            id: "arrival".into(), time: 2.0, c: end, jets: None,
            incoming: Some(MapControlPoint { time: 1.4, c: end }), outgoing: None,
        });
        map.time_coordinate = AutomationClock::ScoreQuarterNotes;
        let coordinates = ScaleTwistPath::from_map_path(&map).unwrap();
        let derived = coordinates.to_map_path().unwrap();
        let direct = CompiledMapPath::compile(&derived, 2.0).unwrap();
        assert!(direct.diagnostics().iter().all(|d| d.provider_version == PROVIDER && !d.raster_bridge));
        let mut project = Project::new("sensitivity-native", "Sensitivity planning", 1.0).unwrap();
        project.instrument.scale_twist_path = Some(coordinates);
        let compiled = CompiledProject::compile(project).unwrap();
        for t in [0.0, 0.125, 0.731, 1.31, 2.0] {
            // Default tempo is 120 quarter-notes/minute.
            let frame = compiled.evaluate(t / 2.0, &BTreeMap::new()).unwrap();
            let expected = direct.evaluate(t).unwrap();
            for (key, value) in ["julia.seed_real", "julia.seed_imag"].into_iter().zip(expected) {
                assert!((frame.parameters[key] - value).abs() < 1e-10, "{key} {t}");
            }
        }
        assert_eq!(direct.evaluate(2.0).unwrap(), derived.nodes[1].c);
        // Changing only the operational floor is a geometry edit, not a clock edit.
        let mut other_map = derived.clone();
        other_map.geometry.sensitivity_metric = Some(metric(3.0));
        let other = CompiledMapPath::compile_reusing(&other_map, 2.0, Some(&direct)).unwrap();
        assert!(other.diagnostics().iter().all(|d| !d.reused));
        let t = 0.731;
        let first = direct.evaluate(t).unwrap();
        let second = other.evaluate(t).unwrap();
        assert!((first[0]-second[0]).hypot(first[1]-second[1]) > 1e-8);
        assert_eq!(other.evaluate(2.0).unwrap(), derived.nodes[1].c);
    }

    #[test]
    fn stopped_score_path_arrives_at_a_hard_tempo_change() {
        let _lock = global_test_mutex().lock().unwrap_or_else(|p| p.into_inner());
        load_builtin_distance_field("mandelbrot_default").unwrap();
        let mut map = stopped_path([-1.85, 0.0], [-1.75, 0.0]);
        map.time_coordinate = AutomationClock::ScoreQuarterNotes;
        map.nodes.push(MapNode {
            id: "second-arrival".into(), time: 4.0, c: [-1.65, 0.0],
            jets: None, incoming: None, outgoing: None,
        });
        let mut project = crate::legacy_map::legacy_map_project("sensitivity-tempo", "Sensitivity tempo", 3.0).unwrap();
        project.instrument.scale_twist_path = None;
        project.instrument.c_path = Some(map.clone());
        project.transport.tempo_changes = vec![
            TempoChange { quarter_notes: 0.0, quarter_notes_per_minute: 120.0 },
            TempoChange { quarter_notes: 2.0, quarter_notes_per_minute: 60.0 },
        ];
        let compiled = CompiledProject::compile(project).unwrap();
        for (t, node) in [0.0, 1.0, 3.0].into_iter().zip(&map.nodes) {
            assert_eq!(compiled.authored_c(t).unwrap(), node.c);
        }
        let spatial = CompiledMapPath::compile(&map, 4.0).unwrap();
        assert!(spatial.has_explicit_zero_jet(2.0));
        assert!(spatial.coordinate_jet(2.0).unwrap().iter().all(|axis| axis[1..] == [0.0; 3]));
        for t in [2.0 - 1e-6, 2.0 + 1e-6] {
            let jet = spatial.coordinate_jet(t).unwrap();
            assert!((jet[0][0] + 1.75).abs() < 1e-9);
            assert!(jet.iter().all(|axis| axis[1..].iter().all(|v| v.abs() < 1e-4)));
        }
    }

    #[test]
    fn analytic_covariant_jet_round_trip_and_directional_derivative() {
        use runtime_core::project_map_spline::{covariant_to_coordinate, coordinate_to_covariant};
        let _lock = global_test_mutex().lock().unwrap_or_else(|p| p.into_inner());
        load_builtin_distance_field("mandelbrot_default").unwrap();
        let map = stopped_path([-1.85, 0.0], [-1.65, 0.0]);
        let point = [-1.73, 0.11];
        let jets = MapJets { velocity: [0.08, -0.05], acceleration: [0.03, 0.02], jerk: [-0.01, 0.04] };
        let cart = covariant_to_coordinate(point, jets, &map.geometry).unwrap();
        let recovered = coordinate_to_covariant(cart, &map.geometry).unwrap();
        for (a, b) in recovered.velocity.into_iter().chain(recovered.acceleration).chain(recovered.jerk)
            .zip(jets.velocity.into_iter().chain(jets.acceleration).chain(jets.jerk)) {
            assert!((a-b).abs() < 1e-12);
        }
        // Independent centered difference of the Cartesian acceleration
        // correction Gamma(v,v) along v with v held fixed.
        let v = jets.velocity;
        let zero = MapJets { velocity: v, acceleration: [0.0; 2], jerk: [0.0; 2] };
        let at = |p| covariant_to_coordinate(p, zero, &map.geometry).unwrap();
        let h = 1e-4;
        let plus = at(std::array::from_fn(|i| point[i] + h*v[i]));
        let minus = at(std::array::from_fn(|i| point[i] - h*v[i]));
        let center = at(point);
        let gv = center.map(|axis| -axis[2]);
        let sample = query_quartic_sensitivity_metric(Complex64::new(point[0], point[1]), 0.5,
            SensitivityMetricPolicy::OperationalContinuation).unwrap();
        let g = sample.log_gain_jet.gradient;
        let dot = |a: [f64;2], b: [f64;2]| a[0]*b[0] + a[1]*b[1];
        for i in 0..2 {
            let mixed = v[i]*dot(g, gv) + gv[i]*dot(g, v) - g[i]*dot(v, gv);
            let expected = (plus[i][2] - minus[i][2])/(2.0*h) + 2.0*mixed;
            assert!((center[i][3]-expected).abs() < 1e-8);
        }
    }

    #[test]
    fn unsupported_selection_refuses_nodes_controls_and_constant_paths() {
        let _lock = global_test_mutex().lock().unwrap_or_else(|p| p.into_inner());
        load_builtin_distance_field("mandelbrot_default").unwrap();
        for c in [[0.1, 0.0], [0.0, 0.0], [f64::NAN, 0.0]] {
            let mut path = MapPath::constant(c);
            path.geometry.sensitivity_metric = Some(metric(0.5));
            assert!(CompiledMapPath::compile(&path, 2.0).is_err());
        }
        // The operational sensitivity field has its own analytic half-plane
        // domain; the historical raster's radius-two wall does not apply.
        for c in [[-2.0, 0.0], [-10.0, 0.0]] {
            let mut path = MapPath::constant(c);
            path.geometry.sensitivity_metric = Some(metric(0.5));
            assert_eq!(CompiledMapPath::compile(&path, 2.0).unwrap().evaluate(1.0).unwrap(), c);
        }
        let mut path = stopped_path([-1.85, 0.0], [-1.65, 0.0]);
        path.geometry.sensitivity_metric.as_mut().unwrap().provider_version = "other".into();
        assert!(CompiledMapPath::compile(&path, 2.0).is_err());
        path.geometry.sensitivity_metric = Some(metric(0.0));
        assert!(CompiledMapPath::compile(&path, 2.0).is_err());
        let mut bezier = MapPath::constant_bezier([-0.7, 0.1]);
        bezier.geometry.sensitivity_metric = Some(metric(0.5));
        bezier.nodes[0].outgoing = Some(MapControlPoint { time: 0.5, c: [0.1, 0.0] });
        bezier.nodes.push(MapNode {
            id: "end".into(), time: 2.0, c: [-0.72, 0.1], jets: None,
            incoming: Some(MapControlPoint { time: 1.5, c: [-0.72, 0.1] }), outgoing: None,
        });
        assert!(CompiledMapPath::compile(&bezier, 2.0).is_err());
    }
}
