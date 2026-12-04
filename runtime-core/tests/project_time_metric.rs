#![cfg(feature = "experimental-sensitivity-atlas")]

use runtime_core::distance_field::{global_test_mutex, load_builtin_distance_field};
use runtime_core::project_map_path::{
    CompiledMapPath, MapControlPoint, MapGeometry, MapJets, MapNode, MapPath,
    PlanningSensitivityMetric, PlanningSensitivityPolicy, PlanningSensitivitySchedule,
};
use runtime_core::project_map_spline::{coordinate_to_covariant_at, covariant_to_coordinate_at};
use std::sync::Arc;

fn geometry() -> MapGeometry {
    let mut geometry = MapGeometry::default();
    geometry.provider_version =
        runtime_core::geometry_provider::AUTHORING_GEOMETRY_PROVIDER_VERSION.into();
    geometry.sensitivity_metric = Some(PlanningSensitivityMetric {
        provider_version: runtime_core::geometry_provider::QUARTIC_METRIC_PROVIDER_VERSION.into(),
        epsilon: 0.5,
        policy: PlanningSensitivityPolicy::OperationalContinuation,
    });
    geometry
}
fn bezier_path(a: [f64; 2], b: [f64; 2]) -> MapPath {
    let mut path = MapPath::constant_bezier(a);
    path.geometry = geometry();
    path.nodes[0].outgoing = Some(MapControlPoint { time: 0.4, c: a });
    path.nodes.push(MapNode {
        id: "arrival".into(),
        time: 2.0,
        c: b,
        jets: None,
        incoming: Some(MapControlPoint { time: 1.4, c: b }),
        outgoing: None,
    });
    path
}
fn constant(epsilon: f64) -> PlanningSensitivitySchedule {
    PlanningSensitivitySchedule::new(
        format!("constant:{epsilon}"),
        Arc::new(move |_| Ok([epsilon, 0.0])),
    )
    .unwrap()
}
fn pulse() -> PlanningSensitivitySchedule {
    // Same endpoint floor and floor derivative as the static metric; only the
    // interior geometry changes. This detects endpoint-only implementation.
    PlanningSensitivitySchedule::new(
        "pulse/1".into(),
        Arc::new(|time| {
            let x = std::f64::consts::PI * time / 2.0;
            Ok([
                0.5 + x.sin().powi(2),
                std::f64::consts::PI * x.sin() * x.cos(),
            ])
        }),
    )
    .unwrap()
}
fn max_delta(a: [[f64; 4]; 2], b: [[f64; 4]; 2]) -> f64 {
    a.into_iter()
        .flatten()
        .zip(b.into_iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[test]
fn exact_constant_schedule_agrees_with_static_and_reuse_tracks_profile_identity() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    load_builtin_distance_field("mandelbrot_default").unwrap();
    let path = bezier_path([-1.1, 0.15], [-1.105, 0.154]);
    let static_path = CompiledMapPath::compile(&path, 2.0).unwrap();
    let schedule = constant(0.5);
    let dynamic =
        CompiledMapPath::compile_reusing_with_sensitivity(&path, 2.0, None, Some(&schedule))
            .unwrap();
    for t in [0.0, 0.1, 0.3, 0.731, 1.0, 1.8, 2.0] {
        assert!(
            max_delta(
                static_path.coordinate_jet(t).unwrap(),
                dynamic.coordinate_jet(t).unwrap()
            ) < 1e-12,
            "time {t}"
        );
    }
    let reused = CompiledMapPath::compile_reusing_with_sensitivity(
        &path,
        2.0,
        Some(&dynamic),
        Some(&schedule),
    )
    .unwrap();
    assert!(reused.diagnostics().iter().all(|d| d.reused));
    let other = CompiledMapPath::compile_reusing_with_sensitivity(
        &path,
        2.0,
        Some(&dynamic),
        Some(&constant(2.0)),
    )
    .unwrap();
    assert!(other.diagnostics().iter().all(|d| !d.reused));
    assert!((other.evaluate(0.731).unwrap()[0] - dynamic.evaluate(0.731).unwrap()[0]).abs() > 1e-9);
}

#[test]
fn varying_floor_changes_interior_motion_preserves_anchors_and_crosses_radius_two() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    load_builtin_distance_field("mandelbrot_default").unwrap();
    let path = bezier_path([-2.1, 0.0], [-1.9, 0.0]);
    let baseline = CompiledMapPath::compile(&path, 2.0).unwrap();
    let dynamic =
        CompiledMapPath::compile_reusing_with_sensitivity(&path, 2.0, None, Some(&pulse()))
            .unwrap();
    for (time, point) in [(0.0, [-2.1, 0.0]), (2.0, [-1.9, 0.0])] {
        assert_eq!(dynamic.evaluate(time).unwrap(), point);
        assert!(
            max_delta(
                baseline.coordinate_jet(time).unwrap(),
                dynamic.coordinate_jet(time).unwrap()
            ) < 1e-12
        );
    }
    let difference = (1..20)
        .map(|i| {
            (dynamic.evaluate(i as f64 / 10.0).unwrap()[0]
                - baseline.evaluate(i as f64 / 10.0).unwrap()[0])
                .abs()
        })
        .fold(0.0, f64::max);
    assert!(difference > 1e-5, "interior difference {difference}");
    let left = dynamic.evaluate(0.2).unwrap()[0];
    let right = dynamic.evaluate(1.8).unwrap()[0];
    assert!(left < -2.0 && right > -2.0);
    let far = bezier_path([-10.0, 0.0], [-9.9, 0.0]);
    let far =
        CompiledMapPath::compile_reusing_with_sensitivity(&far, 2.0, None, Some(&pulse())).unwrap();
    assert_eq!(far.evaluate(2.0).unwrap(), [-9.9, 0.0]);
}

#[test]
fn time_connection_derivative_is_present_in_cartesian_jerk_and_round_trips() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    load_builtin_distance_field("mandelbrot_default").unwrap();
    let geometry = geometry();
    let schedule =
        PlanningSensitivitySchedule::new("linear/1".into(), Arc::new(|t| Ok([0.5 + 0.2 * t, 0.2])))
            .unwrap();
    let t = 0.7;
    let c = [-1.73, 0.11];
    let jets = MapJets {
        velocity: [0.08, -0.05],
        acceleration: [0.03, 0.02],
        jerk: [-0.01, 0.04],
    };
    let cart = covariant_to_coordinate_at(c, jets, &geometry, Some(&schedule), t).unwrap();
    let recovered = coordinate_to_covariant_at(cart, &geometry, Some(&schedule), t).unwrap();
    for (a, b) in jets
        .velocity
        .into_iter()
        .chain(jets.acceleration)
        .chain(jets.jerk)
        .zip(
            recovered
                .velocity
                .into_iter()
                .chain(recovered.acceleration)
                .chain(recovered.jerk),
        )
    {
        assert!((a - b).abs() < 1e-12);
    }
    let frozen = schedule.geometry_at(&geometry, t).unwrap();
    let fixed = covariant_to_coordinate_at(c, jets, &frozen, None, t).unwrap();
    let dt = 1e-5;
    let ahead = covariant_to_coordinate_at(
        c,
        jets,
        &schedule.geometry_at(&geometry, t + dt).unwrap(),
        None,
        t,
    )
    .unwrap();
    let behind = covariant_to_coordinate_at(
        c,
        jets,
        &schedule.geometry_at(&geometry, t - dt).unwrap(),
        None,
        t,
    )
    .unwrap();
    for axis in 0..2 {
        let time_derivative = (ahead[axis][2] - behind[axis][2]) / (2.0 * dt);
        assert!((cart[axis][3] - fixed[axis][3] - time_derivative).abs() < 2e-10);
    }
    assert!((cart[0][3] - fixed[0][3]).abs() > 1e-7);
}

#[test]
fn dynamic_metric_shares_all_three_derivatives_across_coupled_nodes_and_exact_seeks() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    load_builtin_distance_field("mandelbrot_default").unwrap();
    let schedule = PlanningSensitivitySchedule::new(
        "linear-four-seconds/1".into(),
        Arc::new(|t| Ok([0.3 + 0.3 * t, 0.3])),
    )
    .unwrap();
    let mut path = bezier_path([-2.1, 0.0], [-2.0, 0.0]);
    let middle_geometry = schedule.geometry_at(&path.geometry, 2.0).unwrap();
    let incoming =
        runtime_core::project_map_bezier::exp_map([-2.0, 0.0], [-0.016, 0.0], &middle_geometry)
            .unwrap();
    let outgoing =
        runtime_core::project_map_bezier::exp_map([-2.0, 0.0], [0.016, 0.0], &middle_geometry)
            .unwrap();
    path.nodes[1].incoming = Some(MapControlPoint {
        time: 1.6,
        c: incoming,
    });
    path.nodes[1].outgoing = Some(MapControlPoint {
        time: 2.4,
        c: outgoing,
    });
    path.nodes.push(MapNode {
        id: "last".into(),
        time: 4.0,
        c: [-1.9, 0.0],
        jets: None,
        incoming: Some(MapControlPoint {
            time: 3.6,
            c: [-1.9, 0.0],
        }),
        outgoing: None,
    });
    let compiled =
        CompiledMapPath::compile_reusing_with_sensitivity(&path, 4.0, None, Some(&schedule))
            .unwrap();
    let anchor = compiled.coordinate_jet(2.0).unwrap();
    assert_eq!(anchor[0][0], -2.0);
    assert!((anchor[0][1] - 0.04).abs() < 1e-8, "{anchor:?}");
    for time in [2.0 - 1e-7, 2.0 + 1e-7] {
        assert!(max_delta(compiled.coordinate_jet(time).unwrap(), anchor) < 2e-5);
    }
    for time in [0.731, 1.237, 2.379, 3.411] {
        let jet = compiled.coordinate_jet(time).unwrap();
        let delta = 1e-5;
        let before = compiled.coordinate_jet(time - delta).unwrap();
        let after = compiled.coordinate_jet(time + delta).unwrap();
        for axis in 0..2 {
            for order in 0..3 {
                let numerical = (after[axis][order] - before[axis][order]) / (2.0 * delta);
                assert!(
                    (numerical - jet[axis][order + 1]).abs() < 2e-6,
                    "{time}, order {order}, numerical {numerical}, jet {jet:?}"
                );
            }
        }
    }
    let times = [3.123, 0.0, 2.0, 0.731, 4.0, 1.237];
    let forward: Vec<_> = times
        .iter()
        .map(|time| compiled.coordinate_jet(*time).unwrap())
        .collect();
    for (index, time) in times.into_iter().enumerate().rev() {
        assert_eq!(compiled.coordinate_jet(time).unwrap(), forward[index]);
    }
}

#[test]
fn explicit_floor_edit_reprojects_only_the_incoming_partner_and_is_idempotent() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    load_builtin_distance_field("mandelbrot_default").unwrap();
    let original_schedule = constant(0.25);
    let changed_schedule = constant(2.0);
    let mut path = bezier_path([-2.1, 0.04], [-2.0, 0.05]);
    let node_geometry = original_schedule.geometry_at(&path.geometry, 2.0).unwrap();
    let tangent = [0.08, 0.04];
    path.nodes[1].incoming = Some(MapControlPoint {
        time: 1.6,
        c: runtime_core::project_map_bezier::exp_map(
            path.nodes[1].c,
            tangent.map(|v| -0.4 * v),
            &node_geometry,
        )
        .unwrap(),
    });
    path.nodes[1].outgoing = Some(MapControlPoint {
        time: 2.4,
        c: runtime_core::project_map_bezier::exp_map(
            path.nodes[1].c,
            tangent.map(|v| 0.4 * v),
            &node_geometry,
        )
        .unwrap(),
    });
    path.nodes.push(MapNode {
        id: "final".into(),
        time: 4.0,
        c: [-1.9, 0.06],
        jets: None,
        incoming: Some(MapControlPoint {
            time: 3.6,
            c: [-1.9, 0.06],
        }),
        outgoing: None,
    });
    CompiledMapPath::compile_reusing_with_sensitivity(&path, 4.0, None, Some(&original_schedule))
        .unwrap();
    let error = CompiledMapPath::compile_reusing_with_sensitivity(
        &path,
        4.0,
        None,
        Some(&changed_schedule),
    )
    .unwrap_err();
    assert!(error.contains("coupled"), "{error}");
    let reprojected = runtime_core::project_map_bezier::reproject_coupled_controls(
        &path,
        Some(&changed_schedule),
    )
    .unwrap();
    assert_ne!(reprojected.nodes[1].incoming, path.nodes[1].incoming);
    for (a, b) in reprojected.nodes.iter().zip(&path.nodes) {
        assert_eq!(a.id, b.id);
        assert_eq!(a.time, b.time);
        assert_eq!(a.c, b.c);
        assert_eq!(a.outgoing, b.outgoing);
    }
    assert_eq!(
        runtime_core::project_map_bezier::reproject_coupled_controls(
            &reprojected,
            Some(&changed_schedule)
        )
        .unwrap(),
        reprojected
    );
    let compiled = CompiledMapPath::compile_reusing_with_sensitivity(
        &reprojected,
        4.0,
        None,
        Some(&changed_schedule),
    )
    .unwrap();
    assert_eq!(compiled.evaluate(2.0).unwrap(), path.nodes[1].c);
}

#[test]
fn reconstruction_breakpoints_are_part_of_integration_and_dense_output() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    load_builtin_distance_field("mandelbrot_default").unwrap();
    let path = bezier_path([-2.1, 0.0], [-1.9, 0.0]);
    let baseline = CompiledMapPath::compile(&path, 2.0).unwrap();
    let (start, end) = (0.61, 0.65);
    let schedule = PlanningSensitivitySchedule::new(
        "compact-C3-pulse/1".into(),
        Arc::new(move |t| {
            if t <= start || t >= end {
                return Ok([0.5, 0.0]);
            }
            let x = (t - start) / (end - start);
            let value = 256.0 * x.powi(4) * (1.0 - x).powi(4);
            let rate = 1024.0 * x.powi(3) * (1.0 - x).powi(3) * (1.0 - 2.0 * x) / (end - start);
            Ok([0.5 + value, rate])
        }),
    )
    .unwrap()
    .with_breakpoints(vec![start, end])
    .unwrap();
    let compiled =
        CompiledMapPath::compile_reusing_with_sensitivity(&path, 2.0, None, Some(&schedule))
            .unwrap();
    assert_eq!(compiled.evaluate(2.0).unwrap(), path.nodes[1].c);
    assert!((compiled.evaluate(1.0).unwrap()[0] - baseline.evaluate(1.0).unwrap()[0]).abs() > 1e-6);
    for boundary in [start, end] {
        let at = compiled.coordinate_jet(boundary).unwrap();
        for t in [boundary - 1e-8, boundary + 1e-8] {
            assert!(max_delta(compiled.coordinate_jet(t).unwrap(), at) < 2e-5);
        }
    }
    // The local dense representation differentiates the actual returned path.
    for time in [start + 0.0041, start + 0.0147, end - 0.0033] {
        let jet = compiled.coordinate_jet(time).unwrap();
        let delta = 1e-6;
        let left = compiled.coordinate_jet(time - delta).unwrap();
        let right = compiled.coordinate_jet(time + delta).unwrap();
        for axis in 0..2 {
            for order in 0..3 {
                let numeric = (right[axis][order] - left[axis][order]) / (2.0 * delta);
                assert!(
                    (numeric - jet[axis][order + 1]).abs() < 2e-4,
                    "dense derivative at {time}, order {order}"
                );
            }
        }
    }
    let reopened =
        CompiledMapPath::compile_reusing_with_sensitivity(&path, 2.0, None, Some(&schedule))
            .unwrap();
    for time in [
        start,
        start + 0.0001,
        (start + end) / 2.0,
        end - 0.0001,
        end,
        1.0,
    ] {
        assert_eq!(
            compiled.coordinate_jet(time).unwrap(),
            reopened.coordinate_jet(time).unwrap()
        );
    }
}

#[test]
fn very_short_input_events_are_visited_and_excessive_input_mesh_is_rejected() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    load_builtin_distance_field("mandelbrot_default").unwrap();
    let path = bezier_path([-2.1, 0.0], [-1.9, 0.0]);
    // An event narrower than the uniform integration mesh must not disappear.
    // Returning a sentinel refusal proves that its exact evaluator was reached.
    let start = 0.613_001;
    let end = 0.613_003;
    let schedule = PlanningSensitivitySchedule::new(
        "tiny-event/1".into(),
        Arc::new(move |t| {
            if t > start && t < end {
                return Err("tiny reconstruction event reached".into());
            }
            Ok([0.5, 0.0])
        }),
    )
    .unwrap()
    .with_breakpoints(vec![start, end])
    .unwrap();
    let error =
        CompiledMapPath::compile_reusing_with_sensitivity(&path, 2.0, None, Some(&schedule))
            .unwrap_err();
    assert!(
        error.contains("tiny reconstruction event reached"),
        "{error}"
    );
    let overloaded = constant(0.5)
        .with_breakpoints((1..20_000).map(|i| i as f64 / 10_000.0).collect())
        .unwrap();
    let error =
        CompiledMapPath::compile_reusing_with_sensitivity(&path, 2.0, None, Some(&overloaded))
            .unwrap_err();
    assert!(error.contains("work budget"), "{error}");
}
