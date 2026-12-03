use runtime_core::distance_field::{
    distance_field_identity, global_test_mutex, load_builtin_distance_field,
    set_distance_field_from_vec,
};
use runtime_core::geometry_provider::AUTHORING_GEOMETRY_PROVIDER_VERSION;
use runtime_core::project_bezier::{cubic_jet, parameter_to_clock, CubicTime};
use runtime_core::project_map_bezier::{exp_map, log_map, SOLVER_VERSION};
use runtime_core::project_map_path::{
    CompiledMapPath, GeometryQuality, MapControlPoint, MapGeometry, MapJets, MapNode, MapPath,
};

const C: [f64; 2] = [-0.745, 0.186];

struct RestoreRaster;
impl Drop for RestoreRaster {
    fn drop(&mut self) {
        load_builtin_distance_field("mandelbrot_default").unwrap();
    }
}

fn plane_geometry(epsilon: f64) -> MapGeometry {
    let count = 513;
    let data = (0..count)
        .flat_map(|_| (0..count).map(|x| (-2.0 + 4.0 * x as f64 / (count - 1) as f64 + 2.5) as f32))
        .collect();
    set_distance_field_from_vec(data, count, count, -2.0, 2.0, -2.0, 2.0).unwrap();
    MapGeometry {
        provider_version: AUTHORING_GEOMETRY_PROVIDER_VERSION.into(),
        raster_sha256: distance_field_identity().unwrap(),
        epsilon,
        lambda_sq: 0.0,
        quality: GeometryQuality::RegularOnly,
        ..MapGeometry::default()
    }
}

fn span(times: [f64; 4], points: [[f64; 2]; 4], geometry: MapGeometry) -> MapPath {
    let mut path = MapPath::constant_bezier(points[0]);
    path.geometry = geometry;
    path.nodes[0].time = times[0];
    path.nodes[0].outgoing = Some(MapControlPoint {
        time: times[1],
        c: points[1],
    });
    path.nodes.push(MapNode {
        id: "end".into(),
        time: times[3],
        c: points[3],
        jets: None,
        incoming: Some(MapControlPoint {
            time: times[2],
            c: points[2],
        }),
        outgoing: None,
    });
    path
}

fn near(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a:.17e} != {b:.17e}; error {:.3e}, tolerance {tolerance:.3e}",
        (a - b).abs()
    );
}

fn shared_path() -> MapPath {
    let mut path = MapPath::constant_bezier(C);
    let middle = [C[0] - 2e-5, C[1] + 3e-5];
    let end = [C[0] + 3e-5, C[1] + 2e-5];
    let v = [1e-5, -6e-6];
    path.nodes[0].outgoing = Some(MapControlPoint { time: 0.6, c: C });
    path.nodes.push(MapNode {
        id: "middle".into(),
        time: 2.0,
        c: middle,
        jets: None,
        incoming: Some(MapControlPoint {
            time: 1.6,
            c: exp_map(middle, v.map(|x| x * -0.4), &path.geometry).unwrap(),
        }),
        outgoing: Some(MapControlPoint {
            time: 2.6,
            c: exp_map(middle, v.map(|x| x * 0.6), &path.geometry).unwrap(),
        }),
    });
    path.nodes.push(MapNode {
        id: "end".into(),
        time: 5.0,
        c: end,
        jets: None,
        incoming: Some(MapControlPoint { time: 4.1, c: end }),
        outgoing: None,
    });
    path
}

#[test]
fn flat_connection_limit_is_the_full_parametric_cubic_including_jerk() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _restore = RestoreRaster;
    // rho is essentially constant, with a valid eikonal raster. The connection
    // approaches zero as epsilon grows; no flat/Cartesian fallback is selected.
    let geometry = plane_geometry(1e8);
    let times = [0.0, 0.5, 2.1, 3.0];
    let points = [[-0.7, 0.1], [-0.6, 0.25], [-0.5, -0.1], [-0.45, 0.15]];
    let path = span(times, points, geometry);
    let curve = CompiledMapPath::compile(&path, 3.0).unwrap();
    let clock = CubicTime::new(times).unwrap();
    for u in [0.0, 0.0001, 0.12, 0.37, 0.5, 0.83, 0.9999, 1.0] {
        let actual = curve.coordinate_jet(clock.jet(u)[0]).unwrap();
        for axis in 0..2 {
            let expected =
                parameter_to_clock(cubic_jet(points.map(|p| p[axis]), u), clock.jet(u)).unwrap();
            for order in 0..4 {
                near(
                    actual[axis][order],
                    expected[order],
                    if order < 2 { 2e-10 } else { 2e-7 },
                );
            }
        }
    }
    assert!(curve
        .diagnostics()
        .iter()
        .all(|d| d.solver_version == SOLVER_VERSION));
}

#[test]
fn changing_a_control_reach_preserves_slope_and_changes_neighbor_determined_curvature() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _restore = RestoreRaster;
    let geometry = plane_geometry(1e8);
    let mut path = span(
        [0.0, 0.5, 2.1, 3.0],
        [[-0.7, 0.1], [-0.6, 0.25], [-0.5, -0.1], [-0.45, 0.15]],
        geometry,
    );
    let first = CompiledMapPath::compile(&path, 3.0).unwrap();
    let node = path.nodes[0].c;
    let control = path.nodes[0].outgoing.as_mut().unwrap();
    control.time = 0.8;
    control.c = std::array::from_fn(|axis| node[axis] + 1.6 * (control.c[axis] - node[axis]));
    let changed = CompiledMapPath::compile(&path, 3.0).unwrap();
    for axis in 0..2 {
        near(
            first.coordinate_jet(0.0).unwrap()[axis][1],
            changed.coordinate_jet(0.0).unwrap()[axis][1],
            1e-10,
        );
    }
    assert!(
        (first.coordinate_jet(0.0).unwrap()[0][2] - changed.coordinate_jet(0.0).unwrap()[0][2])
            .abs()
            > 0.01
    );
    assert!((first.evaluate(1.0).unwrap()[0] - changed.evaluate(1.0).unwrap()[0]).abs() > 1e-4);
}

#[test]
fn surface_controls_follow_the_hyperbolic_geodesic_instead_of_its_flat_chord() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _restore = RestoreRaster;
    let geometry = plane_geometry(1e-6);
    let start = [-0.8, -0.2];
    let end = [-0.8, 0.2];
    let vector = log_map(start, end, &geometry).unwrap();
    let points = [
        start,
        exp_map(start, vector.map(|x| x / 3.0), &geometry).unwrap(),
        exp_map(start, vector.map(|x| 2.0 * x / 3.0), &geometry).unwrap(),
        end,
    ];
    let path = span([0.0, 1.0, 2.0, 3.0], points, geometry.clone());
    let curve = CompiledMapPath::compile(&path, 3.0).unwrap();
    let actual = curve.evaluate(1.5).unwrap();
    near(actual[0], 1.7_f64.hypot(0.2) - 2.5, 2e-6);
    near(actual[1], 0.0, 2e-6);
    assert!((actual[0] - start[0]).abs() > 0.005);
    let back = exp_map(start, vector, &geometry).unwrap();
    near(back[0], end[0], 2e-9);
    near(back[1], end[1], 2e-9);
}

#[test]
fn nonlinear_time_spans_share_actual_two_sided_cartesian_jets_through_order_three() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    load_builtin_distance_field("mandelbrot_default").unwrap();
    let path = shared_path();
    let curve = CompiledMapPath::compile(&path, 5.0).unwrap();
    let at = curve.coordinate_jet(2.0).unwrap();
    let jets = curve.covariant_jet(2.0).unwrap();
    near(jets.velocity[0], 1e-5, 5e-9);
    near(jets.velocity[1], -6e-6, 5e-9);
    assert!(!jets.is_zero());
    for sign in [-1.0, 1.0] {
        let coarse = curve.coordinate_jet(2.0 + sign * 1e-6).unwrap();
        let fine = curve.coordinate_jet(2.0 + sign * 1e-7).unwrap();
        for axis in 0..2 {
            for order in 0..4 {
                let coarse_error = (coarse[axis][order] - at[axis][order]).abs();
                let fine_error = (fine[axis][order] - at[axis][order]).abs();
                assert!(fine_error<=0.15*coarse_error+1e-10,"axis {axis}, order {order}, side {sign}: limits {coarse_error:e} -> {fine_error:e}");
                near(fine[axis][order], at[axis][order], 2e-8);
            }
        }
    }
    let json = serde_json::to_string(&path).unwrap();
    assert!(!json.contains("\"jets\""));
    assert!(!json.contains("\"jerk\""));
    assert_eq!(serde_json::from_str::<MapPath>(&json).unwrap(), path);
}

#[test]
fn fresh_compile_reopen_and_cached_compile_agree_exactly() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    load_builtin_distance_field("mandelbrot_default").unwrap();
    let path = shared_path();
    let first = CompiledMapPath::compile(&path, 5.0).unwrap();
    let cached = CompiledMapPath::compile_reusing(&path, 5.0, Some(&first)).unwrap();
    assert!(cached.diagnostics().iter().all(|d| d.reused));
    let restored: MapPath = serde_json::from_str(&serde_json::to_string(&path).unwrap()).unwrap();
    let fresh = CompiledMapPath::compile(&restored, 5.0).unwrap();
    for time in [0.0, 0.17, 0.63, 1.9, 2.0, 2.1, 3.27, 4.83, 5.0] {
        assert_eq!(
            first.coordinate_jet(time).unwrap(),
            cached.coordinate_jet(time).unwrap()
        );
        assert_eq!(
            first.coordinate_jet(time).unwrap(),
            fresh.coordinate_jet(time).unwrap()
        );
    }
}

#[test]
fn outer_controls_define_finite_continuation_and_single_node_is_a_hold() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _restore = RestoreRaster;
    let geometry = plane_geometry(1e8);
    let path = span(
        [1.0, 1.5, 2.1, 3.0],
        [[-0.7, 0.1], [-0.6, 0.25], [-0.5, -0.1], [-0.45, 0.15]],
        geometry.clone(),
    );
    let curve = CompiledMapPath::compile(&path, 4.0).unwrap();
    for (node_time, time) in [(1.0, 0.0), (3.0, 4.0)] {
        let endpoint = curve.coordinate_jet(node_time).unwrap();
        let tail = curve.evaluate(time).unwrap();
        let h: f64 = time - node_time;
        for axis in 0..2 {
            let expected = endpoint[axis][0]
                + h * endpoint[axis][1]
                + h * h * endpoint[axis][2] / 2.0
                + h * h * h * endpoint[axis][3] / 6.0;
            near(tail[axis], expected, 2e-8);
        }
    }
    let mut single = MapPath::constant_bezier(C);
    single.geometry = geometry;
    single.nodes[0].time = 2.0;
    let hold = CompiledMapPath::compile(&single, 4.0).unwrap();
    for t in [0.0, 2.0, 4.0] {
        assert_eq!(hold.evaluate(t).unwrap(), C);
        assert_eq!(hold.covariant_jet(t).unwrap(), MapJets::zero());
    }
}

#[test]
fn invalid_controls_and_uncoupled_velocity_are_rejected_before_publication() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    load_builtin_distance_field("mandelbrot_default").unwrap();
    let path = shared_path();
    let original = serde_json::to_string(&path).unwrap();
    let mut invalid = path.clone();
    invalid.nodes[0].outgoing.as_mut().unwrap().time = 1.9;
    assert!(invalid
        .validate_shape(5.0)
        .unwrap_err()
        .contains("control times"));
    let mut invalid = path.clone();
    invalid.nodes[1].jets = Some(MapJets::zero());
    assert!(invalid.validate_shape(5.0).is_err());
    let mut invalid = path.clone();
    invalid.nodes[0].incoming = Some(MapControlPoint { time: -1.0, c: C });
    assert!(invalid.validate_shape(5.0).is_err());
    let mut invalid = path.clone();
    invalid.nodes[1].outgoing.as_mut().unwrap().c[0] += 1e-5;
    assert!(CompiledMapPath::compile(&invalid, 5.0)
        .unwrap_err()
        .contains("coupled"));
    assert_eq!(serde_json::to_string(&path).unwrap(), original);
    assert!(exp_map(C, [f64::NAN, 0.0], &path.geometry).is_err());
    assert!(log_map(C, [2.1, 0.0], &path.geometry).is_err());
}

#[test]
fn ordinary_map_preview_control_drag_meets_the_same_strict_dense_jet_gate() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    load_builtin_distance_field("mandelbrot_default").unwrap();
    for (out_time, outgoing) in [
        (1.0 + 2.0 / 3.0, [-0.7448579881656806, 0.18609467455621304]),
        (1.7646462905337774, [-0.7442063158544313, 0.1863]),
    ] {
        let mut path = MapPath::constant_bezier(C);
        path.nodes[0].outgoing = Some(MapControlPoint {
            time: 1.0 / 3.0,
            c: C,
        });
        let in_time = 1.0 - 1.0 / 3.0;
        let tangent = log_map(C, outgoing, &path.geometry).unwrap();
        let incoming = exp_map(
            C,
            tangent.map(|v| v * (in_time - 1.0) / (out_time - 1.0)),
            &path.geometry,
        )
        .unwrap();
        path.nodes.push(MapNode {
            id: "middle".into(),
            time: 1.0,
            c: C,
            jets: None,
            incoming: Some(MapControlPoint {
                time: in_time,
                c: incoming,
            }),
            outgoing: Some(MapControlPoint {
                time: out_time,
                c: outgoing,
            }),
        });
        path.nodes.push(MapNode {
            id: "end".into(),
            time: 3.0,
            c: C,
            jets: None,
            incoming: Some(MapControlPoint {
                time: 3.0 - 2.0 / 3.0,
                c: C,
            }),
            outgoing: None,
        });
        let curve = CompiledMapPath::compile(&path, 3.0).unwrap();
        assert_ne!(curve.evaluate(1.5).unwrap(), C);
        for d in curve.diagnostics() {
            for (error, tolerance) in d
                .dense_output_jet_error
                .unwrap()
                .into_iter()
                .zip(d.jet_tolerance.unwrap())
            {
                assert!(error <= tolerance);
            }
        }
    }
}
