use runtime_core::distance_field::{
    distance_field_identity, global_test_mutex, load_builtin_distance_field,
    set_distance_field_from_vec,
};
use runtime_core::project_map_path::{CompiledMapPath, GeometryQuality, MapNode, MapPath};

fn pair(start: [f64; 2], end: [f64; 2]) -> MapPath {
    let mut path = MapPath::constant(start);
    path.nodes.push(MapNode {
        id: "c.end".into(),
        time: 2.0,
        c: end,
        jets: None,
        incoming: None,
        outgoing: None,
    });
    path
}

fn plane() {
    let count = 513;
    let data = (0..count)
        .flat_map(|_| (0..count).map(|x| (-2.0 + 4.0 * x as f64 / (count - 1) as f64 + 2.5) as f32))
        .collect();
    set_distance_field_from_vec(data, count, count, -2.0, 2.0, -2.0, 2.0).unwrap();
}

#[test]
fn one_shared_constant_node_has_exact_zero_jets_and_hulls() {
    let _guard = global_test_mutex().lock().unwrap();
    load_builtin_distance_field("mandelbrot_default").unwrap();
    let path = MapPath::constant([-0.745, 0.186]);
    let compiled = CompiledMapPath::compile(&path, 4.0).unwrap();
    for time in [0.0, 1.5, 4.0] {
        assert_eq!(compiled.evaluate(time).unwrap(), [-0.745, 0.186]);
        assert_eq!(
            compiled.coordinate_jet(time).unwrap(),
            [[-0.745, 0.0, 0.0, 0.0], [0.186, 0.0, 0.0, 0.0]]
        );
        assert!(compiled.has_explicit_zero_jet(time));
    }
    assert_eq!(
        compiled.coordinate_hulls()[0],
        [[-0.745, -0.745], [0.186, 0.186]]
    );
    assert!(compiled.evaluate(f64::NAN).is_err());
    assert!(compiled.evaluate(5.0).is_err());
}

#[test]
fn metric_geodesic_has_the_known_hyperbolic_arc_projection() {
    let _guard = global_test_mutex().lock().unwrap();
    plane();
    let mut path = pair([-0.8, -0.2], [-0.8, 0.2]);
    path.geometry.raster_sha256 = distance_field_identity().unwrap();
    path.geometry.lambda_sq = 0.0;
    path.geometry.epsilon = 1e-6;
    path.geometry.quality = GeometryQuality::RegularOnly;
    let compiled = CompiledMapPath::compile(&path, 3.0).unwrap();
    let midpoint = compiled.evaluate(1.0).unwrap();
    let expected = 1.7_f64.hypot(0.2) - 2.5;
    assert!(
        (midpoint[0] - expected).abs() < 2e-6,
        "{midpoint:?}, expected {expected}"
    );
    assert!(midpoint[1].abs() < 2e-6);
    assert!(
        (midpoint[0] + 0.8).abs() > 0.005,
        "must not silently use a planar straight line"
    );
    for time in [0.0, 2.0, 3.0] {
        let jets = compiled.coordinate_jet(time).unwrap();
        assert_eq!(&jets[0][1..], &[0.0; 3]);
        assert_eq!(&jets[1][1..], &[0.0; 3]);
    }
    let diagnostic = &compiled.diagnostics()[0];
    assert!(diagnostic.steps >= 64);
    assert!(diagnostic.step_doubling_error <= diagnostic.tolerance);
    assert!(diagnostic.dense_output_error <= diagnostic.tolerance);
    assert!(diagnostic.endpoint_error <= diagnostic.tolerance);
    assert_eq!(diagnostic.unresolved_samples, 0);
    load_builtin_distance_field("mandelbrot_default").unwrap();
}

#[test]
fn default_map_small_edit_converges_and_reports_bridge_quality() {
    let _guard = global_test_mutex().lock().unwrap();
    load_builtin_distance_field("mandelbrot_default").unwrap();
    let path = pair([-0.745, 0.186], [-0.746, 0.187]);
    let compiled = CompiledMapPath::compile(&path, 2.0).unwrap();
    assert_eq!(compiled.evaluate(0.0).unwrap(), path.nodes[0].c);
    assert_eq!(compiled.evaluate(2.0).unwrap(), path.nodes[1].c);
    assert!(compiled.diagnostics()[0].raster_bridge);
    assert!(compiled.diagnostics()[0].unresolved_samples > 0);
    let second = CompiledMapPath::compile(&path, 2.0).unwrap();
    for time in [0.1, 0.37, 0.8, 1.2, 1.9] {
        assert_eq!(
            compiled.evaluate(time).unwrap(),
            second.evaluate(time).unwrap()
        );
    }
    let mut strict = path;
    strict.geometry.quality = GeometryQuality::RegularOnly;
    assert!(CompiledMapPath::compile(&strict, 2.0).is_err());
}

#[test]
fn shared_anchor_is_c3_and_rejects_duplicate_ids_times_and_nonfinite_values() {
    let _guard = global_test_mutex().lock().unwrap();
    plane();
    let mut path = pair([-0.8, -0.2], [-0.8, 0.2]);
    path.geometry.raster_sha256 = distance_field_identity().unwrap();
    path.nodes.push(MapNode {
        id: "c.third".into(),
        time: 4.0,
        c: [-0.7, 0.3],
        jets: None,
        incoming: None,
        outgoing: None,
    });
    path.geometry.epsilon = 0.1;
    let compiled = CompiledMapPath::compile(&path, 5.0).unwrap();
    assert!(compiled.has_explicit_zero_jet(2.0));
    assert!(!compiled.has_explicit_zero_jet(1.0));
    for time in [2.0 - 1e-5, 2.0 + 1e-5] {
        let jet = compiled.coordinate_jet(time).unwrap();
        assert!((jet[0][0] + 0.8).abs() < 1e-10);
        assert!((jet[1][0] - 0.2).abs() < 1e-10);
        for axis in jet {
            assert!(axis[1].abs() < 1e-10 && axis[2].abs() < 1e-7 && axis[3].abs() < 0.01);
        }
    }
    let mut invalid = path.clone();
    invalid.nodes[1].id = invalid.nodes[0].id.clone();
    assert!(CompiledMapPath::compile(&invalid, 5.0).is_err());
    invalid = path.clone();
    invalid.nodes[1].time = 0.0;
    assert!(CompiledMapPath::compile(&invalid, 5.0).is_err());
    invalid = path.clone();
    invalid.nodes[1].c[0] = f64::NAN;
    assert!(CompiledMapPath::compile(&invalid, 5.0).is_err());
    invalid = path;
    invalid.geometry.provider_version = "future-provider/9".into();
    assert!(CompiledMapPath::compile(&invalid, 5.0).is_err());
    load_builtin_distance_field("mandelbrot_default").unwrap();
}

#[test]
fn schema_rejects_an_independent_axis_or_unknown_geometry_policy() {
    let value = serde_json::to_value(MapPath::constant([-0.745, 0.186])).unwrap();
    let mut changed = value.clone();
    changed["nodes"][0]["real_velocity"] = 1.0.into();
    assert!(serde_json::from_value::<MapPath>(changed).is_err());
    let mut changed = value;
    changed["geometry"]["quality"] = "ignore_singularities".into();
    assert!(serde_json::from_value::<MapPath>(changed).is_err());
}

#[test]
fn saved_geometry_identity_rejects_replacement_raster_with_same_provider_version() {
    let _guard = global_test_mutex().lock().unwrap();
    load_builtin_distance_field("mandelbrot_default").unwrap();
    let path = MapPath::constant([-0.745, 0.186]);
    assert_eq!(
        path.geometry.raster_sha256,
        distance_field_identity().unwrap()
    );
    let saved = serde_json::to_string(&path).unwrap();
    plane();
    let reopened: MapPath = serde_json::from_str(&saved).unwrap();
    let error = CompiledMapPath::compile(&reopened, 2.0).unwrap_err();
    assert!(error.contains("pinned geometry raster"));
    load_builtin_distance_field("mandelbrot_default").unwrap();
    CompiledMapPath::compile(&reopened, 2.0).unwrap();
}

#[test]
fn previous_revision_reuses_spatial_spans_and_only_rebuilds_adjacent_edits() {
    let _guard = global_test_mutex().lock().unwrap();
    plane();
    let mut path = pair([-0.8, -0.2], [-0.8, 0.2]);
    path.geometry.raster_sha256 = distance_field_identity().unwrap();
    path.nodes.push(MapNode {
        id: "c.third".into(),
        time: 4.0,
        c: [-0.7, 0.3],
        jets: None,
        incoming: None,
        outgoing: None,
    });
    path.nodes.push(MapNode {
        id: "c.fourth".into(),
        time: 6.0,
        c: [-0.6, 0.4],
        jets: None,
        incoming: None,
        outgoing: None,
    });
    let compiled = CompiledMapPath::compile(&path, 8.0).unwrap();
    assert!(compiled.diagnostics().iter().all(|d| !d.reused));
    path.nodes[1].time = 3.0;
    let retimed = CompiledMapPath::compile_reusing(&path, 8.0, Some(&compiled)).unwrap();
    assert!(retimed.diagnostics().iter().all(|d| d.reused));
    let independently_compiled = CompiledMapPath::compile(&path, 8.0).unwrap();
    for t in [0.0, 0.7, 2.5, 3.0, 3.9, 5.0, 8.0] {
        assert_eq!(
            retimed.coordinate_jet(t).unwrap(),
            independently_compiled.coordinate_jet(t).unwrap()
        );
    }
    path.nodes[1].c[0] -= 0.001;
    let moved = CompiledMapPath::compile_reusing(&path, 8.0, Some(&retimed)).unwrap();
    assert_eq!(
        moved
            .diagnostics()
            .iter()
            .map(|d| d.reused)
            .collect::<Vec<_>>(),
        [false, false, true]
    );
    path.geometry.lambda_sq += 0.1;
    let changed_geometry = CompiledMapPath::compile_reusing(&path, 8.0, Some(&moved)).unwrap();
    assert!(changed_geometry.diagnostics().iter().all(|d| !d.reused));
    path.nodes[1].time = 1e-200;
    assert!(
        CompiledMapPath::compile_reusing(&path, 8.0, Some(&changed_geometry))
            .unwrap_err()
            .contains("finite arithmetic")
    );
    load_builtin_distance_field("mandelbrot_default").unwrap();
}
