use runtime_core::distance_field::{
    distance_field_identity, global_test_mutex, load_builtin_distance_field,
    set_distance_field_from_vec,
};
use runtime_core::geometry_provider::AUTHORING_GEOMETRY_PROVIDER_VERSION;
use runtime_core::project_bezier::{cubic_jet, CubicTime};
use runtime_core::project_map_path::{
    CompiledMapPath, GeometryQuality, MapControlPoint, MapGeometry, MapNode, MapPath,
};
use runtime_core::project_scale_twist::{to_complex, CHART_VERSION};
use runtime_core::project_scale_twist_path::{ScaleTwistPath, VERSION};

const C: [f64; 2] = [-0.745, 0.186];

fn span() -> MapPath {
    let mut path = MapPath::constant_bezier(C);
    path.nodes[0].outgoing = Some(MapControlPoint { time: 1.0, c: C });
    path.nodes.push(MapNode {
        id: "end".into(),
        time: 3.0,
        c: [-0.74502, 0.18603],
        jets: None,
        incoming: Some(MapControlPoint {
            time: 2.0,
            c: [-0.74502, 0.18603],
        }),
        outgoing: None,
    });
    path
}

fn near(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a:.17e} != {b:.17e}, tolerance {tolerance:e}"
    );
}

#[test]
fn only_scale_twist_coordinates_are_persisted_with_the_same_geometry_contract() {
    let original = span();
    let path = ScaleTwistPath::from_map_path(&original).unwrap();
    assert_eq!(path.version, VERSION);
    assert_eq!(path.chart, CHART_VERSION);
    assert_eq!(path.time_coordinate, original.time_coordinate);
    assert_eq!(path.geometry, original.geometry);
    path.validate_shape(3.0).unwrap();
    let value = serde_json::to_value(&path).unwrap();
    for node in value["nodes"].as_array().unwrap() {
        assert!(node.get("c").is_none());
        assert!(node.get("jets").is_none());
        assert!(node.get("scale_twist").is_some());
    }
    assert!(value["nodes"][0]["outgoing"].get("c").is_none());
    assert_eq!(
        serde_json::from_value::<ScaleTwistPath>(value).unwrap(),
        path
    );
}

#[test]
fn retiming_and_round_trip_conversion_keep_saved_coordinate_bits() {
    let original = ScaleTwistPath::from_map_path(&span()).unwrap();
    let mut derived = original.to_map_path().unwrap();
    derived.nodes[0].outgoing.as_mut().unwrap().time = 0.8;
    let changed = ScaleTwistPath::from_map_path_preserving(&derived, Some(&original)).unwrap();
    for (before, after) in original.nodes.iter().zip(&changed.nodes) {
        assert_eq!(
            before.scale_twist.map(f64::to_bits),
            after.scale_twist.map(f64::to_bits)
        );
        for (a, b) in [
            (&before.incoming, &after.incoming),
            (&before.outgoing, &after.outgoing),
        ] {
            if let (Some(a), Some(b)) = (a, b) {
                assert_eq!(
                    a.scale_twist.map(f64::to_bits),
                    b.scale_twist.map(f64::to_bits)
                );
            }
        }
    }
    assert_eq!(changed.nodes[0].outgoing.as_ref().unwrap().time, 0.8);
    let no_op =
        ScaleTwistPath::from_map_path_preserving(&changed.to_map_path().unwrap(), Some(&changed))
            .unwrap();
    assert_eq!(no_op, changed);
}

#[test]
fn chart_and_provider_domains_are_explicit_and_old_path_models_do_not_convert_implicitly() {
    assert!(ScaleTwistPath::from_map_path(&MapPath::constant(C)).is_err());
    assert!(ScaleTwistPath::from_map_path(&MapPath::constant_free(C)).is_err());
    assert!(ScaleTwistPath::constant([0.0, 0.0]).is_err());
    let original = ScaleTwistPath::constant(C).unwrap();
    let mut invalid = original.clone();
    invalid.chart = "unmarked-log/1".into();
    assert!(invalid.to_map_path().is_err());
    invalid = original.clone();
    invalid.version = "scale-twist-map-path/2".into();
    assert!(invalid.to_map_path().is_err());
    invalid = original.clone();
    invalid.nodes[0].scale_twist[0] = 0.0;
    assert!(invalid.validate_shape(3.0).is_err());
    invalid = original.clone();
    invalid.nodes[0].scale_twist[1] = 0.0;
    assert!(invalid.validate_shape(3.0).is_err());
    invalid = original;
    invalid.nodes[0].scale_twist = [-2.0, -std::f64::consts::PI];
    assert!(invalid.validate_shape(3.0).unwrap_err().contains("|c| < 2"));
    let mut value = serde_json::to_value(ScaleTwistPath::constant(C).unwrap()).unwrap();
    value["nodes"][0]["c"] = serde_json::json!(C);
    assert!(serde_json::from_value::<ScaleTwistPath>(value).is_err());
}

#[test]
fn coordinate_change_preserves_the_intrinsic_evaluator_and_reuses_unchanged_spans() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let original = span();
    let first = CompiledMapPath::compile(&original, 3.0).unwrap();
    let coordinates = ScaleTwistPath::from_map_path(&original).unwrap();
    let derived = coordinates.to_map_path().unwrap();
    let changed = CompiledMapPath::compile(&derived, 3.0).unwrap();
    for i in 0..61 {
        let t = 3.0 * i as f64 / 60.0;
        let a = first.evaluate(t).unwrap();
        let b = changed.evaluate(t).unwrap();
        for axis in 0..2 {
            near(a[axis], b[axis], 3e-10);
        }
    }
    let reused =
        CompiledMapPath::compile_reusing(&coordinates.to_map_path().unwrap(), 3.0, Some(&changed))
            .unwrap();
    assert!(reused.diagnostics().iter().all(|d| d.reused));
}

struct RestoreRaster;
impl Drop for RestoreRaster {
    fn drop(&mut self) {
        load_builtin_distance_field("mandelbrot_default").unwrap();
    }
}

#[test]
fn flat_map_limit_remains_c_cubic_and_is_not_a_flat_scale_twist_shortcut() {
    let _lock = global_test_mutex()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let _restore = RestoreRaster;
    let count = 513;
    let data = (0..count)
        .flat_map(|_| (0..count).map(|x| (-2.0 + 4.0 * x as f64 / (count - 1) as f64 + 2.5) as f32))
        .collect();
    set_distance_field_from_vec(data, count, count, -2.0, 2.0, -2.0, 2.0).unwrap();
    let geometry = MapGeometry {
        provider_version: AUTHORING_GEOMETRY_PROVIDER_VERSION.into(),
        raster_sha256: distance_field_identity().unwrap(),
        epsilon: 1e8,
        lambda_sq: 0.0,
        quality: GeometryQuality::RegularOnly,
        ..MapGeometry::default()
    };
    let times = [0.0, 0.5, 2.1, 3.0];
    let points = [[-1.1, 0.2], [-1.12, 0.25], [-1.18, 0.10], [-1.2, 0.18]];
    let mut map = MapPath::constant_bezier(points[0]);
    map.geometry = geometry;
    map.nodes[0].outgoing = Some(MapControlPoint {
        time: times[1],
        c: points[1],
    });
    map.nodes.push(MapNode {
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
    let spectral = ScaleTwistPath::from_map_path(&map).unwrap();
    let compiled = CompiledMapPath::compile(&spectral.to_map_path().unwrap(), 3.0).unwrap();
    let clock = CubicTime::new(times).unwrap();
    let u = 0.5;
    let actual = compiled.evaluate(clock.jet(u)[0]).unwrap();
    for axis in 0..2 {
        near(
            actual[axis],
            cubic_jet(points.map(|p| p[axis]), u)[0],
            3e-10,
        );
    }
    let controls = [
        spectral.nodes[0].scale_twist,
        spectral.nodes[0].outgoing.as_ref().unwrap().scale_twist,
        spectral.nodes[1].incoming.as_ref().unwrap().scale_twist,
        spectral.nodes[1].scale_twist,
    ];
    let flat_w = std::array::from_fn(|axis| cubic_jet(controls.map(|w| w[axis]), u)[0]);
    let shortcut = to_complex(flat_w).unwrap();
    assert!((actual[0] - shortcut[0]).hypot(actual[1] - shortcut[1]) > 1e-4);
}
