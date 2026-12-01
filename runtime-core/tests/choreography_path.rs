use runtime_core::choreography_path::{
    apply_verse2_path, map_metric_grid_route, sample_metric_route, PathPlan, PathPoint,
};
use runtime_core::manifold::ManifoldConfig;

fn point(id: &str, time: f64, re: f64, im: f64) -> PathPoint {
    PathPoint {
        id: id.into(),
        time,
        c_re: re,
        c_im: im,
    }
}

#[test]
fn metric_route_pins_both_endpoints_and_stays_finite() {
    let start = num_complex::Complex64::new(-0.2, -0.2);
    let end = num_complex::Complex64::new(-0.25, -0.25);
    let route = map_metric_grid_route(start, end, &ManifoldConfig::default()).unwrap();
    assert!((sample_metric_route(&route, 0.).unwrap() - start).norm() < 1e-14);
    assert!((sample_metric_route(&route, 1.).unwrap() - end).norm() < 1e-14);
    assert!(sample_metric_route(&route, 0.5).unwrap().norm().is_finite());
}

#[test]
fn unchanged_waypoints_preserve_every_approved_frame() {
    let points = vec![
        point("start", 178.68, -0.2, -0.2),
        point("end", 203.55, -0.25, -0.25),
    ];
    let plan = PathPlan {
        interpolation: "map_metric_grid".into(),
        reference_points: points.clone(),
        points,
    };
    let frames = vec![[0.1; 10]; 13_000];
    assert_eq!(
        apply_verse2_path(&frames, 60., &plan, &ManifoldConfig::default()).unwrap(),
        frames
    );
}

#[test]
fn changing_identity_or_time_is_rejected() {
    let reference = vec![
        point("start", 178.68, -0.2, -0.2),
        point("end", 203.55, -0.25, -0.25),
    ];
    let mut changed = reference.clone();
    changed[1].time += 0.1;
    let plan = PathPlan {
        interpolation: "map_metric_grid".into(),
        reference_points: reference,
        points: changed,
    };
    assert!(apply_verse2_path(
        &vec![[0.; 10]; 13_000],
        60.,
        &plan,
        &ManifoldConfig::default()
    )
    .is_err());
}

#[test]
fn moving_a_waypoint_changes_only_the_verse_seed() {
    let reference = vec![
        point("start", 178.68, -0.2, -0.2),
        point("end", 203.55, -0.25, -0.25),
    ];
    let mut changed = reference.clone();
    changed[1].c_re -= 0.01;
    let plan = PathPlan {
        interpolation: "map_metric_grid".into(),
        reference_points: reference,
        points: changed,
    };
    let frames = vec![[0.1; 10]; 13_000];
    let edited = apply_verse2_path(&frames, 60., &plan, &ManifoldConfig::default()).unwrap();
    assert_ne!(edited[12_000][0], frames[12_000][0]);
    assert_eq!(edited[0], frames[0]);
    assert_eq!(edited[12_000][2..], frames[12_000][2..]);
    assert_eq!(edited[12_300], frames[12_300]);
}
