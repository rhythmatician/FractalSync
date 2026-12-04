use runtime_core::trajectory::{Jet, TrajectoryExecutor, TRAJECTORY_VERSION};
use runtime_core::trajectory_io::{decode_score, jet_values, position_pair, TrajectoryDocument};
use serde::Deserialize;
use serde_json::{json, Value};

fn document() -> Value {
    json!({
        "version": TRAJECTORY_VERSION,
        "knots": [
            {"time": 0.0, "jet": Jet::at_rest([-0.5, 0.2])},
            {"time": 2.0, "jet": Jet::at_rest([-10.0, 0.0])}
        ]
    })
}

#[test]
fn wire_version_and_unknown_fields_fail_closed() {
    for version in [
        json!("trajectory/0"),
        json!("trajectory/2"),
        json!(1),
        Value::Null,
    ] {
        let mut changed = document();
        changed["version"] = version;
        assert!(decode_score(&changed.to_string()).is_err());
    }
    for location in ["document", "knot", "jet"] {
        let mut changed = document();
        let object = match location {
            "document" => &mut changed,
            "knot" => &mut changed["knots"][0],
            _ => &mut changed["knots"][0]["jet"],
        };
        object["unsupported"] = json!(true);
        assert!(decode_score(&changed.to_string()).is_err());
    }
    let mut missing = document();
    missing.as_object_mut().unwrap().remove("version");
    assert!(decode_score(&missing.to_string()).is_err());
}

#[test]
fn invalid_knots_cannot_bypass_compilation_via_json() {
    let mut missing_derivative = document();
    missing_derivative["knots"][0]["jet"]
        .as_object_mut()
        .unwrap()
        .remove("jerk");
    assert!(decode_score(&missing_derivative.to_string()).is_err());
    for position in [json!([1.0]), json!([1.0, 2.0, 3.0]), json!([1.0, null])] {
        let mut malformed = document();
        malformed["knots"][0]["jet"]["position"] = position;
        assert!(decode_score(&malformed.to_string()).is_err());
    }
    for time in [0.0, -1.0] {
        let mut reordered = document();
        reordered["knots"][1]["time"] = json!(time);
        assert!(decode_score(&reordered.to_string()).is_err());
    }
    for derivative in ["velocity", "acceleration", "jerk"] {
        let mut moving_end = document();
        moving_end["knots"][1]["jet"][derivative] = json!([0.0, 0.25]);
        assert!(decode_score(&moving_end.to_string()).is_err());
    }
    let mut empty = document();
    empty["knots"] = json!([]);
    assert!(decode_score(&empty.to_string()).is_err());
    assert!(decode_score("{\"version\":\"trajectory/1\",\"knots\":NaN}").is_err());
}

#[test]
fn one_knot_is_a_stationary_score_and_wire_layout_is_shared() {
    let mut value = document();
    value["knots"].as_array_mut().unwrap().truncate(1);
    let score = decode_score(&value.to_string()).unwrap();
    for time in [-100.0, 0.0, 100.0] {
        assert_eq!(
            jet_values(score.sample(time).unwrap()),
            [-0.5, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
    }
    let jet = Jet {
        position: [1.0, 2.0],
        velocity: [3.0, 4.0],
        acceleration: [5.0, 6.0],
        jerk: [7.0, 8.0],
    };
    assert_eq!(jet_values(jet), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!(position_pair(&[-10.0, 0.0]).unwrap(), [-10.0, 0.0]);
    assert!(position_pair(&[]).is_err());
    assert!(position_pair(&[0.0, 0.0, 0.0]).is_err());
}

#[derive(Deserialize)]
struct Golden {
    trajectory_version: String,
    trajectory: GoldenTrajectory,
}

#[derive(Deserialize)]
struct GoldenTrajectory {
    document: TrajectoryDocument,
    samples: Vec<GoldenSample>,
    initial_time: f64,
    initial_position: [f64; 2],
    events: Vec<GoldenEvent>,
}

#[derive(Deserialize)]
struct GoldenSample {
    time: f64,
    values: [f64; 8],
}

#[derive(Deserialize)]
struct GoldenEvent {
    time: f64,
    target: Option<[f64; 2]>,
    duration: Option<f64>,
    values: [f64; 8],
}

fn assert_values(actual: [f64; 8], expected: [f64; 8]) {
    for (actual, expected) in actual.into_iter().zip(expected) {
        assert!((actual - expected).abs() <= 2e-10 * expected.abs().max(1.0));
    }
}

#[test]
fn saved_golden_document_and_live_events_use_the_current_executor_contract() {
    let golden: Golden =
        serde_json::from_str(include_str!("../../shared/golden_vectors.json")).unwrap();
    assert_eq!(golden.trajectory_version, TRAJECTORY_VERSION);
    let trajectory = golden.trajectory;
    let score = trajectory.document.compile().unwrap();
    for sample in trajectory.samples {
        assert_values(
            jet_values(score.sample(sample.time).unwrap()),
            sample.values,
        );
    }
    let mut executor = TrajectoryExecutor::new(
        trajectory.initial_time,
        Jet::at_rest(trajectory.initial_position),
    )
    .unwrap();
    for event in trajectory.events {
        let state = match (event.target, event.duration) {
            (Some(target), Some(duration)) => {
                executor.retarget(event.time, target, duration).unwrap()
            }
            (None, None) => executor.advance(event.time).unwrap(),
            _ => panic!("golden event must supply target and duration together"),
        };
        assert_values(jet_values(state), event.values);
    }
}
