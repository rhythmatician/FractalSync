//! Generate controlled Shore/quartic auditions through the native project engine.
//! This is an offline experiment; it does not select a production metric.
use runtime_core::choreography_routing::Authored;
use runtime_core::distance_field::load_builtin_distance_field;
use runtime_core::geometry_provider::{
    AUTHORING_GEOMETRY_PROVIDER_VERSION, QUARTIC_METRIC_PROVIDER_VERSION,
};
use runtime_core::project::{CompiledProject, Marker, Project};
use runtime_core::project_map_path::{
    MapNode, MapPath, PlanningSensitivityMetric, PlanningSensitivityPolicy,
};
use runtime_core::project_spline::{EndpointContinuation, JetNode, Spline, SplineCoordinate};
use runtime_core::project_transport::AutomationClock;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::Path;

const DURATION: f64 = 10.0;
const DEPARTURE: f64 = 1.0;
const ARRIVAL: f64 = 9.0;
const FPS: u32 = 30;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Candidate {
    id: String,
    from: [f64; 2],
    to: [f64; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    zoom: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    camera_center: Option<[f64; 2]>,
}

fn project(candidate: &Candidate, sensitivity: bool) -> Result<Project, String> {
    let mut path = MapPath::constant(candidate.from);
    path.geometry.provider_version = AUTHORING_GEOMETRY_PROVIDER_VERSION.into();
    if sensitivity {
        path.geometry.sensitivity_metric = Some(PlanningSensitivityMetric {
            provider_version: QUARTIC_METRIC_PROVIDER_VERSION.into(),
            epsilon: 0.5,
            policy: PlanningSensitivityPolicy::OperationalContinuation,
        });
    }
    for (id, time, c) in [
        ("departure", DEPARTURE, candidate.from),
        ("arrival", ARRIVAL, candidate.to),
        ("end", DURATION, candidate.to),
    ] {
        path.nodes.push(MapNode {
            id: id.into(),
            time,
            c,
            jets: None,
            incoming: None,
            outgoing: None,
        });
    }
    let mut project = Project::new(&candidate.id, "Controlled metric audition", DURATION)?;
    project.instrument.scale_twist_path = None;
    project.instrument.c_path = Some(path);
    let center = candidate.camera_center.unwrap_or([0.0, 0.0]);
    for (id, value) in [
        ("camera.zoom", candidate.zoom.unwrap_or(1.3)),
        ("camera.center_real", center[0]),
        ("camera.center_imag", center[1]),
        ("camera.rotation", 0.0),
        ("color.palette_phase", 0.35),
        ("color.saturation", 0.85),
        ("color.brightness", 0.65),
    ] {
        project.set_authored_control(id, Authored::Constant { value }, None)?;
    }
    // The unchanged canonical shader adds 0.02 * time to its hue. Counteract
    // that shared presentation drift using native authored automation so that
    // all visible animation in this experiment is structural Julia motion.
    project.set_authored_control(
        "color.palette_phase",
        Authored::Spline {
            spline: Spline {
                time_coordinate: AutomationClock::SongSeconds,
                coordinate: SplineCoordinate::Linear,
                continuation: EndpointContinuation::Taylor,
                nodes: vec![JetNode {
                    id: "palette-drift-cancel".into(),
                    time: 0.0,
                    value: 0.35,
                    velocity: -0.02,
                    acceleration: 0.0,
                    jerk: 0.0,
                }],
            },
        },
        None,
    )?;
    project.markers = vec![
        Marker {
            id: "marker-departure".into(),
            label: "Depart".into(),
            time_seconds: DEPARTURE,
        },
        Marker {
            id: "marker-arrival".into(),
            label: "Arrive".into(),
            time_seconds: ARRIVAL,
        },
    ];
    Ok(project)
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::write(path, serde_json::to_vec(value)?)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let output = args
        .next()
        .ok_or("usage: metric_planning_audition OUTPUT_DIR [CANDIDATES_JSON]")?;
    let candidates: Vec<Candidate> = if let Some(input) = args.next() {
        serde_json::from_slice(&std::fs::read(input)?)?
    } else {
        [
            ("cardioid-to-063", [-0.25, 0.10], [-0.25, 0.63]),
            ("bulb-to-0245", [-1.0, 0.05], [-1.0, 0.245]),
        ]
        .into_iter()
        .map(|(id, from, to)| Candidate {
            id: id.into(),
            from,
            to,
            zoom: None,
            camera_center: None,
        })
        .collect()
    };
    load_builtin_distance_field("mandelbrot_default")?;
    let output = Path::new(&output);
    std::fs::create_dir_all(output)?;
    let mut results = Vec::new();
    for candidate in &candidates {
        if candidate.id.is_empty()
            || !candidate
                .id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-')
        {
            return Err("candidate id must contain only ASCII letters, digits or hyphens".into());
        }
        let mut pair = Vec::new();
        for (label, sensitivity) in [("shore", false), ("sensitivity", true)] {
            let input = project(candidate, sensitivity)?;
            let result = CompiledProject::compile(input.clone());
            match result {
                Err(error) => {
                    // A refused rerun must not leave an older successful
                    // export beside the new screening record.
                    for name in [
                        format!("{label}.fractalsync"),
                        format!("{label}-performance.json"),
                    ] {
                        match std::fs::remove_file(output.join(&candidate.id).join(name)) {
                            Ok(()) => (),
                            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                            Err(e) => return Err(e.into()),
                        }
                    }
                    eprintln!("{} {label}: REFUSED: {error}", candidate.id);
                    results.push(json!({"candidate": candidate, "metric": label, "status": "refused", "error": error}));
                }
                Ok(compiled) => {
                    let directory = output.join(&candidate.id);
                    std::fs::create_dir_all(&directory)?;
                    write_json(&directory.join(format!("{label}.fractalsync")), &input)?;
                    let frames = (0..(DURATION * f64::from(FPS)) as usize)
                        .map(|i| compiled.evaluate(i as f64 / f64::from(FPS), &BTreeMap::new()))
                        .collect::<Result<Vec<_>, _>>()?;
                    let samples: Vec<_> = frames
                        .iter()
                        .map(|f| {
                            [
                                f.parameters["julia.seed_real"],
                                f.parameters["julia.seed_imag"],
                            ]
                        })
                        .collect();
                    let diagnostics = compiled
                        .map_path()
                        .ok_or("missing compiled map")?
                        .diagnostics();
                    let departure = compiled.authored_c(DEPARTURE)?;
                    let arrival = compiled.authored_c(ARRIVAL)?;
                    if departure != candidate.from || arrival != candidate.to {
                        return Err("exact authored anchors were not preserved".into());
                    }
                    write_json(
                        &directory.join(format!("{label}-performance.json")),
                        &json!({"format":"fractalsync-performance", "version":1, "fps":FPS, "project":input, "frames":frames}),
                    )?;
                    results.push(json!({"candidate": candidate, "metric":label, "status":"compiled", "diagnostics":diagnostics}));
                    pair.push(samples);
                    eprintln!("{} {label}: compiled", candidate.id);
                }
            }
        }
        if pair.len() == 2 {
            let (index, separation) = pair[0]
                .iter()
                .zip(&pair[1])
                .enumerate()
                .map(|(i, (a, b))| (i, (a[0] - b[0]).hypot(a[1] - b[1])))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .ok_or("empty comparison")?;
            let middle = (DURATION * f64::from(FPS) / 2.0) as usize;
            results.push(json!({"candidate":candidate, "status":"paired", "max_parameter_separation":separation,
                "time_of_max_separation":index as f64 / f64::from(FPS),
                "midpoint_shore":pair[0][middle], "midpoint_sensitivity":pair[1][middle]}));
            eprintln!(
                "{} paired: max separation {separation:.6} at {:.3}s",
                candidate.id,
                index as f64 / f64::from(FPS)
            );
        }
        write_json(
            &output.join("screening.json"),
            &json!({"duration_seconds":DURATION,"fps":FPS,
            "departure_seconds":DEPARTURE,"arrival_seconds":ARRIVAL,"sensitivity_epsilon":0.5,"results":results}),
        )?;
    }
    Ok(())
}
