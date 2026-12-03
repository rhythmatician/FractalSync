//! Controlled construction ablation on the previously unresolved corridor.
//!
//! Usage: sensitivity_atlas_refinement OUTPUT [all|legacy|fair|motion|taylor|combined]
//!        [--replay]
//!        sensitivity_atlas_refinement OUTPUT --summarize
//!
//! Every case has the same parameter domain, residual tolerance and numerical
//! search limits. Prefix counts do not measure arithmetic work: Taylor bounds
//! perform more operations per evaluated prefix. Construction time is reported
//! separately. The optional replay applies to the selected case, or only to the
//! combined case when all five cases are requested.
//! Individual runs retain their own reports. Summarization reads all five saved
//! reports, checks their configurations and query fixtures, and only replaces the
//! aggregate if every case completed successfully. It does not replay evidence.

use num_complex::Complex64;
use runtime_core::sensitivity_atlas::{
    AtlasArtifact, BuildConfig, CoordinateChart, EnclosureMethod, MotionDomainGuard, PreparedAtlas,
    RefinementOrder, ATLAS_VERSION,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Case {
    Legacy,
    Fair,
    Motion,
    Taylor,
    Combined,
}

const CASES: [Case; 5] = [
    Case::Legacy,
    Case::Fair,
    Case::Motion,
    Case::Taylor,
    Case::Combined,
];

impl Case {
    fn name(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Fair => "fair",
            Self::Motion => "motion",
            Self::Taylor => "taylor",
            Self::Combined => "combined",
        }
    }

    fn config(self) -> BuildConfig {
        BuildConfig {
            chart: CoordinateChart::Cartesian,
            bounds: [[-12.0, -3.0], [-0.25, 0.25]],
            residual_tolerance: 0.02,
            max_tile_depth: 6,
            max_leaves: 16,
            max_boundary_depth: 8,
            max_boundary_segments: 64,
            max_prefixes: 127,
            max_address_depth: 12,
            refinement_order: if self == Self::Legacy {
                RefinementOrder::DepthFirst
            } else {
                RefinementOrder::LargestAreaFirst
            },
            enclosure_method: if matches!(self, Self::Taylor | Self::Combined) {
                EnclosureMethod::CenteredTaylor
            } else {
                EnclosureMethod::Box
            },
            motion_domain: if matches!(self, Self::Motion | Self::Combined) {
                MotionDomainGuard::PointwiseDisks
            } else {
                MotionDomainGuard::CommonDisk
            },
        }
    }
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    std::fs::write(path, text).map_err(|e| e.to_string())
}

fn query_report(atlas: &PreparedAtlas, c: Complex64) -> Value {
    match atlas.query(c) {
        Ok(sample) => json!({
            "parameter": [c.re, c.im],
            "status": "accepted",
            "log_gain": sample.jet.log_gain,
            "analytic_gain": sample.jet.log_gain.exp(),
            "residual_upper": sample.residual_upper,
            "intersected_tiles": sample.intersected_tiles,
            "gradient": sample.jet.gradient,
            "hessian": sample.jet.hessian
        }),
        Err(error) => json!({
            "parameter": [c.re, c.im],
            "status": "refused",
            "reason": error
        }),
    }
}

fn real_axis_report(atlas: &PreparedAtlas) -> Value {
    let mut accepted = 0;
    let mut refusals = BTreeMap::<String, usize>::new();
    let mut samples = Vec::with_capacity(257);
    for i in 0..=256 {
        // These binary-rational positions are exactly represented in binary64.
        let real = -12.0 + 9.0 * i as f64 / 256.0;
        let parameter = Complex64::new(real, 0.0);
        match atlas.query(parameter) {
            Ok(sample) => {
                accepted += 1;
                samples.push(json!({
                    "real": real,
                    "status": "accepted",
                    "residual_upper": sample.residual_upper,
                    "intersected_tiles": sample.intersected_tiles
                }));
            }
            Err(reason) => {
                *refusals.entry(reason.into()).or_default() += 1;
                samples.push(json!({"real": real, "status": "refused", "reason": reason}));
            }
        }
    }
    json!({
        "sample_count": samples.len(),
        "accepted_count": accepted,
        "refusal_counts": refusals,
        "samples": samples,
        "scope": "Runtime availability diagnostics along 257 real-axis points; these samples are not the source of tile certificates or a continuous-path certificate."
    })
}

fn run_case(output: &Path, case: Case, replay: bool) -> Result<(Value, bool), String> {
    let name = case.name();
    let config = case.config();
    let artifact_name = format!("{name}.atlas.json");
    let report_path = output.join(format!("{name}.report.json"));
    // An interrupted rerun must not leave its older result looking current.
    write_json(
        &report_path,
        &json!({
            "name": name,
            "version": ATLAS_VERSION,
            "configuration": config,
            "build_outcome": "pending"
        }),
    )?;
    println!("building {name}");
    let start = Instant::now();
    let built = AtlasArtifact::build(config.clone());
    let build_seconds = start.elapsed().as_secs_f64();
    let (artifact, prepared) = match built {
        Ok(result) => result,
        Err(error) => {
            let report = json!({
                "name": name,
                "version": ATLAS_VERSION,
                "configuration": config,
                "build_outcome": "error",
                "build_seconds": build_seconds,
                "error": error
            });
            write_json(&report_path, &report)?;
            println!("{name}: construction error after {build_seconds:.3}s");
            return Ok((report, false));
        }
    };

    let serialized = artifact.to_json()?;
    std::fs::write(output.join(&artifact_name), &serialized).map_err(|e| e.to_string())?;
    let stats = artifact.statistics();
    let center = query_report(&prepared, Complex64::new(-10.0, 0.0));
    let axis = real_axis_report(&prepared);
    let mut report = json!({
        "name": name,
        "version": ATLAS_VERSION,
        "configuration": config,
        "build_outcome": "completed",
        "build_seconds": build_seconds,
        "statistics": stats,
        "artifact": artifact_name,
        "evidence_json_bytes": serialized.len(),
        "prepared_runtime_bytes": prepared.runtime_bytes(),
        "minus_ten_query": center,
        "real_axis_queries": axis,
        "replay": {"status": if replay {"pending"} else {"not_requested"}},
        "value_scope": "Exact-rational upper enclosure of k/|B| under the documented conventional analytic premises; binary64 field-evaluation error and true-supremum derivative accuracy are not included."
    });
    // Keep every completed case even if a later case or replay fails.
    write_json(&report_path, &report)?;
    println!(
        "{name}: {} accepted / {} unresolved leaves, {:.6}% chart area, {} / 257 real-axis queries accepted, {:.3}s build",
        stats.accepted_leaves,
        stats.unresolved_leaves,
        100.0 * stats.accepted_chart_area_fraction,
        report["real_axis_queries"]["accepted_count"],
        build_seconds
    );

    let mut succeeded = true;
    if replay {
        println!("replaying {name} evidence");
        let start = Instant::now();
        match AtlasArtifact::verify_and_load(&serialized) {
            Ok((loaded_artifact, loaded)) => {
                let same_center = query_report(&loaded, Complex64::new(-10.0, 0.0)) == center;
                let same_axis = real_axis_report(&loaded) == axis;
                let same_artifact = loaded_artifact.to_json()? == serialized;
                succeeded = same_center && same_axis && same_artifact;
                report["replay"] = json!({
                    "status": if succeeded {"passed"} else {"roundtrip_mismatch"},
                    "seconds": start.elapsed().as_secs_f64(),
                    "center_query_matches": same_center,
                    "all_257_axis_queries_match": same_axis,
                    "serialized_artifact_matches": same_artifact
                });
            }
            Err(error) => {
                succeeded = false;
                report["replay"] = json!({
                    "status": "failed",
                    "seconds": start.elapsed().as_secs_f64(),
                    "error": error
                });
            }
        }
        write_json(&report_path, &report)?;
        println!("{name} replay: {}", report["replay"]["status"]);
    }
    Ok((report, succeeded))
}

fn read_completed_report(output: &Path, case: Case) -> Result<Value, String> {
    let name = case.name();
    let report_path = output.join(format!("{name}.report.json"));
    let text = std::fs::read_to_string(&report_path)
        .map_err(|e| format!("cannot read {}: {e}", report_path.display()))?;
    let report: Value = serde_json::from_str(&text)
        .map_err(|e| format!("invalid JSON in {}: {e}", report_path.display()))?;
    let expected_config = serde_json::to_value(case.config()).map_err(|e| e.to_string())?;
    if report["name"] != name
        || report["version"] != ATLAS_VERSION
        || report["configuration"] != expected_config
    {
        return Err(format!(
            "{name}: incompatible case name, version, or configuration"
        ));
    }
    if report["build_outcome"] != "completed" {
        return Err(format!(
            "{name}: construction is not completed (status {}, error {})",
            report["build_outcome"], report["error"]
        ));
    }
    match report["replay"]["status"].as_str() {
        Some("not_requested") => {}
        Some("passed")
            if report["replay"]["center_query_matches"] == true
                && report["replay"]["all_257_axis_queries_match"] == true
                && report["replay"]["serialized_artifact_matches"] == true => {}
        _ => {
            return Err(format!(
                "{name}: replay is pending, failed, or malformed: {}",
                report["replay"]
            ));
        }
    }
    if !report["build_seconds"]
        .as_f64()
        .is_some_and(|seconds| seconds >= 0.0)
        || report["prepared_runtime_bytes"].as_u64().is_none()
        || report["value_scope"].as_str().is_none()
    {
        return Err(format!(
            "{name}: missing or invalid completed-report fields"
        ));
    }

    let artifact_name = format!("{name}.atlas.json");
    if report["artifact"] != artifact_name {
        return Err(format!("{name}: unexpected artifact filename"));
    }
    let artifact_path = output.join(&artifact_name);
    let artifact_bytes = std::fs::read(&artifact_path)
        .map_err(|e| format!("cannot read {}: {e}", artifact_path.display()))?;
    if report["evidence_json_bytes"].as_u64() != Some(artifact_bytes.len() as u64) {
        return Err(format!(
            "{name}: saved artifact length does not match the report"
        ));
    }
    let artifact_json: Value = serde_json::from_slice(&artifact_bytes)
        .map_err(|e| format!("{name}: invalid artifact JSON: {e}"))?;
    if artifact_json["version"] != ATLAS_VERSION || artifact_json["config"] != expected_config {
        return Err(format!(
            "{name}: saved artifact has incompatible version or configuration"
        ));
    }
    let artifact: AtlasArtifact = serde_json::from_value(artifact_json)
        .map_err(|e| format!("{name}: invalid artifact schema: {e}"))?;
    let statistics = serde_json::to_value(artifact.statistics()).map_err(|e| e.to_string())?;
    if report["statistics"] != statistics {
        return Err(format!(
            "{name}: saved artifact statistics do not match the report; saved={}, recomputed={statistics}",
            report["statistics"]
        ));
    }

    let center = &report["minus_ten_query"];
    if center["parameter"] != json!([-10.0, 0.0])
        || !matches!(center["status"].as_str(), Some("accepted" | "refused"))
    {
        return Err(format!(
            "{name}: missing or incompatible c=-10 query fixture"
        ));
    }
    let axis = &report["real_axis_queries"];
    let samples = axis["samples"]
        .as_array()
        .ok_or_else(|| format!("{name}: missing real-axis query samples"))?;
    if axis["sample_count"] != 257 || samples.len() != 257 {
        return Err(format!(
            "{name}: real-axis query fixture must have 257 samples"
        ));
    }
    let mut accepted = 0;
    let mut refusals = BTreeMap::<String, usize>::new();
    for (i, sample) in samples.iter().enumerate() {
        if sample["real"].as_f64() != Some(-12.0 + 9.0 * i as f64 / 256.0) {
            return Err(format!(
                "{name}: incompatible real-axis fixture at sample {i}"
            ));
        }
        match sample["status"].as_str() {
            Some("accepted") => accepted += 1,
            Some("refused") => {
                let reason = sample["reason"]
                    .as_str()
                    .ok_or_else(|| format!("{name}: missing refusal reason at sample {i}"))?;
                *refusals.entry(reason.into()).or_default() += 1;
            }
            _ => {
                return Err(format!(
                    "{name}: missing or invalid query result at sample {i}"
                ))
            }
        }
    }
    if axis["accepted_count"] != accepted || axis["refusal_counts"] != json!(refusals) {
        return Err(format!(
            "{name}: real-axis query totals do not match their samples"
        ));
    }
    Ok(report)
}

fn summarize(output: &Path) -> Result<(), String> {
    let mut reports = Vec::with_capacity(CASES.len());
    let mut errors = Vec::new();
    for case in CASES {
        match read_completed_report(output, case) {
            Ok(report) => reports.push(report),
            Err(error) => errors.push(error),
        }
    }
    if !errors.is_empty() {
        return Err(format!(
            "comparison.json was not replaced; all five completed cases are required:\n{}",
            errors.join("\n")
        ));
    }
    let rustc = std::process::Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .filter(|result| result.status.success())
        .map(|result| String::from_utf8_lossy(&result.stdout).trim().to_string());
    let comparison = json!({
        "version": ATLAS_VERSION,
        "selection": "all",
        "complete": true,
        "source_reports": CASES.map(|case| format!("{}.report.json", case.name())),
        "environment": {
            "os": std::env::consts::OS,
            "architecture": std::env::consts::ARCH,
            "debug_assertions": cfg!(debug_assertions),
            "rustc": rustc,
            "scope": "Summary-generation process; per-case construction timings may come from separate invocations."
        },
        "cases": reports,
        "limitations": [
            "All cases use the identical corridor, residual tolerance, leaf/depth limits, segment budget, and prefix budget recorded in each configuration.",
            "Equal prefix counts do not imply equal arithmetic work or wall time. Centered Taylor enclosures evaluate additional derivative expressions.",
            "Covered chart area comes from accepted tiles. The real-axis point diagnostics are not used to infer coverage or to supply proofs.",
            "Unresolved regions are retained and refused, not filled or extrapolated. No result is forced to meet a coverage target.",
            "The axis query checks do not establish continuous Physics availability or fidelity of natural-supremum derivatives. This benchmark changes no live Physics behavior.",
            "Construction and optional certificate replay are reported separately. No runtime-query speed comparison is performed in this construction ablation.",
            "Aggregation checks saved report configurations, fixtures, artifact presence, byte counts, and statistics. It does not replay certificates; each case retains its own replay status."
        ]
    });
    let comparison_path = output.join("comparison.json");
    write_json(&comparison_path, &comparison)?;
    println!("saved {}", comparison_path.display());
    Ok(())
}

fn main() -> Result<(), String> {
    let mut arguments = std::env::args().skip(1);
    let output = arguments
        .next()
        .unwrap_or_else(|| "tmp/sensitivity-atlas-round2".into());
    let selection = arguments.next().unwrap_or_else(|| "all".into());
    let replay = match arguments.next().as_deref() {
        None => false,
        Some("--replay") => true,
        Some(value) => return Err(format!("unrecognized option {value}; expected --replay")),
    };
    if arguments.next().is_some() {
        return Err("too many arguments".into());
    }
    let output = Path::new(&output);
    if selection == "--summarize" {
        if replay {
            return Err(
                "--summarize reads saved reports; --replay requires a case selection".into(),
            );
        }
        return summarize(output);
    }
    let selected: Vec<_> = CASES
        .into_iter()
        .filter(|case| selection == "all" || case.name() == selection)
        .collect();
    if selected.is_empty() {
        return Err(format!(
            "unknown case {selection}; choose all, legacy, fair, motion, taylor, combined, or --summarize"
        ));
    }
    std::fs::create_dir_all(output).map_err(|e| e.to_string())?;
    let mut succeeded = true;
    for case in selected {
        let replay_case = replay && (selection != "all" || case == Case::Combined);
        let (_, success) = run_case(output, case, replay_case)?;
        succeeded &= success;
    }
    if !succeeded {
        return Err("one or more cases failed construction or requested replay; individual reports were retained and comparison.json was not replaced".into());
    }
    if selection == "all" {
        summarize(output)
    } else {
        println!(
            "saved {selection}.report.json; run OUTPUT --summarize after all five cases finish"
        );
        Ok(())
    }
}
