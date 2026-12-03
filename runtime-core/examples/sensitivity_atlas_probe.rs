//! Reproduce bounded exterior-atlas builds and native prepared-query timings.
//!
//! Run with `cargo run --release -p runtime_core --features
//! experimental-sensitivity-atlas --example sensitivity_atlas_probe -- OUTPUT`.
//! The raster timing uses its own supported domain and a different scalar field.
//! It is an operation-cost comparison, not a replacement or Physics speedup test.

use num_complex::Complex64;
use runtime_core::distance_field::load_builtin_distance_field;
use runtime_core::geometry_provider::{GeometryProvider, RasterBridgeProvider};
use runtime_core::sensitivity_atlas::field::{exterior_preimage_jet, SensitivityJet};
use runtime_core::sensitivity_atlas::{
    AtlasArtifact, BuildConfig, CoordinateChart, EnclosureMethod, MotionDomainGuard, PreparedAtlas,
    RefinementOrder, ATLAS_VERSION,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

const QUERIES_PER_BATCH: usize = 10_000;
const TIMING_BATCHES: usize = 7;

fn parameter(i: usize, center: Complex64) -> Complex64 {
    center
        + Complex64::new(
            ((i % 101) as f64 - 50.0) * 0.00002,
            (((i * 37) % 101) as f64 - 50.0) * 0.00002,
        )
}

fn benchmark(mut query: impl FnMut(usize) -> Result<(), String>) -> Result<Value, String> {
    for i in 0..256 {
        query(i)?;
    }
    let mut ns_per_query = Vec::with_capacity(TIMING_BATCHES);
    for batch in 0..TIMING_BATCHES {
        let start = Instant::now();
        for i in 0..QUERIES_PER_BATCH {
            query(black_box(i + batch * QUERIES_PER_BATCH))?;
        }
        ns_per_query.push(start.elapsed().as_nanos() as f64 / QUERIES_PER_BATCH as f64);
    }
    let mut sorted = ns_per_query.clone();
    sorted.sort_by(f64::total_cmp);
    Ok(json!({
        "queries_per_batch": QUERIES_PER_BATCH,
        "batches": TIMING_BATCHES,
        "ns_per_query_batches": ns_per_query,
        "min_ns_per_query": sorted[0],
        "median_ns_per_query": sorted[TIMING_BATCHES / 2],
        "max_ns_per_query": sorted[TIMING_BATCHES - 1]
    }))
}

fn atlas_benchmarks(atlas: &PreparedAtlas) -> Result<Value, String> {
    let center = Complex64::new(-10.0, 0.0);
    let prepared_jet = benchmark(|i| {
        black_box(atlas.query(black_box(parameter(i, center)))?);
        Ok(())
    })?;
    let regularized_metric_connection = benchmark(|i| {
        let jet = atlas
            .query(black_box(parameter(i, center)))?
            .jet
            .regularize(black_box(0.25))?;
        black_box(conformal_metric_and_connection(jet));
        Ok(())
    })?;
    Ok(json!({
        "parameter_center": [center.re, center.im],
        "parameter_half_width": 0.001,
        "prepared_log_gain_jet": prepared_jet,
        "prepared_regularized_metric_and_connection": regularized_metric_connection,
        "epsilon": 0.25,
        "scope": "Immutable prepared lookup plus the analytic field; no integration, potential, rendering, address search, or allocation in atlas query."
    }))
}

/// Diagnostic conformal candidate G=exp(2h)I, Gamma^i_jk from the same jet.
/// This deliberately does not route sensitivity through the signed-distance seam.
fn conformal_metric_and_connection(jet: SensitivityJet) -> (f64, [[[f64; 2]; 2]; 2]) {
    let mut connection = [[[0.0; 2]; 2]; 2];
    for (i, component) in connection.iter_mut().enumerate() {
        for (j, row) in component.iter_mut().enumerate() {
            for (k, value) in row.iter_mut().enumerate() {
                *value = if i == j { jet.gradient[k] } else { 0.0 }
                    + if i == k { jet.gradient[j] } else { 0.0 }
                    - if j == k { jet.gradient[i] } else { 0.0 };
            }
        }
    }
    ((2.0 * jet.log_gain).exp(), connection)
}

fn build_fixture(
    output: &Path,
    name: &str,
    config: BuildConfig,
    require_center: bool,
) -> Result<(Value, PreparedAtlas), String> {
    println!("building {name}");
    let start = Instant::now();
    let (artifact, prepared) = AtlasArtifact::build(config.clone())?;
    let build_seconds = start.elapsed().as_secs_f64();
    let statistics = artifact.statistics();
    let serialized = artifact.to_json()?;
    let file_name = format!("{name}.json");
    std::fs::write(output.join(&file_name), &serialized).map_err(|e| e.to_string())?;
    let center_query = match prepared.query(Complex64::new(-10.0, 0.0)) {
        Ok(sample) => json!({
            "status": "accepted",
            "log_gain": sample.jet.log_gain,
            "analytic_gain": sample.jet.log_gain.exp(),
            "residual_upper": sample.residual_upper,
            "intersected_tiles": sample.intersected_tiles,
            "gradient": sample.jet.gradient,
            "hessian": sample.jet.hessian
        }),
        Err(error) => {
            if require_center {
                return Err(format!(
                    "{name}: required c=-10 query was not accepted: {error}"
                ));
            }
            json!({"status": "unresolved", "reason": error})
        }
    };
    println!(
        "{name}: {} accepted, {} unresolved, {:.1}% chart area, {:.3}s build",
        statistics.accepted_leaves,
        statistics.unresolved_leaves,
        100.0 * statistics.accepted_chart_area_fraction,
        build_seconds
    );
    Ok((
        json!({
            "name": name,
            "artifact": file_name,
            "configuration": config,
            "build_seconds": build_seconds,
            "statistics": statistics,
            "evidence_json_bytes": serialized.len(),
            "prepared_runtime_bytes": prepared.runtime_bytes(),
            "center_query": center_query,
            "value_scope": "Upper envelope for k/|B| from exact rational boundary arithmetic and conventional analytic premises. Binary64 field-evaluation error is not included; no supremum-derivative certificate."
        }),
        prepared,
    ))
}

fn main() -> Result<(), String> {
    let output = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "tmp/sensitivity-atlas".into());
    let output = Path::new(&output);
    std::fs::create_dir_all(output).map_err(|e| e.to_string())?;

    let compact = BuildConfig {
        // Preserve the recorded first-round baseline after fresh-build defaults
        // change. The refinement example compares the newer construction modes.
        enclosure_method: EnclosureMethod::Box,
        refinement_order: RefinementOrder::DepthFirst,
        motion_domain: MotionDomainGuard::CommonDisk,
        max_leaves: 16,
        max_boundary_depth: 8,
        max_boundary_segments: 128,
        max_prefixes: 127,
        max_address_depth: 12,
        ..BuildConfig::default()
    };
    let (cartesian, cartesian_atlas) =
        build_fixture(output, "cartesian_local", compact.clone(), true)?;
    let (multiplier, multiplier_atlas) = build_fixture(
        output,
        "multiplier_local",
        BuildConfig {
            chart: CoordinateChart::Multiplier,
            bounds: [[-5.5, -5.25], [-0.03125, 0.03125]],
            ..compact.clone()
        },
        true,
    )?;
    let (corridor, _) = build_fixture(
        output,
        "cartesian_corridor",
        BuildConfig {
            bounds: [[-12.0, -3.0], [-0.25, 0.25]],
            residual_tolerance: 0.02,
            max_boundary_segments: 64,
            ..compact
        },
        false,
    )?;

    let analytic = benchmark(|i| {
        black_box(exterior_preimage_jet(black_box(parameter(
            i,
            Complex64::new(-10.0, 0.0),
        )))?);
        Ok(())
    })?;
    let cartesian_timings = atlas_benchmarks(&cartesian_atlas)?;
    let multiplier_timings = atlas_benchmarks(&multiplier_atlas)?;

    let loading = Instant::now();
    let (rows, columns, xmin, xmax, ymin, ymax) =
        load_builtin_distance_field("mandelbrot_default")?;
    let raster_load_seconds = loading.elapsed().as_secs_f64();
    let raster = RasterBridgeProvider::default();
    let raster_center = Complex64::new(0.4, 0.1);
    let mut validity_counts = BTreeMap::<String, usize>::new();
    for i in 0..101 {
        let sample = raster.query(parameter(i, raster_center), 0.25)?;
        *validity_counts
            .entry(sample.validity.as_str().to_string())
            .or_default() += 1;
    }
    let raster_timing = benchmark(|i| {
        black_box(raster.query(black_box(parameter(i, raster_center)), black_box(0.25))?);
        Ok(())
    })?;
    let c_abs = 10.0_f64;
    let r = (1.0 + (1.0 + 4.0 * c_abs).sqrt()) / 2.0;
    let real_formula_gain = (r - 1.0) / ((2.0 * r - 1.0) * (c_abs - r).sqrt());
    let baseline_gain = exterior_preimage_jet(Complex64::new(-10.0, 0.0))?
        .log_gain
        .exp();
    let rustc_version = std::process::Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .filter(|result| result.status.success())
        .map(|result| String::from_utf8_lossy(&result.stdout).trim().to_string());
    let report = json!({
        "version": ATLAS_VERSION,
        "environment": {
            "os": std::env::consts::OS,
            "architecture": std::env::consts::ARCH,
            "debug_assertions": cfg!(debug_assertions),
            "rustc": rustc_version
        },
        "fixtures": [cartesian, multiplier, corridor],
        "real_axis_reference": {
            "parameter": [-10.0, 0.0],
            "conventional_exact_formula_evaluated_in_binary64": real_formula_gain,
            "analytic_branch_evaluated_in_binary64": baseline_gain,
            "absolute_difference": (real_formula_gain - baseline_gain).abs(),
            "scope": "Regression against the conventional real-axis formula, not a new proof."
        },
        "timings": {
            "analytic_log_gain_jet_without_atlas": analytic,
            "cartesian_atlas": cartesian_timings,
            "multiplier_atlas": multiplier_timings,
            "raster_bridge": {
                "parameter_center": [raster_center.re, raster_center.im],
                "parameter_half_width": 0.001,
                "epsilon": 0.25,
                "provider_version": raster.provider_version(),
                "validity_counts_for_101_distinct_points": validity_counts,
                "signed_distance_jet": raster_timing,
                "load_seconds_excluded_from_query_timings": raster_load_seconds,
                "raster_values_bytes": rows * columns * std::mem::size_of::<f32>(),
                "raster_shape": [rows, columns],
                "raster_bounds": [[xmin, xmax], [ymin, ymax]]
            }
        },
        "limitations": [
            "Build and load costs are excluded from warm prepared-query timings; results describe this native process, not a browser or frame budget.",
            "The atlas and raster measure different fields over different supported domains. Timings do not establish equal quality, global memory savings, or faster complete Physics.",
            "The two compact chart fixtures cover different physical sets; their build counts are not a controlled chart-efficiency comparison.",
            "Accepted area is measured in each chart. Unresolved leaves remain unsupported and are not filled or extrapolated.",
            "The analytic operational field is smooth within its branch domain; the certificate controls gain values only, not derivatives of the exact supremum.",
            "This probe does not modify the logarithmic exterior bowl, Shore authority, live provider, controls, or integrator."
        ]
    });
    let report_path = output.join("report.json");
    let serialized_report = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    std::fs::write(&report_path, serialized_report).map_err(|e| e.to_string())?;
    println!("saved {}", report_path.display());
    println!(
        "{}",
        serde_json::to_string_pretty(&report["timings"]).map_err(|e| e.to_string())?
    );
    Ok(())
}
