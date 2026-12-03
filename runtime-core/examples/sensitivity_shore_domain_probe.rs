//! Replayable near-Shore exterior certificates; no live Physics path.
//!
//! The squares shrink with their distance to -2. They are disjoint patches,
//! not a continuous certified corridor and not a certificate at the Shore.

use num_complex::Complex64;
use num_traits::{One, ToPrimitive};
use runtime_core::sensitivity_atlas::certificate::{
    certify_with_method, validate_cauchy_domain, validate_domain, EnclosureMethod, SearchBudget,
    Termination,
};
use runtime_core::sensitivity_atlas::interval::{ComplexInterval, Interval, Rational};
use runtime_core::sensitivity_atlas::{
    AtlasArtifact, Box2, BuildConfig, CoordinateChart, MotionDomainGuard, RefinementOrder,
};
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;

fn exact(x: f64) -> Rational {
    Rational::from_float(x).expect("finite diagnostic coordinate")
}

fn upper(value: &Rational) -> f64 {
    let mut f = value.to_f64().expect("representable diagnostic bound");
    if exact(f) < *value {
        f = f.next_up();
    }
    f
}

fn rectangle(bounds: Box2) -> ComplexInterval {
    ComplexInterval::new(
        Interval::new(exact(bounds[0][0]), exact(bounds[0][1])).unwrap(),
        Interval::new(exact(bounds[1][0]), exact(bounds[1][1])).unwrap(),
    )
}

fn patch(x: f64) -> Box2 {
    let halfwidth = (-x - 2.0) / 4096.0;
    [[x - halfwidth, x + halfwidth], [-halfwidth, halfwidth]]
}

fn main() -> Result<(), String> {
    let output = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "tmp/sensitivity-shore-domain".into());
    let directory = Path::new(&output);
    std::fs::create_dir_all(directory).map_err(|e| e.to_string())?;
    let budget = SearchBudget {
        max_prefixes: 2047,
        max_depth: 24,
    };
    let target = Rational::one() + exact(0.02);
    let mut rows = Vec::new();
    for x in [
        -2.5,
        -2.375,
        -2.25,
        -2.125,
        -2.0625,
        -2.03125,
        -2.015625,
        -2.00390625,
        -2.0009765625,
        -2.0 - 2.0_f64.powi(-16),
        -2.0 - 2.0_f64.powi(-20),
    ] {
        let bounds = patch(x);
        let c = rectangle(bounds);
        let domain = validate_cauchy_domain(&c).map_err(|e| e.to_string())?;
        let start = Instant::now();
        let result = certify_with_method(&c, &target, budget, EnclosureMethod::CauchyBox)
            .map_err(|e| e.to_string())?;
        if result.termination != Termination::Certified || result.upper > target {
            return Err(format!(
                "requested patch at {x} failed: {:?}",
                result.termination
            ));
        }
        let row = json!({
            "center":[x,0.0],"distance_from_minus_two":-x-2.0,
            "bounds":bounds,"halfwidth":bounds[1][1],
            "parameter_radius_exact":domain.parameter_radius.to_string(),
            "initial_response_upper_exact":domain.response_upper.to_string(),
            "legacy_domain_accepted":validate_domain(&c).is_ok(),
            "termination":format!("{:?}",result.termination),
            "lower_exact":result.lower.to_string(),"upper_exact":result.upper.to_string(),
            "upper_binary64":upper(&result.upper),
            "prefixes":result.evaluated_prefixes,"depth":result.max_depth,
            "seconds":start.elapsed().as_secs_f64()
        });
        println!(
            "c={x}, halfwidth={}, prefixes={}, upper={}, time={}s",
            bounds[1][1],
            result.evaluated_prefixes,
            upper(&result.upper),
            row["seconds"]
        );
        rows.push(row);
    }

    // The ordinary portable format must prove all four continuous boundary edges.
    let center = -2.0 - 2.0_f64.powi(-20);
    let bounds = patch(center);
    let config = BuildConfig {
        chart: CoordinateChart::Cartesian,
        bounds,
        residual_tolerance: 0.02,
        max_tile_depth: 0,
        max_leaves: 1,
        max_boundary_depth: 0,
        max_boundary_segments: 4,
        max_prefixes: budget.max_prefixes,
        max_address_depth: budget.max_depth,
        enclosure_method: EnclosureMethod::CauchyBox,
        refinement_order: RefinementOrder::LargestAreaFirst,
        motion_domain: MotionDomainGuard::TrappingDisks,
    };
    let start = Instant::now();
    let (artifact, atlas) = AtlasArtifact::build(config)?;
    let build_seconds = start.elapsed().as_secs_f64();
    if artifact.statistics().accepted_leaves != 1 {
        return Err("nearest patch did not produce an accepted atlas tile".into());
    }
    let encoded = artifact.to_json()?;
    let artifact_path = directory.join("near-shore.atlas.json");
    std::fs::write(&artifact_path, &encoded).map_err(|e| e.to_string())?;
    let start = Instant::now();
    let (replayed_artifact, replayed) = AtlasArtifact::verify_and_load(&encoded)?;
    let replay_seconds = start.elapsed().as_secs_f64();
    if replayed_artifact.to_json()? != encoded {
        return Err("near-Shore artifact changed during replay".into());
    }
    let mut queries = Vec::new();
    for x in [bounds[0][0], center, bounds[0][1]] {
        for y in [bounds[1][0], 0.0, bounds[1][1]] {
            let c = Complex64::new(x, y);
            let original = atlas.query(c).map_err(str::to_string)?;
            let loaded = replayed.query(c).map_err(str::to_string)?;
            if original.jet != loaded.jet || original.residual_upper != loaded.residual_upper {
                return Err("runtime query changed during certificate replay".into());
            }
            queries.push(json!({"parameter":[x,y],"residual_upper":loaded.residual_upper}));
        }
    }
    let outside_refused = replayed
        .query(Complex64::new(bounds[0][1].next_up(), 0.0))
        .is_err();
    if !outside_refused {
        return Err("query beyond the certified patch was accepted".into());
    }

    let mut refusals: Vec<Value> = Vec::new();
    for (name, invalid_bounds) in [
        ("shore_point", [[-2.0, -2.0], [0.0, 0.0]]),
        (
            "touching_shore",
            [[-2.125, -2.0], [-1.0 / 4096.0, 1.0 / 4096.0]],
        ),
        ("crossing_shore", [[-2.125, -1.875], [-0.125, 0.125]]),
    ] {
        let error = validate_cauchy_domain(&rectangle(invalid_bounds))
            .err()
            .ok_or_else(|| format!("invalid domain {name} was accepted"))?;
        refusals.push(json!({"case":name,"bounds":invalid_bounds,"reason":error.to_string()}));
    }
    let exhausted = certify_with_method(
        &rectangle(bounds),
        &target,
        SearchBudget {
            max_prefixes: 1,
            max_depth: 1,
        },
        EnclosureMethod::CauchyBox,
    )
    .map_err(|e| e.to_string())?;
    if exhausted.termination == Termination::Certified {
        return Err("one-prefix control unexpectedly certified the nearest patch".into());
    }
    refusals.push(
        json!({"case":"one_prefix_budget","termination":format!("{:?}",exhausted.termination)}),
    );
    let report = json!({
        "version":"experimental-sensitivity-shore-domain/1",
        "search_budget":{"max_prefixes":budget.max_prefixes,"max_depth":budget.max_depth},
        "requested_residual_tolerance":0.02,"requested_upper_exact":target.to_string(),
        "patch_rule":"center=-2-delta, halfwidth=delta/4096 in each coordinate",
        "scope":"Disjoint two-dimensional exterior patches; no continuous corridor, no bound at or across the Shore; interval code is not Lean verified.",
        "rows":rows,
        "saved_atlas":{"file":"near-shore.atlas.json","statistics":artifact.statistics(),
            "build_seconds":build_seconds,"replay_seconds":replay_seconds,
            "serialized_bytes":encoded.len(),"runtime_bytes":replayed.runtime_bytes(),
            "exact_serialization_roundtrip":true,"queries":queries,"one_ulp_outside_refused":outside_refused},
        "negative_controls":refusals,
        "timing_scope":"Single native release runs, no isolation or controlled performance comparison"
    });
    let path = directory.join("domain-report.json");
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    println!(
        "saved {}; nearest atlas build={build_seconds}s, replay={replay_seconds}s",
        path.display()
    );
    Ok(())
}
