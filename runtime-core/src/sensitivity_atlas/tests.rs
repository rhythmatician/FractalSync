use super::*;

fn small_config(chart: CoordinateChart, bounds: Box2) -> BuildConfig {
    BuildConfig {
        chart,
        bounds,
        residual_tolerance: 0.01,
        max_tile_depth: 0,
        max_leaves: 1,
        max_boundary_depth: 0,
        max_boundary_segments: 8,
        max_prefixes: 63,
        max_address_depth: 12,
        ..BuildConfig::default()
    }
}

fn small_cartesian() -> BuildConfig {
    let h = 1.0 / 4096.0;
    small_config(
        CoordinateChart::Cartesian,
        [[-10.0 - h, -10.0 + h], [-h, h]],
    )
}

fn multiplier_parameter(m: Complex64) -> Complex64 {
    m * (Complex64::new(2.0, 0.0) - m) * 0.25
}

/// Assemble a partition from four independently built, genuinely certified
/// tiles. No accepted flag or boundary enclosure is fabricated by the fixture.
fn four_certified_children() -> AtlasArtifact {
    let h = 1.0 / 1024.0;
    let bounds = [[-5.5 - h, -5.5 + h], [-h, h]];
    let mut config = small_config(CoordinateChart::Multiplier, bounds);
    config.max_tile_depth = 1;
    config.max_leaves = 4;
    let mut result = AtlasArtifact {
        version: ATLAS_VERSION.into(),
        config,
        nodes: vec![Node {
            bounds,
            depth: 0,
            kind: NodeKind::Split {
                children: [1, 2, 3, 4],
            },
        }],
        certificate_calls: 0,
        evaluated_prefixes: 0,
    };
    for child in quadrants(bounds).unwrap() {
        let (built, _) = AtlasArtifact::build(small_config(CoordinateChart::Multiplier, child))
            .expect("small multiplier tile should be certifiable");
        assert_eq!(built.nodes.len(), 1);
        assert!(matches!(&built.nodes[0].kind, NodeKind::Accepted { .. }));
        result.certificate_calls += built.certificate_calls;
        result.evaluated_prefixes += built.evaluated_prefixes;
        let mut node = built.nodes.into_iter().next().unwrap();
        node.depth = 1;
        result.nodes.push(node);
    }
    result
}

#[test]
fn small_tile_covers_its_interior_and_exact_cartesian_boundary() {
    let config = small_cartesian();
    let bounds = config.bounds;
    let (artifact, atlas) = AtlasArtifact::build(config).unwrap();
    let stats = artifact.statistics();
    assert_eq!(stats.accepted_leaves, 1);
    assert_eq!(stats.unresolved_leaves, 0);
    assert_eq!(stats.accepted_chart_area_fraction, 1.0);
    assert!(stats.accepted_boundary_segments >= 4);
    for c in [
        Complex64::new(-10.0, 0.0),
        Complex64::new(bounds[0][0], bounds[1][0]),
        Complex64::new(bounds[0][1], bounds[1][1]),
        Complex64::new(bounds[0][0], 0.0),
    ] {
        let sample = atlas.query(c).unwrap();
        assert_eq!(sample.intersected_tiles, 1);
        assert!(sample.residual_upper >= 1.0);
        assert!(sample.residual_upper <= (1.0_f64 + 0.01).next_up());
        assert_eq!(sample.jet, exterior_preimage_jet(c).unwrap());
    }
    assert!(atlas
        .query(Complex64::new(bounds[0][0].next_down(), 0.0))
        .is_err());
    assert!(atlas.query(Complex64::new(f64::NAN, 0.0)).is_err());
}

#[test]
fn serialized_artifact_replays_certificates_and_preserves_runtime_results() {
    let (artifact, atlas) = AtlasArtifact::build(small_cartesian()).unwrap();
    let json = artifact.to_json().unwrap();
    let (loaded_artifact, loaded) = AtlasArtifact::verify_and_load(&json).unwrap();
    assert_eq!(loaded_artifact.to_json().unwrap(), json);
    assert_eq!(loaded.runtime_bytes(), atlas.runtime_bytes());
    assert_eq!(loaded.provider_version(), ATLAS_VERSION);
    let c = Complex64::new(-10.0, 1.0 / 8192.0);
    let original = atlas.query(c).unwrap();
    let replayed = loaded.query(c).unwrap();
    assert_eq!(original.jet, replayed.jet);
    assert_eq!(original.residual_upper, replayed.residual_upper);

    let mut forged = artifact.clone();
    if let NodeKind::Accepted { boundary, .. } = &mut forged.nodes[0].kind {
        // This is structurally valid evidence, but the replay must establish
        // the asserted exact dominance instead of trusting its accepted flag.
        boundary[0].residual_upper_exact = "1".into();
    } else {
        panic!("fixture must be accepted");
    }
    let error = AtlasArtifact::verify_and_load(&forged.to_json().unwrap())
        .err()
        .expect("unproved smaller bound must be rejected");
    assert!(error.contains("certificate replay"), "{error}");
}

#[test]
fn taylor_builder_certifies_full_sized_edges_and_replays_the_original_target() {
    let config = BuildConfig {
        bounds: [[-10.125, -9.875], [-0.125, 0.125]],
        max_prefixes: 127,
        ..small_cartesian()
    };
    // No tile or boundary subdivision is available. This exercises the Taylor
    // enclosure on entire edges, rather than only on nearly point-sized boxes.
    let (artifact, original) = AtlasArtifact::build(config).unwrap();
    let stats = artifact.statistics();
    assert_eq!(stats.accepted_leaves, 1);
    assert_eq!(stats.unresolved_leaves, 0);
    assert_eq!(stats.accepted_boundary_segments, 4);
    assert_eq!(stats.accepted_chart_area_fraction, 1.0);
    let (_, replayed) = AtlasArtifact::verify_and_load(&artifact.to_json().unwrap()).unwrap();
    for c in [
        Complex64::new(-10.0, 0.0),
        Complex64::new(-10.125, -0.125),
        Complex64::new(-9.875, 0.125),
        Complex64::new(-10.0, 0.0625),
    ] {
        let before = original.query(c).unwrap();
        let after = replayed.query(c).unwrap();
        assert_eq!(before.jet, after.jet);
        assert_eq!(before.residual_upper, after.residual_upper);
        assert!(after.residual_upper <= (1.0_f64 + 0.01).next_up());
    }
    assert!(replayed
        .query(Complex64::new((-9.875_f64).next_up(), 0.0))
        .is_err());
}

#[test]
fn saved_evidence_preserves_exact_binary64_parameter_endpoints() {
    let y = 1.0198521785391315;
    let config = BuildConfig {
        bounds: [[-10.000244140625, -9.999755859375], [y, y + 1.0 / 4096.0]],
        ..small_cartesian()
    };
    let bounds = config.bounds;
    let (artifact, original) = AtlasArtifact::build(config).unwrap();
    assert_eq!(artifact.statistics().accepted_leaves, 1);
    let json = artifact.to_json().unwrap();
    // The default fast JSON parser shifted this endpoint by one ULP. The
    // experimental feature enables float_roundtrip so evidence is replayed on
    // precisely the parameter domain that was originally certified.
    let parsed: AtlasArtifact = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.config.bounds, bounds);
    assert_eq!(parsed.nodes[0].bounds, bounds);
    let (_, replayed) = AtlasArtifact::verify_and_load(&json).unwrap();
    let c = Complex64::new(-10.0, y);
    assert_eq!(
        original.query(c).unwrap().jet,
        replayed.query(c).unwrap().jet
    );
    assert_eq!(
        original.query(c).unwrap().residual_upper,
        replayed.query(c).unwrap().residual_upper
    );
}

#[test]
fn saved_corridor_evidence_replays_complete_coverage_and_boundary_queries() {
    let evidence =
        include_str!("../../../docs/research/342-sensitivity-atlas/round2/combined.atlas.json");
    let (artifact, atlas) = AtlasArtifact::verify_and_load(evidence).unwrap();
    assert_eq!(artifact.version, PREVIOUS_ATLAS_VERSION);
    let stats = artifact.statistics();
    assert_eq!(artifact.config.bounds, [[-12.0, -3.0], [-0.25, 0.25]]);
    assert_eq!(stats.unresolved_leaves, 0);
    assert_eq!(stats.accepted_chart_area_fraction, 1.0);
    assert!(stats.largest_residual_upper.unwrap() <= 1.02_f64.next_up());
    // Include root corners, internal seams, and the authored exterior landmark.
    // Coverage is proved by the replayed continuous edges, not these samples.
    for x in [-12.0, -10.0, -7.5, -5.25, -3.0] {
        for y in [-0.25, -0.125, 0.0, 0.125, 0.25] {
            let c = Complex64::new(x, y);
            let sample = atlas.query(c).unwrap();
            assert_eq!(sample.jet, exterior_preimage_jet(c).unwrap());
            assert!(sample.residual_upper <= 1.02_f64.next_up());
        }
    }
    assert!(atlas
        .query(Complex64::new((-3.0_f64).next_up(), 0.0))
        .is_err());
}

#[test]
fn saved_near_shore_evidence_replays_all_edges_and_refuses_unproved_claims() {
    let evidence =
        include_str!("../../../docs/research/342-sensitivity-atlas/round3/near-shore.atlas.json");
    let (artifact, atlas) = AtlasArtifact::verify_and_load(evidence).unwrap();
    assert_eq!(artifact.version, ATLAS_VERSION);
    assert_eq!(artifact.config.enclosure_method, EnclosureMethod::CauchyBox);
    assert_eq!(
        artifact.config.motion_domain,
        MotionDomainGuard::TrappingDisks
    );
    assert_eq!(artifact.to_json().unwrap(), evidence);
    let stats = artifact.statistics();
    assert_eq!(stats.accepted_leaves, 1);
    assert_eq!(stats.unresolved_leaves, 0);
    assert_eq!(stats.accepted_boundary_segments, 4);
    assert!(stats.largest_residual_upper.unwrap() <= 1.02_f64.next_up());
    let bounds = artifact.config.bounds;
    let center = -2.0 - 2.0_f64.powi(-20);
    let box_c = parameter_box(CoordinateChart::Cartesian, bounds).unwrap();
    assert!(certificate::validate_domain(&box_c).is_err());
    assert!(certificate::validate_cauchy_domain(&box_c).is_ok());
    for x in [bounds[0][0], center, bounds[0][1]] {
        for y in [bounds[1][0], 0.0, bounds[1][1]] {
            let c = Complex64::new(x, y);
            let sample = atlas.query(c).unwrap();
            assert_eq!(sample.jet, exterior_preimage_jet(c).unwrap());
            assert!(sample.residual_upper <= 1.02_f64.next_up());
        }
    }
    assert!(atlas
        .query(Complex64::new(bounds[0][1].next_up(), 0.0))
        .is_err());
    assert!(atlas.query(Complex64::new(-2.0, 0.0)).is_err());

    // The same replayed evidence can authorize the metric-only query, but
    // never claims that the analytic continuation is certified on the Shore.
    use crate::geometry_provider::{
        query_quartic_sensitivity_metric, SensitivityMetricEvidence, SensitivityMetricPolicy,
    };
    let c = Complex64::new(center, 0.0);
    let natural = atlas.query(c).unwrap();
    for epsilon in [0.125, 0.5] {
        let sample = query_quartic_sensitivity_metric(
            c, epsilon, SensitivityMetricPolicy::RequireAtlas(&atlas),
        ).unwrap();
        assert_eq!(sample.evidence, SensitivityMetricEvidence::NaturalGainValueBound {
            residual_upper: natural.residual_upper,
            intersected_tiles: natural.intersected_tiles,
        });
        assert!(sample.metric[0][0] > 0.0);
    }
    for c in [Complex64::new(-2.0, 0.0), Complex64::new(bounds[0][1].next_up(), 0.0)] {
        assert!(query_quartic_sensitivity_metric(
            c, 0.25, SensitivityMetricPolicy::RequireAtlas(&atlas),
        ).is_err());
        assert_eq!(query_quartic_sensitivity_metric(
            c, 0.25, SensitivityMetricPolicy::OperationalContinuation,
        ).unwrap().evidence, SensitivityMetricEvidence::OperationalOnly);
    }

    // A v2 label must not silently opt into the new near-Shore proof premises.
    let mut wrong_version = artifact.clone();
    wrong_version.version = PREVIOUS_ATLAS_VERSION.into();
    assert!(AtlasArtifact::verify_and_load(&wrong_version.to_json().unwrap()).is_err());
    let mut forged = artifact;
    if let NodeKind::Accepted { boundary, .. } = &mut forged.nodes[0].kind {
        boundary[0].residual_upper_exact = "1".into();
    } else {
        panic!("near-Shore fixture must be accepted");
    }
    let error = AtlasArtifact::verify_and_load(&forged.to_json().unwrap())
        .err()
        .expect("Cauchy replay must independently establish saved exact bounds");
    assert!(error.contains("replay"), "{error}");
}

#[test]
fn removing_an_entire_edge_or_overlapping_segments_invalidates_the_cover() {
    let (artifact, _) = AtlasArtifact::build(small_cartesian()).unwrap();
    let mut missing = artifact.clone();
    if let NodeKind::Accepted { boundary, .. } = &mut missing.nodes[0].kind {
        boundary.retain(|piece| piece.edge != 3);
    }
    let error = AtlasArtifact::verify_and_load(&missing.to_json().unwrap())
        .err()
        .expect("three edges cannot certify a tile");
    assert!(
        error.contains("incomplete continuous boundary cover"),
        "{error}"
    );

    let mut overlap = artifact;
    if let NodeKind::Accepted { boundary, .. } = &mut overlap.nodes[0].kind {
        boundary.push(boundary[0].clone());
    }
    let error = AtlasArtifact::verify_and_load(&overlap.to_json().unwrap())
        .err()
        .expect("duplicate edge segments must be rejected");
    assert!(error.contains("gap, overlap"), "{error}");
}

#[test]
fn inverse_coordinate_uncertainty_is_covered_across_four_accepted_seams() {
    let artifact = four_certified_children();
    let (_, atlas) = AtlasArtifact::verify_and_load(&artifact.to_json().unwrap()).unwrap();
    let center = multiplier_parameter(Complex64::new(-5.5, 0.0));
    let sample = atlas.query(center).unwrap();
    assert_eq!(sample.intersected_tiles, 4);
    assert_eq!(sample.jet, exterior_preimage_jet(center).unwrap());
    let h = 1.0 / 1024.0;
    for m in [
        Complex64::new(-5.5 - h * 0.5, 0.0),
        Complex64::new(-5.5 + h * 0.5, 0.0),
        Complex64::new(-5.5, -h * 0.5),
        Complex64::new(-5.5, h * 0.5),
    ] {
        let c = multiplier_parameter(m);
        let sample = atlas.query(c).unwrap();
        assert_eq!(sample.intersected_tiles, 2);
        assert_eq!(sample.jet, exterior_preimage_jet(c).unwrap());
    }
}

#[test]
fn uncertainty_touching_an_unresolved_neighbor_is_refused() {
    let mut artifact = four_certified_children();
    artifact.nodes[4].kind = NodeKind::Unresolved {
        reason: "certificate deliberately withheld for this region".into(),
    };
    let (_, atlas) = AtlasArtifact::verify_and_load(&artifact.to_json().unwrap()).unwrap();
    let center = multiplier_parameter(Complex64::new(-5.5, 0.0));
    assert_eq!(
        atlas.query(center).err(),
        Some("query intersects an unresolved atlas tile")
    );
    let h = 1.0 / 1024.0;
    assert!(atlas
        .query(multiplier_parameter(Complex64::new(
            -5.5 - h * 0.5,
            -h * 0.5
        )))
        .is_ok());
    assert!(atlas
        .query(multiplier_parameter(Complex64::new(
            -5.5 + h * 0.5,
            h * 0.5
        )))
        .is_err());
}

#[test]
fn a_genuine_competing_response_cannot_be_accepted_as_a_small_residual() {
    let h = 1.0 / 65536.0;
    let mut config = small_config(
        CoordinateChart::Cartesian,
        [[-5.0 - h, -5.0 + h], [5.0 - h, 5.0 + h]],
    );
    config.residual_tolerance = 0.001;
    let (artifact, atlas) = AtlasArtifact::build(config).unwrap();
    assert_eq!(artifact.statistics().accepted_leaves, 0);
    assert_eq!(artifact.statistics().unresolved_leaves, 1);
    assert!(matches!(
        &artifact.nodes[0].kind,
        NodeKind::Unresolved { reason } if reason.contains("genuine Julia response")
    ));
    assert!(atlas.query(Complex64::new(-5.0, 5.0)).is_err());
}

#[test]
fn exhausted_search_is_deterministic_and_remains_unresolved_after_loading() {
    let mut config = small_cartesian();
    config.max_prefixes = 1;
    config.max_address_depth = 1;
    let (first, _) = AtlasArtifact::build(config.clone()).unwrap();
    let (second, _) = AtlasArtifact::build(config).unwrap();
    assert_eq!(first.to_json().unwrap(), second.to_json().unwrap());
    assert_eq!(first.statistics().accepted_leaves, 0);
    let (_, loaded) = AtlasArtifact::verify_and_load(&first.to_json().unwrap()).unwrap();
    assert!(loaded.query(Complex64::new(-10.0, 0.0)).is_err());
}

#[test]
fn exact_endpoints_are_retained_and_unrepresentable_midpoints_do_not_split() {
    let config = small_cartesian();
    let parameter = parameter_box(config.chart, config.bounds).unwrap();
    assert_eq!(parameter.re.lo, exact(config.bounds[0][0]));
    assert_eq!(parameter.re.hi, exact(config.bounds[0][1]));
    assert_eq!(parameter.im.lo, exact(config.bounds[1][0]));
    assert_eq!(parameter.im.hi, exact(config.bounds[1][1]));
    assert_eq!(midpoint([-10.125, -9.875]).unwrap(), -10.0);
    let adjacent = [-10.0_f64, (-10.0_f64).next_up()];
    assert!(midpoint(adjacent).is_err());

    let mut narrow = config;
    narrow.bounds[0] = adjacent;
    narrow.max_prefixes = 1;
    narrow.max_address_depth = 1;
    narrow.max_tile_depth = 4;
    narrow.max_leaves = 64;
    let (artifact, atlas) = AtlasArtifact::build(narrow).unwrap();
    assert_eq!(artifact.nodes.len(), 1);
    assert_eq!(artifact.statistics().unresolved_leaves, 1);
    assert!(atlas.query(Complex64::new(-10.0, 0.0)).is_err());
}

#[test]
fn artifact_leaf_budget_is_checked_independently_of_the_node_count_bound() {
    // A nine-node full quadtree has seven leaves. Merely bounding its node
    // count by 2*max_leaves would incorrectly admit it with max_leaves=5.
    let mut config = small_cartesian();
    config.max_leaves = 5;
    config.max_tile_depth = 2;
    let boxes = quadrants(config.bounds).unwrap();
    let grandchildren = quadrants(boxes[0]).unwrap();
    let unresolved = |bounds, depth| Node {
        bounds,
        depth,
        kind: NodeKind::Unresolved {
            reason: "no certificate".into(),
        },
    };
    let mut nodes = vec![
        Node {
            bounds: config.bounds,
            depth: 0,
            kind: NodeKind::Split {
                children: [1, 2, 3, 4],
            },
        },
        Node {
            bounds: boxes[0],
            depth: 1,
            kind: NodeKind::Split {
                children: [5, 6, 7, 8],
            },
        },
    ];
    for bounds in &boxes[1..] {
        nodes.push(unresolved(*bounds, 1));
    }
    for bounds in grandchildren {
        nodes.push(unresolved(bounds, 2));
    }
    let artifact = AtlasArtifact {
        version: ATLAS_VERSION.into(),
        config,
        nodes,
        certificate_calls: 0,
        evaluated_prefixes: 0,
    };
    assert!(artifact.prepare(false).is_err());
}

#[test]
fn legacy_artifacts_select_the_original_algorithms_and_replay_their_bounds() {
    let config = BuildConfig {
        enclosure_method: EnclosureMethod::Box,
        refinement_order: RefinementOrder::DepthFirst,
        motion_domain: MotionDomainGuard::CommonDisk,
        ..small_cartesian()
    };
    let (artifact, original) = AtlasArtifact::build(config).unwrap();
    let mut value = serde_json::to_value(artifact).unwrap();
    value["version"] = LEGACY_ATLAS_VERSION.into();
    let config = value["config"].as_object_mut().unwrap();
    config.remove("enclosure_method");
    config.remove("refinement_order");
    config.remove("motion_domain");
    let (loaded_artifact, loaded) = AtlasArtifact::verify_and_load(&value.to_string()).unwrap();
    assert_eq!(
        loaded_artifact.config.enclosure_method,
        EnclosureMethod::Box
    );
    assert_eq!(
        loaded_artifact.config.refinement_order,
        RefinementOrder::DepthFirst
    );
    assert_eq!(
        loaded_artifact.config.motion_domain,
        MotionDomainGuard::CommonDisk
    );
    let c = Complex64::new(-10.0, 0.0);
    assert_eq!(original.query(c).unwrap().jet, loaded.query(c).unwrap().jet);
    assert_eq!(
        original.query(c).unwrap().residual_upper,
        loaded.query(c).unwrap().residual_upper
    );

    // A v1 label cannot silently opt into a different proof algorithm.
    value["config"]["enclosure_method"] = "centered_taylor".into();
    assert!(AtlasArtifact::verify_and_load(&value.to_string()).is_err());
}
