//! Native document and prepared-source integration for semantic rhythm routes.
//! The companion project_musical tests own estimator clocks and reconstruction;
//! these checks exercise persistence, routing, cache identity and actual frames.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use runtime_core::choreography_routing::{
    Authored, Bounds, Clock, Depth, Interpolation, Key, Port, Provenance, Route, Semantic,
    SignalSample, Source, Unit,
};
use runtime_core::musical_observables::{
    TemporalSelectorConfig, CYCLES_SOURCE, RECENT_CYCLES_SOURCE,
};
use runtime_core::project::{
    parse_json, parse_value, Asset, Band, CompiledProject, Project, SourceBinding, SourceProvider,
};
use runtime_core::project_audio::{binding_identity, prepare, PreparedAudio};
use runtime_core::project_musical::{RhythmProjection, RhythmSourceConfig};
use runtime_core::timebase::{CANONICAL_HOP_LENGTH, CANONICAL_SAMPLE_RATE};
use serde_json::json;

const SOURCE_ID: &str = "music.rhythm";
const ROUTE_ID: &str = "rhythm.zoom";
const DEPTH_ID: &str = "rhythm.zoom.depth";
const PERMEABILITY: &str = "map.shore_permeability";
const DURATION: f64 = 8.0;

fn rhythm_config() -> RhythmSourceConfig {
    RhythmSourceConfig {
        selector: TemporalSelectorConfig {
            source_id: CYCLES_SOURCE.into(),
            min_hz: 2.7,
            max_hz: 3.3,
            min_confidence: 0.2,
        },
        projection: RhythmProjection::NormalizedCosine,
        smoothing_time_constant_seconds: CANONICAL_HOP_LENGTH as f64
            / CANONICAL_SAMPLE_RATE as f64
            / 4.0,
    }
}

fn provider() -> SourceProvider {
    SourceProvider::AudioRhythm {
        asset_id: "music.asset".into(),
        config: rhythm_config(),
    }
}

fn prepared() -> &'static PreparedAudio {
    static PREPARED: OnceLock<PreparedAudio> = OnceLock::new();
    PREPARED.get_or_init(|| {
        let pcm: Vec<f32> = (0..(DURATION * CANONICAL_SAMPLE_RATE as f64) as usize)
            .map(|n| {
                let t = n as f64 / CANONICAL_SAMPLE_RATE as f64;
                let tau = std::f64::consts::TAU;
                ((0.3 + 0.15 * (tau * 3.0 * t).cos()) * (tau * 1500.0 * t).cos()) as f32
            })
            .collect();
        prepare(&pcm, CANONICAL_SAMPLE_RATE as u32, &provider()).unwrap()
    })
}

fn numeric(sample: SignalSample) -> f64 {
    match sample {
        SignalSample::Valid { value } => value,
        SignalSample::Silent => 0.0,
        SignalSample::Invalid { reason } => panic!("invalid prepared rhythm: {reason}"),
    }
}

fn useful_time() -> f64 {
    // Exercise a real selected mode without fixing the exact acquisition hop.
    // The estimator's numerical accuracy is tested in its own contract suite.
    (40..80)
        .map(|n| f64::from(n) / 10.0)
        .find(|&t| numeric(prepared().evaluate(t)) > 0.05)
        .expect("the deterministic AM fixture should produce a usable rhythm")
}

fn rhythm_project() -> Project {
    let mut project = Project::new("rhythm-project", "Rhythmic source", DURATION).unwrap();
    project.assets.push(Asset {
        id: "music.asset".into(),
        name: "rhythm-fixture.wav".into(),
        media_type: "audio/wav".into(),
        sha256: "c".repeat(64),
        byte_length: (DURATION * CANONICAL_SAMPLE_RATE as f64 * 4.0) as u64,
        location: Some("media/rhythm-fixture.wav".into()),
    });
    project.routing.sources.push(Source {
        id: SOURCE_ID.into(),
        label: "Selected rhythmic phase".into(),
        clock: Clock::SongSeconds,
        port: Port::Control {
            semantic: Semantic::NormalizedLevel,
            unit: Unit::NormalizedAmplitude,
            bounds: Bounds { min: 0.0, max: 1.0 },
        },
        provenance: Provenance::Unknown,
    });
    project.source_bindings.push(SourceBinding {
        source_id: SOURCE_ID.into(),
        provider: provider(),
    });
    project.routing.routes.push(Route {
        id: ROUTE_ID.into(),
        label: "Rhythm to camera zoom".into(),
        source_id: SOURCE_ID.into(),
        parameter_id: "camera.zoom".into(),
        weight_source_id: None,
        depth: Depth {
            parameter_id: DEPTH_ID.into(),
            label: "Rhythm depth".into(),
            unit: Unit::Unitless,
            bounds: Bounds { min: 0.0, max: 0.8 },
            authored: Authored::Constant { value: 0.4 },
        },
        bypassed: false,
        active_intervals: None,
        edit_policy: None,
    });
    project
}

fn ready(project: Project) -> CompiledProject {
    CompiledProject::compile_reusing_with_audio(project, None, &[(SOURCE_ID, prepared())]).unwrap()
}

fn recipe(project: &mut Project) -> &mut RhythmSourceConfig {
    let SourceProvider::AudioRhythm { config, .. } = &mut project.source_bindings[0].provider
    else {
        unreachable!()
    };
    config
}

#[test]
fn native_rhythm_binding_round_trips_its_selector_and_automated_depth() {
    let mut project = rhythm_project();
    project.routing.routes[0].depth.authored = Authored::Envelope {
        interpolation: Interpolation::Septic,
        keys: [("begin", 0.0, 0.1), ("middle", 4.0, 0.6), ("end", 8.0, 0.2)]
            .into_iter()
            .map(|(id, time, value)| Key {
                id: format!("rhythm-depth.{id}"),
                time,
                value,
            })
            .collect(),
        fallback: None,
    };
    let json = project.to_json().unwrap();
    let restored = parse_json(&json).unwrap();
    assert_eq!(restored, project);
    assert_eq!(restored.version, 7);
    assert_eq!(restored.engine_version, "fractalsync-project/7");
    assert_eq!(restored.routing.routes[0].id, ROUTE_ID);
    assert_eq!(restored.routing.routes[0].depth.parameter_id, DEPTH_ID);
    assert_eq!(restored.source_bindings[0].provider, provider());
    let compiled = ready(restored);
    let time = useful_time();
    let frame = compiled.evaluate(time, &BTreeMap::new()).unwrap();
    let value = numeric(prepared().evaluate(time));
    let expected = frame.authored["camera.zoom"] * (1.0 + frame.authored[DEPTH_ID] * value);
    assert!((frame.parameters["camera.zoom"] - expected).abs() < 1e-12);
    assert_eq!(frame.sources[SOURCE_ID], prepared().evaluate(time));
    assert!(frame.source_diagnostics.contains_key(SOURCE_ID));
}

#[test]
fn native_v7_preserves_each_evidence_profile_and_invalidates_cross_profile_caches() {
    let legacy = rhythm_project();
    let legacy_json = legacy.to_json().unwrap();
    let legacy_identity = binding_identity(&legacy, SOURCE_ID).unwrap();
    let mut recent = legacy.clone();
    recipe(&mut recent).selector.source_id = RECENT_CYCLES_SOURCE.into();
    recent.validate().unwrap();
    let recent_json = recent.to_json().unwrap();
    assert_eq!(parse_json(&recent_json).unwrap(), recent);
    assert_eq!(parse_json(&legacy_json).unwrap(), legacy);
    assert_eq!(recent.version, 7);
    assert_ne!(
        binding_identity(&recent, SOURCE_ID).unwrap(),
        legacy_identity
    );
    assert!(
        CompiledProject::compile_reusing_with_audio(recent, None, &[(SOURCE_ID, prepared())])
            .is_err()
    );
    // An ordinary selector edit must not silently migrate an existing route.
    let mut edited = parse_json(&legacy_json).unwrap();
    recipe(&mut edited).selector.max_hz = 3.4;
    let restored = parse_json(&edited.to_json().unwrap()).unwrap();
    let SourceProvider::AudioRhythm { config, .. } = &restored.source_bindings[0].provider else {
        unreachable!()
    };
    assert_eq!(config.selector.source_id, CYCLES_SOURCE);
}

#[test]
fn missing_preparation_zero_depth_and_bypass_remain_distinct() {
    let project = rhythm_project();
    let pending = CompiledProject::compile(project.clone()).unwrap();
    assert!(pending.authored(1.0).is_ok());
    assert!(pending.evaluate(1.0, &BTreeMap::new()).is_err());

    let mut zero = project.clone();
    zero.routing.routes[0].depth.authored = Authored::Constant { value: 0.0 };
    let zero = CompiledProject::compile(parse_json(&zero.to_json().unwrap()).unwrap()).unwrap();
    let frame = zero.evaluate(1.0, &BTreeMap::new()).unwrap();
    assert_eq!(
        frame.parameters["camera.zoom"],
        frame.authored["camera.zoom"]
    );
    assert!(!frame.sources.contains_key(SOURCE_ID));
    assert!(!zero.project().routing.routes[0].bypassed);

    let mut bypass = project;
    bypass.routing.routes[0].bypassed = true;
    let bypass = CompiledProject::compile(parse_json(&bypass.to_json().unwrap()).unwrap()).unwrap();
    let frame = bypass.evaluate(1.0, &BTreeMap::new()).unwrap();
    assert_eq!(
        frame.parameters["camera.zoom"],
        frame.authored["camera.zoom"]
    );
    assert!(!frame.sources.contains_key(SOURCE_ID));
    assert_eq!(frame.authored[DEPTH_ID], 0.4);
    assert!(bypass.project().routing.routes[0].bypassed);

    let active = ready(rhythm_project());
    let time = useful_time();
    let frame = active.evaluate(time, &BTreeMap::new()).unwrap();
    assert!(frame.parameters["camera.zoom"] > frame.authored["camera.zoom"]);
    assert!(frame.sources.contains_key(SOURCE_ID));
}

#[test]
fn prepared_reference_seeking_and_sequential_export_frames_agree_after_reopen() {
    let original = ready(rhythm_project());
    let project = parse_json(&original.project().to_json().unwrap()).unwrap();
    let cache_json = serde_json::to_string(prepared()).unwrap();
    let cache: PreparedAudio = serde_json::from_str(&cache_json).unwrap();
    cache.validate().unwrap();
    let reopened =
        CompiledProject::compile_reusing_with_audio(project, None, &[(SOURCE_ID, &cache)]).unwrap();
    let forward: Vec<_> = (0..=240)
        .map(|frame| {
            original
                .evaluate(f64::from(frame) / 30.0, &BTreeMap::new())
                .unwrap()
        })
        .collect();
    for index in (0..forward.len()).rev() {
        let time = index as f64 / 30.0;
        assert_eq!(
            reopened.evaluate(time, &BTreeMap::new()).unwrap(),
            forward[index]
        );
    }
    for time in [7.913, 0.0, 4.125, 0.023, 6.777, 1.01, 3.333, 7.913] {
        assert_eq!(
            reopened.evaluate(time, &BTreeMap::new()).unwrap(),
            original.evaluate(time, &BTreeMap::new()).unwrap()
        );
    }
}

#[test]
fn source_identity_tracks_semantics_and_asset_bytes_but_not_editor_state() {
    let project = rhythm_project();
    let identity = binding_identity(&project, SOURCE_ID).unwrap();
    let mut presentation = project.clone();
    presentation.title = "Renamed rehearsal".into();
    presentation.workspace = json!({"pinned_lanes": [DEPTH_ID]});
    presentation.assets[0].location = Some("relocated/rhythm-fixture.wav".into());
    assert_eq!(
        binding_identity(&presentation, SOURCE_ID).unwrap(),
        identity
    );

    let mut selector = project.clone();
    recipe(&mut selector).selector.min_hz = 2.8;
    assert_ne!(binding_identity(&selector, SOURCE_ID).unwrap(), identity);
    let mut confidence = project.clone();
    recipe(&mut confidence).selector.min_confidence = 0.4;
    assert_ne!(binding_identity(&confidence, SOURCE_ID).unwrap(), identity);
    let mut reconstruction = project.clone();
    recipe(&mut reconstruction).smoothing_time_constant_seconds *= 2.0;
    assert_ne!(
        binding_identity(&reconstruction, SOURCE_ID).unwrap(),
        identity
    );
    let mut media = project;
    media.assets[0].sha256 = "d".repeat(64);
    assert_ne!(binding_identity(&media, SOURCE_ID).unwrap(), identity);
}

#[test]
fn preparation_for_another_recipe_or_provider_is_not_installed_as_rhythm() {
    let mut changed = rhythm_project();
    recipe(&mut changed).selector.min_confidence = 0.4;
    assert!(
        CompiledProject::compile_reusing_with_audio(changed, None, &[(SOURCE_ID, prepared())])
            .is_err()
    );

    let rms = prepare(
        &vec![0.0; CANONICAL_HOP_LENGTH],
        CANONICAL_SAMPLE_RATE as u32,
        &SourceProvider::AudioRms {
            asset_id: "music.asset".into(),
            band: Band::Mid,
            low_hz: 180.0,
            high_hz: 1600.0,
            rms_window_seconds: 0.045,
            normalization_gain: 2.0,
            automation: BTreeMap::new(),
        },
    )
    .unwrap();
    assert!(CompiledProject::compile_reusing_with_audio(
        rhythm_project(),
        None,
        &[(SOURCE_ID, &rms)]
    )
    .is_err());
}

#[test]
fn prepared_rhythm_is_shared_by_permeability_and_invalidated_on_recipe_changes() {
    let mut project = rhythm_project();
    project.routing.routes[0].parameter_id = PERMEABILITY.into();
    let pending = CompiledProject::compile(project.clone()).unwrap();
    assert_eq!(pending.missing_planning_audio(), &[SOURCE_ID.to_owned()]);
    let ready = CompiledProject::compile_reusing_with_audio(
        project.clone(),
        Some(&pending),
        &[(SOURCE_ID, prepared())],
    )
    .unwrap();
    assert!(ready.missing_planning_audio().is_empty());
    let time = useful_time();
    let frame = ready.evaluate(time, &BTreeMap::new()).unwrap();
    let sample = prepared().evaluate(time);
    assert_eq!(frame.sources[SOURCE_ID], sample);
    let expected = frame.authored[PERMEABILITY] * (1.0 + 0.4 * numeric(sample.clone()));
    assert!((frame.parameters[PERMEABILITY] - expected).abs() < 1e-10);
    assert_eq!(
        ready
            .evaluate(time, &BTreeMap::from([(SOURCE_ID.into(), sample)]))
            .unwrap(),
        frame
    );
    assert!(ready
        .evaluate(
            time,
            &BTreeMap::from([(SOURCE_ID.into(), SignalSample::Silent)])
        )
        .is_err());

    let mut renamed = project.clone();
    renamed.title = "Same prepared rhythm".into();
    let retained = CompiledProject::compile_reusing(renamed, Some(&ready)).unwrap();
    assert!(retained.missing_planning_audio().is_empty());
    assert_eq!(retained.evaluate(time, &BTreeMap::new()).unwrap(), frame);

    recipe(&mut project).selector.min_hz = 2.8;
    let changed = CompiledProject::compile_reusing(project, Some(&ready)).unwrap();
    assert_eq!(changed.missing_planning_audio(), &[SOURCE_ID.to_owned()]);
    assert!(changed.evaluate(time, &BTreeMap::new()).is_err());
}

#[test]
fn legacy_versions_cannot_claim_new_rhythmic_source_semantics() {
    let baseline = serde_json::to_value(rhythm_project()).unwrap();
    for version in 1..=6 {
        let mut legacy = baseline.clone();
        legacy["version"] = json!(version);
        legacy["engine_version"] = json!(format!("fractalsync-project/{version}"));
        let error = parse_value(legacy).unwrap_err();
        assert!(
            error.contains("rhythmic sources require native project v7"),
            "legacy version {version}: {error}"
        );
    }
}

#[test]
fn native_v6_migration_preserves_the_executed_nonrhythmic_project() {
    let mut project = Project::new("legacy-v6", "Existing native project", 2.0).unwrap();
    project
        .routing
        .parameters
        .iter_mut()
        .find(|p| p.id == "camera.zoom")
        .unwrap()
        .authored = Authored::Envelope {
        interpolation: Interpolation::Septic,
        keys: vec![
            Key {
                id: "old-zoom.start".into(),
                time: 0.0,
                value: 1.25,
            },
            Key {
                id: "old-zoom.end".into(),
                time: 2.0,
                value: 2.0,
            },
        ],
        fallback: None,
    };
    let expected = CompiledProject::compile(project.clone()).unwrap();
    let mut legacy = serde_json::to_value(&project).unwrap();
    legacy["version"] = json!(6);
    legacy["engine_version"] = json!("fractalsync-project/6");
    let migrated = parse_value(legacy).unwrap();
    assert_eq!(migrated.version, 7);
    assert_eq!(migrated.routing, project.routing);
    assert_eq!(migrated.instrument, project.instrument);
    assert_eq!(migrated.source_bindings, project.source_bindings);
    let actual = CompiledProject::compile(migrated).unwrap();
    for time in [0.0, 0.071, 0.5, 1.0, 1.417, 2.0] {
        assert_eq!(
            actual.evaluate(time, &BTreeMap::new()).unwrap(),
            expected.evaluate(time, &BTreeMap::new()).unwrap()
        );
    }
}

#[test]
fn invalid_native_rhythm_recipes_and_nonscalar_source_ports_are_refused() {
    let baseline = rhythm_project();
    let mut bad = baseline.clone();
    recipe(&mut bad).selector.min_hz = 4.0;
    assert!(bad.validate().is_err());
    let mut bad = baseline.clone();
    recipe(&mut bad).selector.min_confidence = 1.1;
    assert!(bad.validate().is_err());
    let mut bad = baseline.clone();
    recipe(&mut bad).smoothing_time_constant_seconds = 0.0;
    assert!(bad.validate().is_err());
    let mut bad = baseline.clone();
    bad.assets.clear();
    assert!(bad.validate().is_err());
    let mut bad = baseline;
    bad.routing.sources[0].port = Port::Audio { channels: 1 };
    bad.routing.sources[0].clock = Clock::AudioSamples {
        sample_rate_hz: 48_000,
    };
    assert!(bad.validate().is_err());
}
