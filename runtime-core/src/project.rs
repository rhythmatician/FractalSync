//! Native, authored FractalSync documents, independent of rehearsal evidence.
//!
//! The persistent graph is the existing typed routing contract. Compilation
//! validates and indexes that graph once; preview and export then execute the
//! same Rust evaluators. Media preparation and filesystem IO belong to hosts.
//! Version 2 adds an executable parameter registry, reference musical transport
//! and C³ Hermite authoring. Version 1 files migrate without changing their
//! physical-coordinate septic envelopes or recorded renderer defaults.
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::choreography_additive_routing;
use crate::choreography_routing::{
    self as routing, Authored, Bounds, Clock, Composition, Document, Interpolation, Port,
    Provenance, Semantic, SignalSample, Unit,
};
use crate::project_registry;
use crate::project_spline::{CompiledSpline, SplineCoordinate};
use crate::project_transport::{
    AutomationClock, CompiledTransport, MusicalPosition, ProjectTransport,
};

pub const FORMAT: &str = "fractalsync";
pub const VERSION: u32 = 2;
pub const ENGINE_VERSION: &str = "fractalsync-project/2";

fn empty_workspace() -> Value {
    Value::Object(Default::default())
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Project {
    pub format: String,
    pub version: u32,
    pub engine_version: String,
    pub id: String,
    pub title: String,
    pub duration_seconds: f64,
    pub routing: Document,
    pub source_bindings: Vec<SourceBinding>,
    pub assets: Vec<Asset>,
    pub markers: Vec<Marker>,
    #[serde(default = "empty_workspace")]
    pub workspace: Value,
    pub instrument: Instrument,
    pub transport: ProjectTransport,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Asset {
    pub id: String,
    pub name: String,
    pub media_type: String,
    pub sha256: String,
    pub byte_length: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Marker {
    pub id: String,
    pub label: String,
    pub time_seconds: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Instrument {
    pub kind: InstrumentKind,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InstrumentKind {
    Julia,
}

/// Bounds belong to the authored control, not a sampling-based guess of its
/// extrema. Cutoff bands use disjoint certified ranges to prevent crossings.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DspAutomation {
    pub bounds: Bounds,
    pub authored: Authored,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SourceBinding {
    pub source_id: String,
    pub provider: SourceProvider,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SourceProvider {
    Authored {
        value: Authored,
    },
    AudioRms {
        asset_id: String,
        band: Band,
        low_hz: f64,
        high_hz: f64,
        rms_window_seconds: f64,
        normalization_gain: f64,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        automation: BTreeMap<String, DspAutomation>,
    },
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Band {
    Low,
    Mid,
    High,
}

/// No asset bytes are read when constructing or parsing a project.
impl Project {
    pub fn new(
        id: impl Into<String>,
        title: impl Into<String>,
        duration_seconds: f64,
    ) -> Result<Self, String> {
        let project = Self {
            format: FORMAT.into(),
            version: VERSION,
            engine_version: ENGINE_VERSION.into(),
            id: id.into(),
            title: title.into(),
            duration_seconds,
            routing: Document {
                version: 2,
                evidence_scope: None,
                parameters: project_registry::instrument_parameters([-0.745, 0.186]),
                sources: Vec::new(),
                routes: Vec::new(),
            },
            source_bindings: Vec::new(),
            assets: Vec::new(),
            markers: Vec::new(),
            workspace: empty_workspace(),
            instrument: Instrument {
                kind: InstrumentKind::Julia,
            },
            transport: ProjectTransport::default(),
        };
        project.validate()?;
        Ok(project)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.format != FORMAT || self.version != VERSION {
            return Err("unsupported FractalSync project format or version".into());
        }
        if self.engine_version != ENGINE_VERSION {
            return Err(format!(
                "unsupported project engine version: {}",
                self.engine_version
            ));
        }
        if !valid_id(&self.id) || self.title.trim().is_empty() {
            return Err("project identity and title must be nonempty".into());
        }
        if !self.duration_seconds.is_finite() || self.duration_seconds <= 0.0 {
            return Err("project duration must be finite and positive".into());
        }
        if !self.workspace.is_object() {
            return Err("workspace preferences must be a JSON object".into());
        }
        let transport = CompiledTransport::compile(&self.transport)?;
        transport.position_at_seconds(self.duration_seconds)?;
        if self.routing.version != 2 {
            return Err("native v2 requires routing version 2".into());
        }
        if self.routing.evidence_scope.is_some() {
            return Err("native projects do not support recorded evidence scopes; retain the legacy document".into());
        }
        self.routing.validate()?;
        project_registry::validate_parameters(&self.routing.parameters)?;

        let mut ids = BTreeSet::new();
        for parameter in &self.routing.parameters {
            register_id(&mut ids, &parameter.id)?;
        }
        for source in &self.routing.sources {
            register_id(&mut ids, &source.id)?;
            if matches!(source.provenance, Provenance::RecordedStudio { .. }) {
                return Err(format!(
                    "source {} uses recorded studio evidence, unsupported in native projects",
                    source.id
                ));
            }
            if !matches!(
                (&source.port, &source.clock),
                (Port::Control {
                    semantic: Semantic::NormalizedLevel,
                    unit: Unit::NormalizedAmplitude,
                    bounds,
                }, Clock::SongSeconds) if bounds.min == 0.0 && bounds.max == 1.0
            ) {
                return Err(format!(
                    "native source {} must be a song-clock normalized level in [0, 1]",
                    source.id
                ));
            }
        }
        for route in &self.routing.routes {
            register_id(&mut ids, &route.id)?;
            register_id(&mut ids, &route.depth.parameter_id)?;
            if route.active_intervals.is_some() || route.weight_source_id.is_some() {
                return Err(format!("route {} uses unsupported activation intervals or weight sources; automate depth instead", route.id));
            }
        }

        let mut assets = BTreeMap::new();
        for asset in &self.assets {
            register_id(&mut ids, &asset.id)?;
            if asset.name.trim().is_empty()
                || !asset.media_type.contains('/')
                || asset.media_type.chars().any(char::is_whitespace)
                || asset.byte_length == 0
                || asset.byte_length > 9_007_199_254_740_991
                || asset.sha256.len() != 64
                || !asset
                    .sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            {
                return Err(format!("invalid asset metadata: {}", asset.id));
            }
            if asset
                .location
                .as_ref()
                .is_some_and(|path| !safe_relative_location(path))
            {
                return Err(format!(
                    "asset {} requires a safe relative location",
                    asset.id
                ));
            }
            assets.insert(asset.id.as_str(), asset);
        }
        for marker in &self.markers {
            register_id(&mut ids, &marker.id)?;
            if marker.label.trim().is_empty() || !self.contains_time(marker.time_seconds) {
                return Err(format!("invalid timeline marker: {}", marker.id));
            }
        }

        for parameter in &self.routing.parameters {
            validate_coordinate_unit(&parameter.authored, parameter.unit)?;
            validate_native_authored(
                &parameter.authored,
                &parameter.bounds,
                self.duration_seconds,
                &transport,
                &mut ids,
            )
            .map_err(|e| format!("parameter {}: {e}", parameter.id))?;
        }
        for route in &self.routing.routes {
            validate_coordinate_unit(&route.depth.authored, route.depth.unit)?;
            validate_native_authored(
                &route.depth.authored,
                &route.depth.bounds,
                self.duration_seconds,
                &transport,
                &mut ids,
            )
            .map_err(|e| format!("route {} depth: {e}", route.id))?;
        }

        let sources: BTreeSet<&str> = self.routing.sources.iter().map(|s| s.id.as_str()).collect();
        let mut bound = BTreeSet::new();
        for binding in &self.source_bindings {
            if !sources.contains(binding.source_id.as_str())
                || !bound.insert(binding.source_id.as_str())
            {
                return Err(format!(
                    "unknown or duplicate source binding: {}",
                    binding.source_id
                ));
            }
            match &binding.provider {
                SourceProvider::Authored { value } => {
                    validate_coordinate_unit(value, Unit::NormalizedAmplitude)?;
                    validate_native_authored(
                        value,
                        &Bounds { min: 0.0, max: 1.0 },
                        self.duration_seconds,
                        &transport,
                        &mut ids,
                    )
                    .map_err(|e| format!("source {}: {e}", binding.source_id))?;
                }
                SourceProvider::AudioRms {
                    asset_id,
                    low_hz,
                    high_hz,
                    rms_window_seconds,
                    normalization_gain,
                    automation,
                    ..
                } => {
                    let asset = assets.get(asset_id.as_str()).ok_or_else(|| {
                        format!("source {} has a dangling audio asset", binding.source_id)
                    })?;
                    if !asset.media_type.starts_with("audio/") {
                        return Err(format!(
                            "source {} requires an audio asset",
                            binding.source_id
                        ));
                    }
                    if !low_hz.is_finite()
                        || !high_hz.is_finite()
                        || !(*low_hz > 28.0 && *low_hz < *high_hz && *high_hz < 5700.0)
                        || !rms_window_seconds.is_finite()
                        || !(0.001..=1.0).contains(rms_window_seconds)
                        || !normalization_gain.is_finite()
                        || *normalization_gain < 0.0
                    {
                        return Err(format!(
                            "invalid RMS provider settings: {}",
                            binding.source_id
                        ));
                    }
                    for descriptor in project_registry::audio_rms_descriptors(&binding.source_id) {
                        register_id(&mut ids, &descriptor.id)?;
                    }
                    validate_dsp_automation(
                        automation,
                        *low_hz,
                        *high_hz,
                        self.duration_seconds,
                        &transport,
                        &mut ids,
                    )
                    .map_err(|e| format!("source {}: {e}", binding.source_id))?;
                }
            }
        }
        if bound != sources {
            return Err("every native source requires exactly one provider binding".into());
        }
        Ok(())
    }

    /// Resolve a persistent authored-control ID for generic native editors.
    /// Returning owned values permits implicit static DSP constants without
    /// creating redundant keys or a second persisted authority.
    pub fn authored_control(&self, id: &str) -> Result<(Authored, Bounds), String> {
        if let Some(p) = self.routing.parameters.iter().find(|p| p.id == id) {
            return Ok((p.authored.clone(), p.bounds.clone()));
        }
        if let Some(r) = self
            .routing
            .routes
            .iter()
            .find(|r| r.depth.parameter_id == id)
        {
            return Ok((r.depth.authored.clone(), r.depth.bounds.clone()));
        }
        for binding in &self.source_bindings {
            match &binding.provider {
                SourceProvider::Authored { value } if binding.source_id == id => {
                    return Ok((value.clone(), Bounds { min: 0.0, max: 1.0 }))
                }
                SourceProvider::AudioRms {
                    low_hz,
                    high_hz,
                    normalization_gain,
                    rms_window_seconds,
                    automation,
                    ..
                } => {
                    if let Some(descriptor) =
                        project_registry::audio_rms_descriptors(&binding.source_id)
                            .into_iter()
                            .find(|d| d.id == id)
                    {
                        let project_registry::ParameterTarget::AudioRms { setting } =
                            descriptor.target
                        else {
                            unreachable!()
                        };
                        if let Some(control) = automation.get(setting.key()) {
                            return Ok((control.authored.clone(), control.bounds.clone()));
                        }
                        let value = match setting {
                            project_registry::AudioRmsSetting::LowHz => *low_hz,
                            project_registry::AudioRmsSetting::HighHz => *high_hz,
                            project_registry::AudioRmsSetting::NormalizationGain => {
                                *normalization_gain
                            }
                            project_registry::AudioRmsSetting::RmsWindowSeconds => {
                                *rms_window_seconds
                            }
                        };
                        return Ok((Authored::Constant { value }, descriptor.bounds));
                    }
                }
                _ => (),
            }
        }
        Err(format!("unknown authored control: {id}"))
    }

    pub fn registry(&self) -> Vec<project_registry::ParameterDescriptor> {
        let mut descriptors = project_registry::instrument_descriptors([-0.745, 0.186]);
        for binding in &self.source_bindings {
            if matches!(binding.provider, SourceProvider::AudioRms { .. }) {
                descriptors.extend(project_registry::audio_rms_descriptors(&binding.source_id));
            }
        }
        descriptors
    }

    fn contains_time(&self, time: f64) -> bool {
        time.is_finite() && time >= 0.0 && time <= self.duration_seconds
    }

    pub fn to_json(&self) -> Result<String, String> {
        self.validate()?;
        serde_json::to_string_pretty(self).map_err(|e| format!("cannot serialize project: {e}"))
    }
}

/// The sole file/protocol migration entry point. Unknown future versions fail;
/// v1 physical septic curves and persistent IDs are copied without resampling.
pub fn parse_json(json: &str) -> Result<Project, String> {
    parse_value(serde_json::from_str(json).map_err(|e| format!("invalid project JSON: {e}"))?)
}

pub fn parse_value(value: Value) -> Result<Project, String> {
    let project = if value.get("version").and_then(Value::as_u64) == Some(1) {
        migrate_v1(value)?
    } else {
        serde_json::from_value(value).map_err(|e| format!("invalid project JSON: {e}"))?
    };
    project.validate()?;
    Ok(project)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyInstrumentV1 {
    julia_seed: [f64; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LegacyProjectV1 {
    format: String,
    version: u32,
    engine_version: String,
    id: String,
    title: String,
    duration_seconds: f64,
    routing: Document,
    source_bindings: Vec<SourceBinding>,
    assets: Vec<Asset>,
    markers: Vec<Marker>,
    #[serde(default = "empty_workspace")]
    workspace: Value,
    instrument: LegacyInstrumentV1,
}

fn migrate_v1(value: Value) -> Result<Project, String> {
    let old: LegacyProjectV1 =
        serde_json::from_value(value).map_err(|e| format!("invalid native v1 project: {e}"))?;
    if old.format != FORMAT
        || old.version != 1
        || old.engine_version != "fractalsync-project/1"
        || old.routing.version != 1
    {
        return Err("unsupported native v1 format or engine version".into());
    }
    old.routing.validate()?;
    let seed = old.instrument.julia_seed;
    if seed.iter().any(|v| !v.is_finite() || v.abs() > 1.0e6) {
        return Err("v1 Julia seed exceeds the v2 renderer's supported range; the original file is unchanged".into());
    }
    let defaults = project_registry::instrument_parameters(seed);
    if old.routing.parameters.len() != 2 {
        return Err("native v1 requires exactly zoom and brightness parameters".into());
    }
    for expected in defaults.iter().take(2) {
        let actual = old
            .routing
            .parameters
            .iter()
            .find(|p| p.id == expected.id)
            .ok_or_else(|| format!("native v1 requires {}", expected.id))?;
        if actual.owner != expected.owner
            || actual.unit != expected.unit
            || actual.composition != expected.composition
            || actual.edit_coordinate != expected.edit_coordinate
            || actual.bounds.min < expected.bounds.min
            || actual.bounds.max > expected.bounds.max
        {
            return Err(format!(
                "native v1 descriptor does not match {}",
                expected.id
            ));
        }
    }
    let legacy_authoring = |a: &Authored| {
        matches!(
            a,
            Authored::Constant { .. }
                | Authored::Envelope {
                    interpolation: Interpolation::Septic,
                    ..
                }
        )
    };
    if old
        .routing
        .parameters
        .iter()
        .any(|p| !legacy_authoring(&p.authored))
        || old
            .routing
            .routes
            .iter()
            .any(|r| !legacy_authoring(&r.depth.authored))
        || old.source_bindings.iter().any(|b| match &b.provider {
            SourceProvider::Authored { value } => !legacy_authoring(value),
            SourceProvider::AudioRms { automation, .. } => !automation.is_empty(),
        })
    {
        return Err("native v1 authoring must be constant or physical septic; no implicit interpolation conversion is supported".into());
    }
    let mut routing = old.routing;
    routing.version = 2;
    routing.parameters.extend(defaults.into_iter().skip(2));
    Ok(Project {
        format: old.format,
        version: VERSION,
        engine_version: ENGINE_VERSION.into(),
        id: old.id,
        title: old.title,
        duration_seconds: old.duration_seconds,
        routing,
        source_bindings: old.source_bindings,
        assets: old.assets,
        markers: old.markers,
        workspace: old.workspace,
        instrument: Instrument {
            kind: InstrumentKind::Julia,
        },
        transport: ProjectTransport::default(),
    })
}

fn valid_id(id: &str) -> bool {
    !id.trim().is_empty() && id.trim() == id && !id.chars().any(char::is_control)
}

fn register_id(ids: &mut BTreeSet<String>, id: &str) -> Result<(), String> {
    if !valid_id(id) || !ids.insert(id.to_owned()) {
        return Err(format!("invalid or duplicate persistent ID: {id}"));
    }
    Ok(())
}

/// POSIX separators are the portable on-disk representation. Reject Windows
/// drive paths and path segments that Windows would normalize into traversal.
fn safe_relative_location(path: &str) -> bool {
    !path.is_empty()
        && !path.starts_with('/')
        && !path.contains(['\\', ':'])
        && !path.chars().any(char::is_control)
        && path.split('/').all(|part| {
            !part.is_empty() && part != "." && part != ".." && !part.ends_with(['.', ' '])
        })
}

fn validate_coordinate_unit(authored: &Authored, unit: Unit) -> Result<(), String> {
    if matches!(authored, Authored::Spline { spline }
        if spline.coordinate == SplineCoordinate::UnwrappedRadians)
        && unit != Unit::Radians
    {
        return Err("unwrapped-radians interpolation requires a radians-valued control".into());
    }
    Ok(())
}

fn validate_native_authored(
    authored: &Authored,
    bounds: &Bounds,
    duration: f64,
    transport: &CompiledTransport,
    ids: &mut BTreeSet<String>,
) -> Result<(), String> {
    match authored {
        Authored::Constant { .. } => (),
        Authored::Envelope {
            interpolation: Interpolation::Septic,
            keys,
            ..
        } => {
            for key in keys {
                register_id(ids, &key.id)?;
            }
        }
        Authored::Spline { spline } => {
            for node in &spline.nodes {
                register_id(ids, &node.id)?;
            }
        }
        _ => return Err(
            "native authoring supports constants, physical septic envelopes and C3 Hermite splines"
                .into(),
        ),
    }
    CompiledAuthored::compile(authored, bounds, duration, transport).map(|_| ())
}

pub(crate) fn validate_dsp_automation(
    automation: &BTreeMap<String, DspAutomation>,
    low_hz: f64,
    high_hz: f64,
    duration: f64,
    transport: &CompiledTransport,
    ids: &mut BTreeSet<String>,
) -> Result<(), String> {
    let mut low_max = low_hz;
    let mut high_min = high_hz;
    for (key, control) in automation {
        validate_coordinate_unit(&control.authored, Unit::Unitless)?;
        let b = &control.bounds;
        if !b.min.is_finite() || !b.max.is_finite() || b.min > b.max {
            return Err(format!("invalid bounds for DSP control {key}"));
        }
        match key.as_str() {
            "low_hz" | "high_hz" => {
                if b.min <= 28.0 || b.max >= 5700.0 {
                    return Err(
                        "cutoff automation bounds must stay strictly inside (28, 5700) Hz".into(),
                    );
                }
                if key == "low_hz" {
                    low_max = b.max;
                } else {
                    high_min = b.min;
                }
            }
            "normalization_gain" => {
                if b.min < 0.0 {
                    return Err("gain automation must be nonnegative".into());
                }
            }
            _ => return Err(format!("unsupported or static DSP control: {key}")),
        }
        validate_native_authored(&control.authored, b, duration, transport, ids)?;
    }
    if low_max >= high_min {
        return Err(
            "certified low-cutoff upper bound must be below the high-cutoff lower bound".into(),
        );
    }
    Ok(())
}

/// A single native authored control, compiled once independently of frame rate.
/// Legacy septic envelopes continue to blend physical endpoint values. Hermite
/// splines retain the immutable transport used to certify their bounds and C³
/// tempo boundaries. Editing the transport therefore requires recompilation;
/// evaluation cannot accidentally substitute an uncertified map.
#[derive(Clone, Debug)]
pub struct CompiledAuthored {
    bounds: Bounds,
    duration_seconds: f64,
    value: CompiledAuthoredValue,
}
#[derive(Clone, Debug)]
enum CompiledAuthoredValue {
    Legacy(Authored),
    Spline {
        clock: AutomationClock,
        spline: CompiledSpline,
        transport: CompiledTransport,
    },
}
impl CompiledAuthored {
    pub fn compile(
        value: &Authored,
        bounds: &Bounds,
        duration_seconds: f64,
        transport: &CompiledTransport,
    ) -> Result<Self, String> {
        if !duration_seconds.is_finite()
            || duration_seconds <= 0.0
            || !bounds.min.is_finite()
            || !bounds.max.is_finite()
            || bounds.min > bounds.max
        {
            return Err("invalid authored duration or bounds".into());
        }
        let compiled = match value {
            Authored::Constant { value } => {
                if !routing::within(*value, bounds) {
                    return Err("constant outside bounds".into());
                }
                CompiledAuthoredValue::Legacy(Authored::Constant { value: *value })
            }
            Authored::Envelope {
                interpolation: Interpolation::Septic,
                keys,
                ..
            } => {
                routing::validate_authored(value, bounds)?;
                if keys.iter().any(|k| k.time > duration_seconds) {
                    return Err("envelope key is beyond the project duration".into());
                }
                if keys
                    .windows(2)
                    .any(|p| !(p[1].value - p[0].value).is_finite())
                {
                    return Err(
                        "envelope value span exceeds finite interpolation arithmetic".into(),
                    );
                }
                CompiledAuthoredValue::Legacy(value.clone())
            }
            Authored::Spline { spline } => {
                let duration =
                    transport.clock_position(spline.time_coordinate, duration_seconds)?;
                let compiled = CompiledSpline::compile(spline, bounds, duration)?;
                if spline.time_coordinate == AutomationClock::ScoreQuarterNotes {
                    for &boundary in transport.tempo_discontinuities() {
                        if boundary <= 0.0 || boundary >= duration {
                            continue;
                        }
                        if !compiled.has_explicit_zero_jet(boundary) {
                            return Err(format!("score-clock spline needs an explicit zero-velocity/acceleration/jerk node at tempo change {boundary} quarter notes to remain C3"));
                        }
                    }
                }
                CompiledAuthoredValue::Spline {
                    clock: spline.time_coordinate,
                    spline: compiled,
                    transport: transport.clone(),
                }
            }
            _ => return Err("unsupported native authored representation".into()),
        };
        Ok(Self {
            bounds: bounds.clone(),
            duration_seconds,
            value: compiled,
        })
    }
    pub fn evaluate(&self, time_seconds: f64) -> Result<f64, String> {
        if !time_seconds.is_finite() || time_seconds < 0.0 || time_seconds > self.duration_seconds {
            return Err("authored time is outside the project duration".into());
        }
        match &self.value {
            CompiledAuthoredValue::Legacy(value) => {
                native_authored_value(value, &self.bounds, time_seconds)
            }
            CompiledAuthoredValue::Spline {
                clock,
                spline,
                transport,
            } => spline.evaluate(transport.clock_position(*clock, time_seconds)?),
        }
    }
}

fn native_authored_value(value: &Authored, bounds: &Bounds, time: f64) -> Result<f64, String> {
    let result = routing::evaluate_authored(value, time);
    // A septic blend of bounded endpoints is bounded in exact arithmetic.
    // Horner evaluation near the upper endpoint can overshoot by a few ulps.
    // Remove only that numerical residue, without changing legacy evaluators
    // or introducing a saturation stage into the mathematical trajectory.
    let tolerance = 1e-12 * result.abs().max(1.0);
    if !result.is_finite() || result < bounds.min - tolerance || result > bounds.max + tolerance {
        return Err("native authored interpolation exceeded its bounds".into());
    }
    Ok(result.clamp(bounds.min, bounds.max))
}

/// Immutable compiled document. Discard/recompile after an authored edit;
/// workspace-only changes have no effect on evaluation.
#[derive(Clone, Debug)]
pub struct CompiledProject {
    project: Project,
    parameter_plans: Vec<routing::ParameterPlan>,
    /// Binding index for each source in document order.
    source_bindings: Vec<usize>,
    transport: CompiledTransport,
    authored: BTreeMap<String, CompiledAuthored>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ProjectFrame {
    pub time_seconds: f64,
    pub musical_position: MusicalPosition,
    pub parameters: BTreeMap<String, f64>,
    /// Destination baselines, route depths and authored source values.
    pub authored: BTreeMap<String, f64>,
    /// A missing external sample is absent; explicit invalid/silent samples
    /// remain distinct. Active missing/invalid samples prevent a resolved frame.
    pub sources: BTreeMap<String, SignalSample>,
}

impl CompiledProject {
    pub fn compile(project: Project) -> Result<Self, String> {
        project.validate()?;
        let parameter_plans = routing::compile_parameter_plans(&project.routing)?;
        let transport = CompiledTransport::compile(&project.transport)?;
        let mut authored = BTreeMap::new();
        for parameter in &project.routing.parameters {
            authored.insert(
                parameter.id.clone(),
                CompiledAuthored::compile(
                    &parameter.authored,
                    &parameter.bounds,
                    project.duration_seconds,
                    &transport,
                )?,
            );
        }
        for route in &project.routing.routes {
            authored.insert(
                route.depth.parameter_id.clone(),
                CompiledAuthored::compile(
                    &route.depth.authored,
                    &route.depth.bounds,
                    project.duration_seconds,
                    &transport,
                )?,
            );
        }
        for binding in &project.source_bindings {
            match &binding.provider {
                SourceProvider::Authored { value } => {
                    authored.insert(
                        binding.source_id.clone(),
                        CompiledAuthored::compile(
                            value,
                            &Bounds { min: 0.0, max: 1.0 },
                            project.duration_seconds,
                            &transport,
                        )?,
                    );
                }
                SourceProvider::AudioRms {
                    low_hz,
                    high_hz,
                    normalization_gain,
                    rms_window_seconds,
                    automation,
                    ..
                } => {
                    for descriptor in project_registry::audio_rms_descriptors(&binding.source_id) {
                        let project_registry::ParameterTarget::AudioRms { setting } =
                            descriptor.target
                        else {
                            unreachable!()
                        };
                        let value = match setting {
                            project_registry::AudioRmsSetting::LowHz => *low_hz,
                            project_registry::AudioRmsSetting::HighHz => *high_hz,
                            project_registry::AudioRmsSetting::NormalizationGain => {
                                *normalization_gain
                            }
                            project_registry::AudioRmsSetting::RmsWindowSeconds => {
                                *rms_window_seconds
                            }
                        };
                        let constant = Authored::Constant { value };
                        let (value, bounds) = automation
                            .get(setting.key())
                            .map(|a| (&a.authored, &a.bounds))
                            .unwrap_or((&constant, &descriptor.bounds));
                        authored.insert(
                            descriptor.id,
                            CompiledAuthored::compile(
                                value,
                                bounds,
                                project.duration_seconds,
                                &transport,
                            )?,
                        );
                    }
                }
            }
        }
        let bindings: BTreeMap<&str, usize> = project
            .source_bindings
            .iter()
            .enumerate()
            .map(|(index, binding)| (binding.source_id.as_str(), index))
            .collect();
        let source_bindings = project
            .routing
            .sources
            .iter()
            .map(|source| {
                bindings
                    .get(source.id.as_str())
                    .copied()
                    .ok_or_else(|| "missing source binding".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            project,
            parameter_plans,
            source_bindings,
            transport,
            authored,
        })
    }

    pub fn project(&self) -> &Project {
        &self.project
    }

    pub fn transport(&self) -> &CompiledTransport {
        &self.transport
    }

    /// Show authored curves immediately, without decoding media or inventing
    /// placeholder modulation values. This is also the editor's plotting seam.
    pub fn authored(&self, time: f64) -> Result<BTreeMap<String, f64>, String> {
        if !self.project.contains_time(time) {
            return Err("sample time must be within the project duration".into());
        }
        let values = self
            .authored
            .iter()
            .map(|(id, value)| Ok((id.clone(), value.evaluate(time)?)))
            .collect::<Result<BTreeMap<_, _>, String>>()?;
        Ok(values)
    }

    pub fn evaluate(
        &self,
        time: f64,
        audio_samples: &BTreeMap<String, SignalSample>,
    ) -> Result<ProjectFrame, String> {
        let authored = self.authored(time)?;
        let mut sources = BTreeMap::new();
        for (source, &index) in self
            .project
            .routing
            .sources
            .iter()
            .zip(&self.source_bindings)
        {
            let binding = &self.project.source_bindings[index];
            let sample = match &binding.provider {
                SourceProvider::Authored { .. } => Some(SignalSample::Valid {
                    value: authored[&source.id],
                }),
                SourceProvider::AudioRms { .. } => {
                    audio_samples.get(&source.id).map(|sample| match sample {
                        SignalSample::Valid { value }
                            if !value.is_finite() || !(0.0..=1.0).contains(value) =>
                        {
                            SignalSample::Invalid {
                                reason: "normalized source sample outside [0, 1]".into(),
                            }
                        }
                        sample => sample.clone(),
                    })
                }
            };
            if let Some(sample) = sample {
                sources.insert(source.id.clone(), sample);
            }
        }
        let mut parameters = BTreeMap::new();
        for plan in &self.parameter_plans {
            let parameter = &self.project.routing.parameters[plan.parameter_index];
            let resolved = match parameter.composition {
                Composition::MultiplyOnePlus => {
                    self.project
                        .routing
                        .evaluate_indexed(plan, time, &sources, true, Some(&authored))?
                        .resolved_physical
                }
                Composition::Add => {
                    choreography_additive_routing::evaluate_indexed(
                        &self.project.routing,
                        plan,
                        time,
                        &sources,
                        Some(&authored),
                    )?
                    .resolved_physical
                }
            };
            let value = resolved.ok_or_else(|| {
                format!(
                    "parameter {} has an active missing or invalid source",
                    parameter.id,
                )
            })?;
            parameters.insert(parameter.id.clone(), value);
        }
        Ok(ProjectFrame {
            time_seconds: time,
            musical_position: self.transport.position_at_seconds(time)?,
            parameters,
            authored,
            sources,
        })
    }
}

#[cfg(test)]
mod regularity_tests {
    use super::*;

    #[test]
    fn septic_coefficients_match_values_and_three_zero_endpoint_derivatives() {
        // Coefficients used by routing::evaluate_authored, not sampled frames.
        let mut derivative = routing::SEPTIC_COEFFICIENTS.to_vec();
        assert_eq!(derivative[0], 0.0);
        assert_eq!(derivative.iter().sum::<f64>(), 1.0);
        for _ in 1..=3 {
            derivative = derivative
                .iter()
                .enumerate()
                .skip(1)
                .map(|(power, coefficient)| power as f64 * coefficient)
                .collect();
            assert_eq!(derivative[0], 0.0);
            assert_eq!(derivative.iter().sum::<f64>(), 0.0);
        }
        // Matching these endpoint jets joins every segment to the next and
        // to constant extension. Runtime sample providers need their own
        // reconstruction guarantee; this does not certify arbitrary samples.
    }
}
