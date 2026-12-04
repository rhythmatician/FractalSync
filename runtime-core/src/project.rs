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
use crate::project_audio::PreparedAudio;
use crate::project_bezier::CompiledBezier;
use crate::project_landmark_camera::{CameraFrame, LandmarkCamera};
use crate::project_map_drive::{self, DriveAxis, DriveSample, MapDriveFrame};
use crate::project_map_path::{CompiledMapPath, MapGeometry, MapPath, PlanningSensitivitySchedule};
use crate::project_musical::{RhythmInspection, RhythmSourceConfig};
use crate::project_registry;
use crate::project_scale_twist::{self, ScaleTwistFrame};
use crate::project_scale_twist_path::ScaleTwistPath;
use crate::project_spline::{CompiledSpline, SplineCoordinate};
use crate::project_transport::{
    AutomationClock, CompiledTransport, MusicalPosition, ProjectTransport,
};

pub const FORMAT: &str = "fractalsync";
pub const VERSION: u32 = 7;
pub const ENGINE_VERSION: &str = "fractalsync-project/7";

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
    /// Optional versioned camera reference track; absent retains the old evaluator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub landmark_camera: Option<LandmarkCamera>,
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
    /// None explicitly retains legacy Cartesian authoring on v1/v2 migration.
    /// A surface path is the sole authority for both displayed c coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_path: Option<MapPath>,
    /// Native v5 stores the shared surface controls in the marked multiplier
    /// chart. Exactly one spatial representation may own the authored path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_twist_path: Option<ScaleTwistPath>,
}

impl Instrument {
    pub fn is_surface(&self) -> bool {
        self.c_path.is_some() || self.scale_twist_path.is_some()
    }

    pub fn is_scale_twist(&self) -> bool {
        self.scale_twist_path.is_some()
    }

    /// The metric solver works in c coordinates. This is a derived chart
    /// conversion, not a second authored path or a flat Scale/Twist spline.
    pub fn map_path(&self) -> Result<Option<MapPath>, String> {
        match (&self.c_path, &self.scale_twist_path) {
            (Some(_), Some(_)) => {
                Err("an instrument may own only one Map path representation".into())
            }
            (Some(path), None) => Ok(Some(path.clone())),
            (None, Some(path)) => path.to_map_path().map(Some),
            (None, None) => Ok(None),
        }
    }

    pub fn map_clock(&self) -> Option<AutomationClock> {
        self.scale_twist_path
            .as_ref()
            .map(|p| p.time_coordinate)
            .or_else(|| self.c_path.as_ref().map(|p| p.time_coordinate))
    }

    pub fn set_map_path(&mut self, path: MapPath) -> Result<(), String> {
        if self.is_scale_twist() {
            self.scale_twist_path = Some(ScaleTwistPath::from_map_path_preserving(
                &path,
                self.scale_twist_path.as_ref(),
            )?);
            self.c_path = None;
        } else {
            self.c_path = Some(path);
        }
        Ok(())
    }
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
    /// Experimental temporal-mode selection with an explicit scalar phase
    /// projection. Persistent criteria never contain a transient mode ID.
    AudioRhythm {
        asset_id: String,
        config: RhythmSourceConfig,
    },
}

impl SourceProvider {
    pub fn audio_asset_id(&self) -> Option<&str> {
        match self {
            Self::AudioRms { asset_id, .. } | Self::AudioRhythm { asset_id, .. } => Some(asset_id),
            Self::Authored { .. } => None,
        }
    }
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
        let mut path = ScaleTwistPath::constant([-0.745, 0.186])?;
        path.geometry.sensitivity_metric = Some(crate::project_permeability::default_metric());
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
                parameters: project_registry::sensitivity_instrument_parameters(),
                sources: Vec::new(),
                routes: Vec::new(),
            },
            source_bindings: Vec::new(),
            assets: Vec::new(),
            markers: Vec::new(),
            workspace: empty_workspace(),
            instrument: Instrument {
                kind: InstrumentKind::Julia,
                c_path: None,
                scale_twist_path: Some(path),
            },
            transport: ProjectTransport::default(),
            landmark_camera: None,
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
            return Err("native projects require routing version 2".into());
        }
        if self.routing.evidence_scope.is_some() {
            return Err("native projects do not support recorded evidence scopes; retain the legacy document".into());
        }
        let map_path = self.instrument.map_path()?;
        if self.has_shore_permeability()
            && map_path.as_ref().is_none_or(|path| {
                path.version != crate::project_map_path::VERSION_V3
                    || path.geometry.sensitivity_metric.is_none()
            })
        {
            return Err(
                "Shore permeability requires an intrinsic sensitivity control-point path".into(),
            );
        }
        if let Some(path) = &self.instrument.scale_twist_path {
            path.validate_shape(
                transport.clock_position(path.time_coordinate, self.duration_seconds)?,
            )?;
        }
        self.execution_routing().validate()?;
        if self.instrument.is_surface() {
            project_registry::validate_surface_parameters(&self.routing.parameters)?;
        } else {
            project_registry::validate_parameters(&self.routing.parameters)?;
        }

        let mut ids = BTreeSet::new();
        if let Some(camera) = &self.landmark_camera {
            camera.validate(self.duration_seconds)?;
            for event in &camera.events {
                register_id(&mut ids, &event.id)?;
            }
        }
        if let Some(path) = &map_path {
            path.validate_shape(
                transport.clock_position(path.time_coordinate, self.duration_seconds)?,
            )?;
            for id in [
                "julia.seed_real",
                "julia.seed_imag",
                "julia.scale",
                "julia.turn",
            ] {
                register_id(&mut ids, id)?;
            }
            if self.instrument.is_scale_twist() {
                register_id(&mut ids, "julia.twist")?;
            }
            for node in &path.nodes {
                register_id(&mut ids, &node.id)?;
            }
        }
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
                SourceProvider::AudioRhythm { asset_id, config } => {
                    let asset = assets.get(asset_id.as_str()).ok_or_else(|| {
                        format!("source {} has a dangling audio asset", binding.source_id)
                    })?;
                    if !asset.media_type.starts_with("audio/") {
                        return Err(format!(
                            "source {} requires an audio asset", binding.source_id
                        ));
                    }
                    config.validate()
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
        let mut descriptors = if self.instrument.is_scale_twist() {
            project_registry::scale_twist_instrument_descriptors()
        } else {
            project_registry::project_instrument_descriptors(self.instrument.is_surface())
        };
        if self.has_shore_permeability() {
            descriptors.push(project_registry::shore_permeability_descriptor());
        }
        for binding in &self.source_bindings {
            if matches!(binding.provider, SourceProvider::AudioRms { .. }) {
                descriptors.extend(project_registry::audio_rms_descriptors(&binding.source_id));
            }
        }
        descriptors
    }

    pub fn has_shore_permeability(&self) -> bool {
        self.routing
            .parameters
            .iter()
            .any(|p| p.id == project_registry::SHORE_PERMEABILITY)
    }

    /// Replace one actual authored control. The caller compiles the complete
    /// candidate before installing it, including cross-control DSP constraints.
    pub fn set_authored_control(
        &mut self,
        id: &str,
        value: Authored,
        dsp_bounds: Option<Bounds>,
    ) -> Result<(), String> {
        if let Some(p) = self.routing.parameters.iter_mut().find(|p| p.id == id) {
            p.authored = value;
            return Ok(());
        }
        if let Some(r) = self
            .routing
            .routes
            .iter_mut()
            .find(|r| r.depth.parameter_id == id)
        {
            r.depth.authored = value;
            return Ok(());
        }
        for binding in &mut self.source_bindings {
            match &mut binding.provider {
                SourceProvider::Authored { value: target } if binding.source_id == id => {
                    *target = value;
                    return Ok(());
                }
                SourceProvider::AudioRms { automation, .. } => {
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
                        if !descriptor.automation_eligible {
                            return Err("This DSP setting does not permit automation".into());
                        }
                        let bounds = dsp_bounds
                            .or_else(|| automation.get(setting.key()).map(|a| a.bounds.clone()))
                            .unwrap_or(descriptor.preferred_bounds);
                        automation.insert(
                            setting.key().into(),
                            DspAutomation {
                                bounds,
                                authored: value,
                            },
                        );
                        return Ok(());
                    }
                }
                _ => (),
            }
        }
        Err(format!("unknown authored control: {id}"))
    }

    /// Derived scalar adapters let the existing typed graph validate and
    /// execute signal ports. Their zero baselines are never saved or editable.
    fn execution_routing(&self) -> Document {
        let mut routing = self.routing.clone();
        if self.instrument.is_scale_twist() {
            routing
                .parameters
                .extend(project_registry::scale_twist_drive_parameters());
        } else if self.instrument.c_path.is_some() {
            routing.parameters.extend(
                project_registry::map_drive_descriptors()
                    .iter()
                    .map(|d| d.parameter()),
            );
        }
        routing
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
    if value.get("version").and_then(Value::as_u64).is_some_and(|v| v < 7)
        && value.get("source_bindings").and_then(Value::as_array)
            .is_some_and(|bindings| {
                bindings.iter().any(|binding| {
                    binding.pointer("/provider/kind").and_then(Value::as_str)
                        == Some("audio_rhythm")
                })
            })
    {
        return Err("rhythmic sources require native project v7".into());
    }
    let project = match value.get("version").and_then(Value::as_u64) {
        Some(1) => migrate_v1(value)?,
        Some(2) => migrate_v2(value)?,
        Some(3) => migrate_v3(value)?,
        Some(4) => migrate_v4(value)?,
        Some(5) => migrate_v5(value)?,
        Some(6) => migrate_v6(value)?,
        _ => serde_json::from_value(value).map_err(|e| format!("invalid project JSON: {e}"))?,
    };
    project.validate()?;
    Ok(project)
}

fn migrate_v6(value: Value) -> Result<Project, String> {
    if value.get("engine_version").and_then(Value::as_str) != Some("fractalsync-project/6") {
        return Err("unsupported native v6 engine".into());
    }
    let mut project: Project =
        serde_json::from_value(value).map_err(|e| format!("invalid native v6 project: {e}"))?;
    // Existing authored geometry, RMS recipes and routing retain their exact
    // evaluators. The new provider is opt-in; migration never adds one.
    project.version = VERSION;
    project.engine_version = ENGINE_VERSION.into();
    Ok(project)
}

fn migrate_v5(value: Value) -> Result<Project, String> {
    if value.get("engine_version").and_then(Value::as_str) != Some("fractalsync-project/5") {
        return Err("unsupported native v5 engine".into());
    }
    reject_legacy_permeability(&value)?;
    let mut project: Project =
        serde_json::from_value(value).map_err(|e| format!("invalid native v5 project: {e}"))?;
    // Absence of a planning control is meaningful: the saved SDF or fixed
    // sensitivity geometry remains the authority. Never adopt on file load.
    project.version = VERSION;
    project.engine_version = ENGINE_VERSION.into();
    Ok(project)
}

fn reject_legacy_permeability(value: &Value) -> Result<(), String> {
    if value
        .pointer("/routing/parameters")
        .and_then(Value::as_array)
        .is_some_and(|parameters| {
            parameters.iter().any(|p| {
                p.get("id").and_then(Value::as_str) == Some(project_registry::SHORE_PERMEABILITY)
            })
        })
    {
        return Err("Shore permeability requires native project v6".into());
    }
    Ok(())
}

fn reject_legacy_scale_twist(value: &Value) -> Result<(), String> {
    reject_legacy_permeability(value)?;
    if value
        .pointer("/instrument/c_path/geometry/sensitivity_metric")
        .is_some()
    {
        return Err("sensitivity planning requires native project v5".into());
    }
    if value.get("landmark_camera").is_some() {
        return Err(
            "landmark camera requires native project v5 with the landmark-camera/1 extension"
                .into(),
        );
    }
    if value
        .get("instrument")
        .and_then(|i| i.get("scale_twist_path"))
        .is_some()
    {
        return Err("Scale/Twist path coordinates require native project v5".into());
    }
    Ok(())
}

fn migrate_v4(value: Value) -> Result<Project, String> {
    reject_legacy_scale_twist(&value)?;
    if value.get("engine_version").and_then(Value::as_str) != Some("fractalsync-project/4") {
        return Err("unsupported native v4 engine".into());
    }
    let mut project: Project =
        serde_json::from_value(value).map_err(|e| format!("invalid native v4 project: {e}"))?;
    // Retain the authored c coordinates, solver and local-direction depth units.
    project.version = VERSION;
    project.engine_version = ENGINE_VERSION.into();
    Ok(project)
}

fn migrate_v3(value: Value) -> Result<Project, String> {
    reject_legacy_scale_twist(&value)?;
    if value.get("engine_version").and_then(Value::as_str) != Some("fractalsync-project/3") {
        return Err("unsupported native v3 engine".into());
    }
    if let Some(path) = value.get("instrument").and_then(|i| i.get("c_path")) {
        if !path.is_null()
            && (path.get("version").and_then(Value::as_str)
                != Some(crate::project_map_path::VERSION)
                || path
                    .get("geometry")
                    .and_then(|g| g.get("provider_version"))
                    .and_then(Value::as_str)
                    != Some(crate::geometry_provider::GEOMETRY_PROVIDER_VERSION)
                || path
                    .get("nodes")
                    .and_then(Value::as_array)
                    .is_some_and(|nodes| {
                        nodes.iter().any(|node| {
                            ["jets", "incoming", "outgoing"]
                                .iter()
                                .any(|key| node.get(key).is_some())
                        })
                    }))
        {
            return Err("native v3 supports only map-path/1 without derivative fields".into());
        }
    }
    let mut project: Project =
        serde_json::from_value(value).map_err(|e| format!("invalid native v3 project: {e}"))?;
    reject_legacy_bezier(&project)?;
    project.version = VERSION;
    project.engine_version = ENGINE_VERSION.into();
    // Keep the old path model and its exact solver. Selecting control handles
    // is an explicit authored edit, never an effect of loading a file.
    Ok(project)
}

fn migrate_v2(value: Value) -> Result<Project, String> {
    reject_legacy_scale_twist(&value)?;
    if value.get("engine_version").and_then(Value::as_str) != Some("fractalsync-project/2")
        || value
            .get("instrument")
            .and_then(|i| i.get("c_path"))
            .is_some()
    {
        return Err("unsupported native v2 engine or surface authoring".into());
    }
    let mut project: Project =
        serde_json::from_value(value).map_err(|e| format!("invalid native v2 project: {e}"))?;
    reject_legacy_bezier(&project)?;
    project.version = VERSION;
    project.engine_version = ENGINE_VERSION.into();
    // Retain both old curves, all IDs and Cartesian routes exactly. Converting
    // a nonconstant trajectory into intrinsic geometry is an authored edit.
    project.instrument.c_path = None;
    Ok(project)
}

fn reject_legacy_bezier(project: &Project) -> Result<(), String> {
    fn has_bezier(value: &Authored) -> bool {
        match value {
            Authored::Bezier { .. } => true,
            Authored::Segmented { segments } => segments.iter().any(|s| has_bezier(&s.value)),
            _ => false,
        }
    }
    let found = project
        .routing
        .parameters
        .iter()
        .any(|p| has_bezier(&p.authored))
        || project
            .routing
            .routes
            .iter()
            .any(|r| has_bezier(&r.depth.authored))
        || project.source_bindings.iter().any(|s| match &s.provider {
            SourceProvider::Authored { value } => has_bezier(value),
            SourceProvider::AudioRms { automation, .. } => {
                automation.values().any(|a| has_bezier(&a.authored))
            }
            SourceProvider::AudioRhythm { .. } => false,
        });
    if found {
        Err("Bézier control-point authoring requires native project v4".into())
    } else {
        Ok(())
    }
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
            SourceProvider::AudioRhythm { .. } => true,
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
            c_path: None,
            scale_twist_path: None,
        },
        transport: ProjectTransport::default(),
        landmark_camera: None,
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
    let unwrapped = match authored {
        Authored::Spline { spline } => spline.coordinate == SplineCoordinate::UnwrappedRadians,
        Authored::Bezier { bezier } => bezier.coordinate == SplineCoordinate::UnwrappedRadians,
        _ => false,
    };
    if unwrapped && unit != Unit::Radians {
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
        Authored::Bezier { bezier } => {
            for node in &bezier.nodes {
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
    Bezier {
        clock: AutomationClock,
        curve: CompiledBezier,
        transport: CompiledTransport,
    },
}
/// Global derivative bound for the continuous native septic envelope.
pub(crate) fn septic_envelope_speed(value: &Authored) -> Result<f64, String> {
    let speed = match value {
        Authored::Constant { .. } => 0.0,
        Authored::Envelope {
            interpolation: Interpolation::Septic,
            keys,
            ..
        } => keys
            .windows(2)
            .map(|p| (35.0 / 16.0) * (p[1].value - p[0].value).abs() / (p[1].time - p[0].time))
            .fold(0.0, f64::max),
        _ => return Err("unsupported continuous speed provider".into()),
    };
    if !speed.is_finite() {
        return Err("nonfinite septic speed bound".into());
    }
    Ok(speed)
}
impl CompiledAuthored {
    /// The same physical value used by frame evaluation and its analytic
    /// derivative in song seconds, for time-dependent planning controls.
    pub fn value_and_rate(&self, time_seconds: f64) -> Result<[f64; 2], String> {
        let value = self.evaluate(time_seconds)?;
        let rate = match &self.value {
            CompiledAuthoredValue::Legacy(authored) => {
                native_authored_rate(authored, time_seconds)?
            }
            CompiledAuthoredValue::Spline {
                clock,
                spline,
                transport,
            } => {
                spline.value_and_rate(transport.clock_position(*clock, time_seconds)?)?[1]
                    * clock_rate(transport, *clock, time_seconds)?
            }
            CompiledAuthoredValue::Bezier {
                clock,
                curve,
                transport,
            } => {
                curve.value_and_rate(transport.clock_position(*clock, time_seconds)?)?[1]
                    * clock_rate(transport, *clock, time_seconds)?
            }
        };
        if !rate.is_finite() {
            return Err("nonfinite authored derivative".into());
        }
        Ok([value, rate])
    }
    pub(crate) fn maximum_physical_speed(&self) -> Result<f64, String> {
        let speed = match &self.value {
            CompiledAuthoredValue::Legacy(value) => septic_envelope_speed(value)?,
            CompiledAuthoredValue::Spline {
                clock,
                spline,
                transport,
            } => spline.maximum_physical_speed()? * transport.maximum_clock_rate(*clock),
            CompiledAuthoredValue::Bezier {
                clock,
                curve,
                transport,
            } => curve.maximum_physical_speed()? * transport.maximum_clock_rate(*clock),
        };
        if !speed.is_finite() {
            return Err("nonfinite authored speed bound".into());
        }
        Ok(speed)
    }
    pub(crate) fn absolute_bound(&self) -> f64 {
        // Constants need not inherit the much wider registry bounds.
        match &self.value {
            CompiledAuthoredValue::Legacy(Authored::Constant { value }) => value.abs(),
            _ => self.bounds.min.abs().max(self.bounds.max.abs()),
        }
    }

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
            Authored::Bezier { bezier } => {
                let duration =
                    transport.clock_position(bezier.time_coordinate, duration_seconds)?;
                let curve = CompiledBezier::compile(bezier, bounds, duration)?;
                if bezier.time_coordinate == AutomationClock::ScoreQuarterNotes {
                    for &boundary in transport.tempo_discontinuities() {
                        if boundary > 0.0
                            && boundary < duration
                            && !curve.has_explicit_zero_jet(boundary)
                        {
                            return Err("score-clock Bézier needs a zero-jet anchor at each hard tempo change".into());
                        }
                    }
                }
                CompiledAuthoredValue::Bezier {
                    clock: bezier.time_coordinate,
                    curve,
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
            CompiledAuthoredValue::Bezier {
                clock,
                curve,
                transport,
            } => curve.evaluate(transport.clock_position(*clock, time_seconds)?),
        }
    }
}

pub(crate) fn clock_rate(
    transport: &CompiledTransport,
    clock: AutomationClock,
    seconds: f64,
) -> Result<f64, String> {
    match clock {
        AutomationClock::SongSeconds => Ok(1.0),
        AutomationClock::ScoreQuarterNotes => Ok(transport.tempo_at_seconds(seconds)? / 60.0),
    }
}

pub(crate) fn native_authored_rate(value: &Authored, time: f64) -> Result<f64, String> {
    match value {
        Authored::Constant { .. } => Ok(0.0),
        Authored::Envelope {
            interpolation: Interpolation::Septic,
            keys,
            ..
        } => {
            let right = keys.partition_point(|key| key.time <= time);
            if right == 0 || right == keys.len() {
                return Ok(0.0);
            }
            let left = &keys[right - 1];
            let right = &keys[right];
            let duration = right.time - left.time;
            let u = (time - left.time) / duration;
            Ok((right.value - left.value) * 140.0 * u.powi(3) * (1.0 - u).powi(3) / duration)
        }
        _ => Err("unsupported native analytic derivative".into()),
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
    execution_routing: Document,
    parameter_plans: Vec<routing::ParameterPlan>,
    /// Binding index for each source in document order.
    source_bindings: Vec<usize>,
    transport: CompiledTransport,
    authored: BTreeMap<String, CompiledAuthored>,
    map_path: Option<CompiledMapPath>,
    permeability_schedule: Option<PlanningSensitivitySchedule>,
    prepared_audio: BTreeMap<String, PreparedAudio>,
    permeability_audio_ids: BTreeSet<String>,
    missing_permeability_audio: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct StackLayer {
    pub route_id: String,
    pub source_id: String,
    pub before: f64,
    pub after: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ParameterStack {
    pub authored: f64,
    pub resolved: f64,
    pub layers: Vec<StackLayer>,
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
    /// Observed rhythmic evidence is separate from its C³ execution value.
    /// A missing selection can still have a nonzero release tail.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub source_diagnostics: BTreeMap<String, RhythmInspection>,
    pub parameter_stacks: BTreeMap<String, ParameterStack>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_projection: Option<MapDriveFrame>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale_twist_projection: Option<ScaleTwistFrame>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_tracking: Option<CameraFrame>,
}

/// Structural zero detection keeps a neutral route neutral when its depth is
/// converted from a constant to an envelope or Hermite representation. This is
/// exact authoring inspection, not a sampled estimate or a small-value cutoff.
pub(crate) fn authored_is_identically_zero(authored: &Authored) -> bool {
    match authored {
        Authored::Constant { value } => *value == 0.0,
        Authored::Envelope { keys, fallback, .. } => {
            if keys.is_empty() {
                *fallback == Some(0.0)
            } else {
                keys.iter().all(|key| key.value == 0.0)
            }
        }
        Authored::Spline { spline } => {
            spline.coordinate != SplineCoordinate::NaturalLog
                && !spline.nodes.is_empty()
                && spline
                    .nodes
                    .iter()
                    .all(|node| node.jet().iter().all(|value| *value == 0.0))
        }
        Authored::Bezier { bezier } => {
            bezier.coordinate != SplineCoordinate::NaturalLog
                && !bezier.nodes.is_empty()
                && bezier.nodes.iter().all(|n| {
                    n.value == 0.0
                        && n.incoming.as_ref().is_none_or(|h| h.value == 0.0)
                        && n.outgoing.as_ref().is_none_or(|h| h.value == 0.0)
                })
        }
        _ => false,
    }
}

impl CompiledProject {
    pub fn compile(project: Project) -> Result<Self, String> {
        Self::compile_reusing(project, None)
    }

    /// Reuse immutable spatial spans across document edits. Every candidate
    /// still receives fresh schema, clock, routing and branch validation.
    pub fn compile_reusing(project: Project, previous: Option<&Self>) -> Result<Self, String> {
        let audio = previous
            .map(|old| {
                crate::project_permeability::retained_audio(
                    &project,
                    &old.project,
                    &old.prepared_audio,
                )
            })
            .unwrap_or_default();
        Self::compile_inner(project, previous, audio)
    }

    /// Compile against authenticated prepared media. A missing geometry source
    /// leaves an editable document whose performance frames are unavailable.
    /// Adding/replacing preparation recompiles the actual intrinsic path.
    pub fn compile_reusing_with_audio(
        project: Project,
        previous: Option<&Self>,
        audio: &[(&str, &PreparedAudio)],
    ) -> Result<Self, String> {
        let mut prepared = BTreeMap::new();
        for &(id, value) in audio {
            let binding = project.source_bindings.iter()
                .find(|binding| {
                    binding.source_id == id && binding.provider.audio_asset_id().is_some()
                })
                .ok_or_else(|| format!("prepared media has no native audio source {id}"))?;
            value.validate_for_provider(&binding.provider)?;
            if prepared.insert(id.to_string(), value.clone()).is_some() {
                return Err(format!("duplicate prepared source {id}"));
            }
        }
        Self::compile_inner(project, previous, prepared)
    }

    fn compile_inner(
        mut project: Project,
        previous: Option<&Self>,
        prepared_audio: BTreeMap<String, PreparedAudio>,
    ) -> Result<Self, String> {
        project.validate()?;
        let execution_routing = project.execution_routing();
        let parameter_plans = routing::compile_parameter_plans(&execution_routing)?;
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
                SourceProvider::AudioRhythm { .. } => (),
            }
        }
        let planning = crate::project_permeability::compile(
            &project,
            &execution_routing,
            &authored,
            &transport,
            &prepared_audio,
        )?;
        let mut map_definition = project.instrument.map_path()?;
        let profile_changed = previous
            .filter(|old| old.project.id == project.id)
            .is_some_and(|old| {
                old.permeability_schedule
                    .as_ref()
                    .map(PlanningSensitivitySchedule::identity)
                    != planning
                        .schedule
                        .as_ref()
                        .map(PlanningSensitivitySchedule::identity)
            });
        if planning.schedule.is_some() && (profile_changed || !planning.missing_audio.is_empty()) {
            if let Some(path) = &map_definition {
                let adjusted = crate::project_map_bezier::reproject_coupled_controls(
                    path,
                    planning.schedule.as_ref(),
                )?;
                if planning.missing_audio.is_empty() {
                    // A geometry edit is one document transaction: the outgoing
                    // handle owns the tangent and the incoming handle follows.
                    // Prepared media may finish this transaction later.
                    project.instrument.set_map_path(adjusted.clone())?;
                    // Compile exactly the persisted Scale/Twist coordinates.
                    // Its nonlinear f64 round trip can move c by a few ULPs;
                    // save/reopen must not select a different trajectory.
                    map_definition = project.instrument.map_path()?;
                } else {
                    // Until media is ready this is only an editable baseline;
                    // never replace saved handles with an incomplete profile.
                    map_definition = Some(adjusted);
                }
            }
        }
        let map_path = map_definition.as_ref().map(|path| {
                let duration =
                    transport.clock_position(path.time_coordinate, project.duration_seconds)?;
                let compiled = CompiledMapPath::compile_reusing_with_sensitivity(
                    path,
                    duration,
                    previous.and_then(|p| p.map_path.as_ref()),
                    planning.schedule.as_ref(),
                )?;
                if path.time_coordinate == AutomationClock::ScoreQuarterNotes {
                    for &time in transport.tempo_discontinuities() {
                        if time < duration && !compiled.has_explicit_zero_jet(time) {
                            return Err(
                                "Map path requires a zero-jet anchor at each hard tempo change"
                                    .into(),
                            );
                        }
                    }
                }
                if project.instrument.is_scale_twist() || project.routing.routes.iter().any(|r| {
                    project_registry::is_map_drive(&r.parameter_id)
                        && !r.bypassed
                        && !authored_is_identically_zero(&r.depth.authored)
                        && (r.depth.bounds.min != 0.0 || r.depth.bounds.max != 0.0)
                }) {
                    for hull in compiled.coordinate_hulls() {
                        project_map_drive::certify_frame_bounds(
                            [hull[0][0], hull[1][0]],
                            [hull[0][1], hull[1][1]],
                        )
                        .map_err(|e| {
                            format!(
                                "marked multiplier chart cannot be certified over the authored Map path: {e}"
                            )
                        })?;
                    }
                }
                Ok::<_, String>(compiled)
            })
            .transpose()?;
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
            execution_routing,
            parameter_plans,
            source_bindings,
            transport,
            authored,
            map_path,
            permeability_schedule: planning.schedule,
            prepared_audio,
            permeability_audio_ids: planning.used_audio,
            missing_permeability_audio: planning.missing_audio,
        })
    }

    pub fn project(&self) -> &Project {
        &self.project
    }

    pub fn transport(&self) -> &CompiledTransport {
        &self.transport
    }

    pub fn map_path(&self) -> Option<&CompiledMapPath> {
        self.map_path.as_ref()
    }

    pub fn sensitivity_schedule(&self) -> Option<&PlanningSensitivitySchedule> {
        self.permeability_schedule.as_ref()
    }

    pub fn missing_planning_audio(&self) -> &[String] {
        &self.missing_permeability_audio
    }

    /// Metric at a node's saved path-clock time, used by intrinsic handle edits.
    pub fn planning_geometry_at(&self, path_time: f64) -> Result<MapGeometry, String> {
        let geometry = self
            .project
            .instrument
            .scale_twist_path
            .as_ref()
            .map(|p| &p.geometry)
            .or_else(|| self.project.instrument.c_path.as_ref().map(|p| &p.geometry))
            .ok_or("project has no intrinsic Map geometry")?;
        match &self.permeability_schedule {
            Some(schedule) => schedule.geometry_at(geometry, path_time),
            None => Ok(geometry.clone()),
        }
    }

    /// Whole-trajectory derivative estimate for the baseline, in song seconds.
    pub(crate) fn maximum_authored_c_speed(&self) -> Result<f64, String> {
        let speed = if let (Some(clock), Some(compiled)) =
            (self.project.instrument.map_clock(), &self.map_path)
        {
            compiled.maximum_coordinate_speed()? * self.transport.maximum_clock_rate(clock)
        } else {
            self.authored["julia.seed_real"]
                .maximum_physical_speed()?
                .hypot(self.authored["julia.seed_imag"].maximum_physical_speed()?)
        };
        if !speed.is_finite() {
            return Err("nonfinite authored c speed bound".into());
        }
        Ok(speed)
    }
    pub(crate) fn compiled_control(&self, id: &str) -> Result<&CompiledAuthored, String> {
        self.authored
            .get(id)
            .ok_or_else(|| format!("unknown compiled control {id}"))
    }

    pub fn authored_c(&self, time: f64) -> Result<[f64; 2], String> {
        if !self.project.contains_time(time) {
            return Err("sample time must be within the project duration".into());
        }
        if let (Some(clock), Some(compiled)) = (self.project.instrument.map_clock(), &self.map_path)
        {
            compiled.evaluate(self.transport.clock_position(clock, time)?)
        } else {
            Ok([
                self.authored["julia.seed_real"].evaluate(time)?,
                self.authored["julia.seed_imag"].evaluate(time)?,
            ])
        }
    }

    /// Show authored curves immediately, without decoding media or inventing
    /// placeholder modulation values. This is also the editor's plotting seam.
    pub fn authored(&self, time: f64) -> Result<BTreeMap<String, f64>, String> {
        if !self.project.contains_time(time) {
            return Err("sample time must be within the project duration".into());
        }
        let mut values = self
            .authored
            .iter()
            .map(|(id, value)| Ok((id.clone(), value.evaluate(time)?)))
            .collect::<Result<BTreeMap<_, _>, String>>()?;
        if self.map_path.is_some() {
            let c = self.authored_c(time)?;
            values.insert("julia.seed_real".into(), c[0]);
            values.insert("julia.seed_imag".into(), c[1]);
            if self.project.instrument.is_scale_twist() {
                let w = project_scale_twist::to_coordinates(c)?;
                values.insert("julia.scale".into(), w[0]);
                values.insert("julia.twist".into(), w[1]);
            }
        }
        Ok(values)
    }

    pub fn evaluate(
        &self,
        time: f64,
        audio_samples: &BTreeMap<String, SignalSample>,
    ) -> Result<ProjectFrame, String> {
        let mut frame = self.evaluate_without_camera(time, audio_samples)?;
        frame.camera_tracking = self
            .project
            .landmark_camera
            .as_ref()
            .map(|camera| {
                camera.evaluate(
                    time,
                    [
                        frame.parameters["julia.seed_real"],
                        frame.parameters["julia.seed_imag"],
                    ],
                    [
                        frame.parameters["camera.center_real"],
                        frame.parameters["camera.center_imag"],
                    ],
                )
            })
            .transpose()?;
        Ok(frame)
    }

    /// Resolve the actual routed parameter and framing independently of
    /// landmark references. Used by the immutable atlas compiler to avoid
    /// camera recursion. Does not imply that a camera frame is valid.
    pub fn evaluate_without_camera(
        &self,
        time: f64,
        audio_samples: &BTreeMap<String, SignalSample>,
    ) -> Result<ProjectFrame, String> {
        if !self.missing_permeability_audio.is_empty() {
            return Err(format!(
                "Prepare audio analysis before playing the sensitivity path: {}",
                self.missing_permeability_audio.join(", ")
            ));
        }
        let mut authored = self.authored(time)?;
        if self.map_path.is_some() {
            authored.insert("julia.scale".into(), 0.0);
            authored.insert(
                if self.project.instrument.is_scale_twist() {
                    "julia.twist"
                } else {
                    "julia.turn"
                }
                .into(),
                0.0,
            );
        }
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
                SourceProvider::AudioRms { .. } | SourceProvider::AudioRhythm { .. } => {
                    let prepared = if self.permeability_audio_ids.contains(&source.id)
                        || (matches!(binding.provider, SourceProvider::AudioRhythm { .. })
                            && self.prepared_audio.contains_key(&source.id))
                    {
                        let expected = self
                            .prepared_audio
                            .get(&source.id)
                            .ok_or("missing prepared sensitivity audio")?
                            .evaluate(time);
                        if let Some(supplied) = audio_samples.get(&source.id) {
                            let numeric = |sample: &SignalSample| match sample {
                                SignalSample::Valid { value } => Some(*value),
                                SignalSample::Silent => Some(0.0),
                                SignalSample::Invalid { .. } => None,
                            };
                            if numeric(supplied) != numeric(&expected) {
                                return Err(format!("audio source {} differs from the prepared trajectory; recompile with its preparation", source.id));
                            }
                        }
                        Some(expected)
                    } else {
                        None
                    };
                    prepared
                        .as_ref()
                        .or_else(|| audio_samples.get(&source.id))
                        .map(|sample| match sample {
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
        let mut source_diagnostics = BTreeMap::new();
        for (id, prepared) in &self.prepared_audio {
            if let Some(diagnostic) = prepared.rhythm_inspection(time)? {
                source_diagnostics.insert(id.clone(), diagnostic);
            }
        }
        let mut parameters = BTreeMap::new();
        let mut parameter_stacks = BTreeMap::new();
        let mut drive_samples = Vec::new();
        for plan in &self.parameter_plans {
            let parameter = &self.execution_routing.parameters[plan.parameter_index];
            let (resolved, mut layers) = match parameter.composition {
                Composition::MultiplyOnePlus => {
                    let projection = self.execution_routing.evaluate_indexed(
                        plan,
                        time,
                        &sources,
                        true,
                        Some(&authored),
                    )?;
                    let layers = projection
                        .routes
                        .into_iter()
                        .filter_map(|r| {
                            Some(StackLayer {
                                route_id: r.route_id,
                                source_id: r.source_id,
                                before: r.stack_before_log?.exp(),
                                after: r.stack_after_log?.exp(),
                            })
                        })
                        .collect::<Vec<_>>();
                    (projection.resolved_physical, layers)
                }
                Composition::Add => {
                    let projection = choreography_additive_routing::evaluate_indexed(
                        &self.execution_routing,
                        plan,
                        time,
                        &sources,
                        Some(&authored),
                    )?;
                    if project_registry::is_map_drive(&parameter.id) {
                        for r in &projection.routes {
                            if let Some(amount) = r.contribution {
                                drive_samples.push(DriveSample {
                                    route_id: r.route_id.clone(),
                                    source_id: r.source_id.clone(),
                                    axis: if parameter.id == "julia.scale" {
                                        DriveAxis::Scale
                                    } else {
                                        DriveAxis::Turn
                                    },
                                    amount,
                                });
                            }
                        }
                    }
                    let layers = projection
                        .routes
                        .into_iter()
                        .filter_map(|r| {
                            Some(StackLayer {
                                route_id: r.route_id,
                                source_id: r.source_id,
                                before: r.stack_before?,
                                after: r.stack_after?,
                            })
                        })
                        .collect::<Vec<_>>();
                    (projection.resolved_physical, layers)
                }
            };
            let value = resolved.ok_or_else(|| {
                format!(
                    "parameter {} has an active missing or invalid source",
                    parameter.id,
                )
            })?;
            if !project_registry::is_map_drive(&parameter.id) {
                layers.sort_by(|a, b| a.route_id.cmp(&b.route_id));
                parameter_stacks.insert(
                    parameter.id.clone(),
                    ParameterStack {
                        authored: authored[&parameter.id],
                        resolved: value,
                        layers,
                    },
                );
                parameters.insert(parameter.id.clone(), value);
            }
        }
        let scale_twist_projection = if self.project.instrument.is_scale_twist() {
            let resolved = project_scale_twist::resolve(self.authored_c(time)?, &drive_samples)?;
            for (axis, id) in ["julia.scale", "julia.twist"].into_iter().enumerate() {
                authored.insert(id.into(), resolved.authored[axis]);
                parameters.insert(id.into(), resolved.resolved[axis]);
                let layers = resolved
                    .contributions
                    .iter()
                    .filter(|r| match r.axis {
                        project_scale_twist::ScaleTwistAxis::Scale => axis == 0,
                        project_scale_twist::ScaleTwistAxis::Twist => axis == 1,
                    })
                    .map(|r| StackLayer {
                        route_id: r.route_id.clone(),
                        source_id: r.source_id.clone(),
                        before: r.lower[axis],
                        after: r.upper[axis],
                    })
                    .collect();
                parameter_stacks.insert(
                    id.into(),
                    ParameterStack {
                        authored: resolved.authored[axis],
                        resolved: resolved.resolved[axis],
                        layers,
                    },
                );
            }
            Some(resolved)
        } else {
            None
        };
        let c_projection = if let Some(resolved) = &scale_twist_projection {
            let projection = resolved.complex_projection();
            parameters.insert("julia.seed_real".into(), projection.resolved[0]);
            parameters.insert("julia.seed_imag".into(), projection.resolved[1]);
            Some(projection)
        } else if self.map_path.is_some() {
            let resolved = project_map_drive::resolve(self.authored_c(time)?, &drive_samples)?;
            parameters.insert("julia.seed_real".into(), resolved.resolved[0]);
            parameters.insert("julia.seed_imag".into(), resolved.resolved[1]);
            authored.remove("julia.scale");
            authored.remove("julia.turn");
            Some(resolved)
        } else {
            None
        };
        Ok(ProjectFrame {
            time_seconds: time,
            musical_position: self.transport.position_at_seconds(time)?,
            parameters,
            authored,
            sources,
            source_diagnostics,
            parameter_stacks,
            c_projection,
            scale_twist_projection,
            camera_tracking: None,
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
