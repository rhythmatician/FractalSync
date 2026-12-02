//! Native, authored FractalSync documents, independent of rehearsal evidence.
//!
//! The persistent graph is the existing typed routing contract. Compilation
//! validates and indexes that graph once; preview and export then execute the
//! same Rust evaluators. Media preparation and filesystem IO belong to hosts.
//! Native v1 supports constant values and C³ septic envelopes in physical
//! coordinates. It does not reinterpret historical interpolation or imports.
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::choreography_additive_routing;
use crate::choreography_routing::{
    self as routing, Authored, Bounds, Clock, Composition, Coordinate, Document, Interpolation,
    Parameter, Port, Provenance, Semantic, SignalSample, Unit,
};

pub const FORMAT: &str = "fractalsync";
pub const VERSION: u32 = 1;
pub const ENGINE_VERSION: &str = "fractalsync-project/1";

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
    pub julia_seed: [f64; 2],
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
    },
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Band {
    Low,
    Mid,
    High,
}

/// The renderer binding registry for native v1. Construction and validation
/// share these descriptors so accepted documents cannot silently target an
/// unavailable control. Authored values and display/edit policy remain editable.
fn instrument_parameters() -> Vec<Parameter> {
    vec![
        Parameter {
            id: "camera.zoom".into(),
            owner: "camera".into(),
            label: "Camera zoom".into(),
            timeline_parameter: Some("zoom".into()),
            authored_editable: None,
            unit: Unit::ZoomFactor,
            composition: Composition::MultiplyOnePlus,
            edit_coordinate: Coordinate::NaturalLog,
            bounds: Bounds {
                min: 0.05,
                max: 64.0,
            },
            automation_eligible: true,
            modulation_eligible: true,
            authored: Authored::Constant { value: 1.35 },
        },
        Parameter {
            id: "color.brightness".into(),
            owner: "color".into(),
            label: "Brightness".into(),
            timeline_parameter: Some("brightness".into()),
            authored_editable: None,
            unit: Unit::Brightness,
            composition: Composition::Add,
            edit_coordinate: Coordinate::Linear,
            bounds: Bounds { min: 0.0, max: 1.0 },
            automation_eligible: true,
            modulation_eligible: true,
            authored: Authored::Constant { value: 0.4 },
        },
    ]
}

fn validate_instrument_parameters(parameters: &[Parameter]) -> Result<(), String> {
    let registry = instrument_parameters();
    for parameter in parameters {
        let Some(expected) = registry.iter().find(|entry| entry.id == parameter.id) else {
            return Err(format!(
                "unsupported native v1 instrument parameter: {}",
                parameter.id
            ));
        };
        if parameter.owner != expected.owner
            || parameter.unit != expected.unit
            || parameter.composition != expected.composition
            || parameter.edit_coordinate != expected.edit_coordinate
        {
            return Err(format!(
                "native instrument descriptor does not match {}",
                parameter.id
            ));
        }
        if parameter.bounds.min < expected.bounds.min || parameter.bounds.max > expected.bounds.max
        {
            return Err(format!(
                "native instrument bounds for {} must stay within [{}, {}]",
                parameter.id, expected.bounds.min, expected.bounds.max
            ));
        }
    }
    for expected in &registry {
        if !parameters
            .iter()
            .any(|parameter| parameter.id == expected.id)
        {
            return Err(format!(
                "native v1 instrument requires parameter {}",
                expected.id
            ));
        }
    }
    Ok(())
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
                version: 1,
                evidence_scope: None,
                parameters: instrument_parameters(),
                sources: Vec::new(),
                routes: Vec::new(),
            },
            source_bindings: Vec::new(),
            assets: Vec::new(),
            markers: Vec::new(),
            workspace: empty_workspace(),
            instrument: Instrument {
                julia_seed: [-0.745, 0.186],
            },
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
        if self.instrument.julia_seed.iter().any(|v| !v.is_finite()) {
            return Err("Julia seed must be finite".into());
        }
        if self.routing.evidence_scope.is_some() {
            return Err("native projects do not support recorded evidence scopes; retain the legacy document".into());
        }
        self.routing.validate()?;
        validate_instrument_parameters(&self.routing.parameters)?;

        let mut ids = BTreeSet::new();
        for parameter in &self.routing.parameters {
            register_id(&mut ids, &parameter.id)?;
        }
        for source in &self.routing.sources {
            register_id(&mut ids, &source.id)?;
            if matches!(source.provenance, Provenance::RecordedStudio { .. }) {
                return Err(format!(
                    "source {} uses recorded studio evidence, unsupported in native v1",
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
            validate_native_authored(
                &parameter.authored,
                &parameter.bounds,
                self.duration_seconds,
                &mut ids,
            )
            .map_err(|e| format!("parameter {}: {e}", parameter.id))?;
        }
        for route in &self.routing.routes {
            validate_native_authored(
                &route.depth.authored,
                &route.depth.bounds,
                self.duration_seconds,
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
                    validate_native_authored(
                        value,
                        &Bounds { min: 0.0, max: 1.0 },
                        self.duration_seconds,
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
                }
            }
        }
        if bound != sources {
            return Err("every native source requires exactly one provider binding".into());
        }
        Ok(())
    }

    fn contains_time(&self, time: f64) -> bool {
        time.is_finite() && time >= 0.0 && time <= self.duration_seconds
    }

    pub fn to_json(&self) -> Result<String, String> {
        self.validate()?;
        serde_json::to_string_pretty(self).map_err(|e| format!("cannot serialize project: {e}"))
    }
}

pub fn parse_json(json: &str) -> Result<Project, String> {
    let project: Project =
        serde_json::from_str(json).map_err(|e| format!("invalid project JSON: {e}"))?;
    project.validate()?;
    Ok(project)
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

fn validate_native_authored(
    authored: &Authored,
    bounds: &Bounds,
    duration: f64,
    ids: &mut BTreeSet<String>,
) -> Result<(), String> {
    match authored {
        Authored::Constant { .. } => (),
        Authored::Envelope { interpolation: Interpolation::Septic, keys, .. } => {
            for key in keys {
                register_id(ids, &key.id)?;
                if key.time > duration {
                    return Err("envelope key is beyond the project duration".into());
                }
            }
            if keys.windows(2).any(|pair| !(pair[1].value - pair[0].value).is_finite()) {
                return Err("envelope value span exceeds finite interpolation arithmetic".into());
            }
        }
        _ => return Err("native v1 supports constants and septic envelopes only; legacy interpolation is not converted".into()),
    }
    routing::validate_authored(authored, bounds)
}

fn native_authored_value(value: &Authored, bounds: &Bounds, time: f64) -> Result<f64, String> {
    let result = routing::evaluate_authored(value, time);
    // A septic blend of bounded endpoints is bounded in exact arithmetic.
    // Horner evaluation near the upper endpoint can overshoot by a few ulps.
    // Remove only that numerical residue, without changing legacy evaluators
    // or introducing a saturation stage into the mathematical trajectory.
    let tolerance = 1e-12 * bounds.min.abs().max(bounds.max.abs()).max(1.0);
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
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ProjectFrame {
    pub time_seconds: f64,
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
        })
    }

    pub fn project(&self) -> &Project {
        &self.project
    }

    /// Show authored curves immediately, without decoding media or inventing
    /// placeholder modulation values. This is also the editor's plotting seam.
    pub fn authored(&self, time: f64) -> Result<BTreeMap<String, f64>, String> {
        if !self.project.contains_time(time) {
            return Err("sample time must be within the project duration".into());
        }
        let mut values = BTreeMap::new();
        for parameter in &self.project.routing.parameters {
            values.insert(
                parameter.id.clone(),
                native_authored_value(&parameter.authored, &parameter.bounds, time)?,
            );
        }
        for route in &self.project.routing.routes {
            values.insert(
                route.depth.parameter_id.clone(),
                native_authored_value(&route.depth.authored, &route.depth.bounds, time)?,
            );
        }
        for &index in &self.source_bindings {
            let binding = &self.project.source_bindings[index];
            if let SourceProvider::Authored { value } = &binding.provider {
                values.insert(
                    binding.source_id.clone(),
                    native_authored_value(value, &Bounds { min: 0.0, max: 1.0 }, time)?,
                );
            }
        }
        if values.values().any(|value| !value.is_finite()) {
            return Err("nonfinite authored project value".into());
        }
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
