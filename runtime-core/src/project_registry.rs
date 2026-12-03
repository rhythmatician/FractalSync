//! Executable scalar controls for the native Julia instrument and RMS source.
//!
//! Stable IDs, units, editing ranges and scheduling semantics live here rather
//! than in a particular inspector. Supported bounds are validation limits;
//! preferred bounds only choose an initial editor viewport. Neither wraps nor
//! clips an authored value. Rotation and palette phase remain unwrapped.

use std::collections::BTreeSet;

use serde::Serialize;

use crate::choreography_routing::{Authored, Bounds, Composition, Coordinate, Parameter, Unit};

pub const REGISTRY_VERSION: &str = "native-parameters/6";
pub const SHORE_PERMEABILITY: &str = "map.shore_permeability";

/// Sampling a continuous instrument trajectory is distinct from consuming
/// canonical audio samples or publishing a completed causal RMS observation.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationRate {
    RenderTime,
    CanonicalAudioSample,
    AudioObservation,
    Preparation,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AuthoringForm {
    Constant,
    SepticEnvelope,
    SepticHermite,
    Bezier,
    MapPath,
}

#[derive(Clone, Copy, Debug, Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MapComponent {
    Real,
    Imag,
    Scale,
    Twist,
}

impl MapComponent {
    pub fn index(self) -> usize {
        match self {
            Self::Real | Self::Scale => 0,
            Self::Imag | Self::Twist => 1,
        }
    }
}

/// Identifies an actual binding in the canonical Julia shader adapter.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InstrumentBinding {
    CameraZoom,
    Brightness,
    CameraCenterReal,
    CameraCenterImag,
    CameraRotation,
    JuliaSeedReal,
    JuliaSeedImag,
    PalettePhase,
    Saturation,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AudioRmsSetting {
    LowHz,
    HighHz,
    NormalizationGain,
    RmsWindowSeconds,
}

impl AudioRmsSetting {
    pub fn key(self) -> &'static str {
        match self {
            Self::LowHz => "low_hz",
            Self::HighHz => "high_hz",
            Self::NormalizationGain => "normalization_gain",
            Self::RmsWindowSeconds => "rms_window_seconds",
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ParameterTarget {
    /// A compiled trajectory-planning input, rather than a shader uniform.
    MapGeometry,
    Instrument {
        binding: InstrumentBinding,
    },
    AudioRms {
        setting: AudioRmsSetting,
    },
    MapProjection {
        component: MapComponent,
    },
    MapDrive {
        axis: crate::project_map_drive::DriveAxis,
    },
}

/// Descriptors are runtime capability metadata, not user-overridable schema.
/// Every descriptor here represents one real scalar input. Static settings are
/// listed alongside eligible controls, without manufacturing automation lanes.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ParameterDescriptor {
    pub id: String,
    pub owner: String,
    pub label: String,
    pub unit: Unit,
    pub composition: Composition,
    pub edit_coordinate: Coordinate,
    pub bounds: Bounds,
    pub preferred_bounds: Bounds,
    pub default: f64,
    pub automation_eligible: bool,
    pub modulation_eligible: bool,
    pub route_depth_unit: Option<Unit>,
    pub preferred_depth_bounds: Option<Bounds>,
    pub authoring_forms: Vec<AuthoringForm>,
    pub rate: EvaluationRate,
    pub target: ParameterTarget,
    pub description: &'static str,
}

impl ParameterDescriptor {
    pub fn parameter(&self) -> Parameter {
        Parameter {
            id: self.id.clone(),
            owner: self.owner.clone(),
            label: self.label.clone(),
            timeline_parameter: Some(self.id.clone()),
            authored_editable: None,
            unit: self.unit,
            composition: self.composition,
            edit_coordinate: self.edit_coordinate,
            bounds: self.bounds.clone(),
            automation_eligible: self.automation_eligible,
            modulation_eligible: self.modulation_eligible,
            authored: Authored::Constant {
                value: self.default,
            },
        }
    }
}

fn bounds(min: f64, max: f64) -> Bounds {
    Bounds { min, max }
}

fn continuous_forms() -> Vec<AuthoringForm> {
    vec![
        AuthoringForm::Constant,
        AuthoringForm::SepticEnvelope,
        AuthoringForm::SepticHermite,
        AuthoringForm::Bezier,
    ]
}

#[allow(clippy::too_many_arguments)]
fn instrument(
    id: &str,
    owner: &str,
    label: &str,
    unit: Unit,
    supported: Bounds,
    preferred: Bounds,
    default: f64,
    binding: InstrumentBinding,
    description: &'static str,
) -> ParameterDescriptor {
    ParameterDescriptor {
        id: id.into(),
        owner: owner.into(),
        label: label.into(),
        unit,
        composition: Composition::Add,
        edit_coordinate: Coordinate::Linear,
        bounds: supported,
        preferred_bounds: preferred,
        default,
        automation_eligible: true,
        modulation_eligible: true,
        route_depth_unit: Some(unit),
        preferred_depth_bounds: Some(bounds(-1.0, 1.0)),
        authoring_forms: continuous_forms(),
        rate: EvaluationRate::RenderTime,
        target: ParameterTarget::Instrument { binding },
        description,
    }
}

/// The first two entries preserve the v1 construction order. Supplying a seed
/// only changes constructor defaults; all live values belong to parameter
/// lanes. V1 migration can therefore retain a saved seed without two owners.
pub fn instrument_descriptors(seed: [f64; 2]) -> Vec<ParameterDescriptor> {
    use InstrumentBinding as Binding;

    let mut zoom = instrument(
        "camera.zoom",
        "camera",
        "Camera zoom",
        Unit::ZoomFactor,
        bounds(0.05, 64.0),
        bounds(0.25, 8.0),
        1.35,
        Binding::CameraZoom,
        "Positive magnification; incoming routes multiply independent one-plus contributions.",
    );
    zoom.composition = Composition::MultiplyOnePlus;
    zoom.edit_coordinate = Coordinate::NaturalLog;
    zoom.route_depth_unit = Some(Unit::Unitless);
    zoom.preferred_depth_bounds = Some(bounds(-0.9, 1.0));
    let mut brightness = instrument(
        "color.brightness",
        "color",
        "Brightness",
        Unit::Brightness,
        bounds(0.0, 1.0),
        bounds(0.0, 1.0),
        0.4,
        Binding::Brightness,
        "Shared intensity input to both lights in the native Julia preset.",
    );
    // The historical normalized brightness contract stores unitless depths.
    brightness.route_depth_unit = Some(Unit::Unitless);
    let mut descriptors = vec![
        zoom,
        brightness,
        instrument(
            "camera.center_real", "camera", "Camera center: real", Unit::ComplexCoordinate,
            bounds(-64.0, 64.0), bounds(-2.7, 2.7), 0.0, Binding::CameraCenterReal,
            "Real component of the camera center in the rendered Julia z-plane.",
        ),
        instrument(
            "camera.center_imag", "camera", "Camera center: imaginary", Unit::ComplexCoordinate,
            bounds(-64.0, 64.0), bounds(-2.7, 2.7), 0.0, Binding::CameraCenterImag,
            "Imaginary component of the camera center in the rendered Julia z-plane.",
        ),
        instrument(
            "camera.rotation", "camera", "Camera rotation", Unit::Radians,
            bounds(-4096.0 * std::f64::consts::PI, 4096.0 * std::f64::consts::PI),
            bounds(-std::f64::consts::TAU, std::f64::consts::TAU),
            0.0, Binding::CameraRotation,
            "Unwrapped radians; multiple turns are preserved rather than taking a shortest arc.",
        ),
        instrument(
            "julia.seed_real", "julia", "Julia seed: real", Unit::ComplexCoordinate,
            bounds(-1.0e6, 1.0e6), bounds(-2.0, 2.0), seed[0], Binding::JuliaSeedReal,
            "Real component of c, selecting the Julia set independently of camera position.",
        ),
        instrument(
            "julia.seed_imag", "julia", "Julia seed: imaginary", Unit::ComplexCoordinate,
            bounds(-1.0e6, 1.0e6), bounds(-2.0, 2.0), seed[1], Binding::JuliaSeedImag,
            "Imaginary component of c, selecting the Julia set independently of camera position.",
        ),
        instrument(
            "color.palette_phase", "color", "Palette phase offset", Unit::Turns,
            bounds(-2048.0, 2048.0), bounds(-1.0, 1.0), 0.0, Binding::PalettePhase,
            "Unwrapped palette offset in turns; the canonical shader retains its time-driven palette drift.",
        ),
        instrument(
            "color.saturation", "color", "Saturation", Unit::NormalizedScalar,
            bounds(0.0, 1.0), bounds(0.0, 1.0), 1.0, Binding::Saturation,
            "Linear mix between the shader's neutral gray and its existing color palette.",
        ),
    ];
    for descriptor in &mut descriptors {
        if descriptor.unit == Unit::Radians {
            descriptor.preferred_depth_bounds =
                Some(bounds(-std::f64::consts::TAU, std::f64::consts::TAU));
        }
    }
    descriptors
}

pub fn instrument_parameters(seed: [f64; 2]) -> Vec<Parameter> {
    let mut parameters: Vec<_> = instrument_descriptors(seed)
        .iter()
        .map(ParameterDescriptor::parameter)
        .collect();
    // These are optional presentation aliases, preserved for v1 clients.
    parameters[0].timeline_parameter = Some("zoom".into());
    parameters[1].timeline_parameter = Some("brightness".into());
    parameters
}

pub fn is_seed_projection(id: &str) -> bool {
    matches!(id, "julia.seed_real" | "julia.seed_imag")
}

pub fn is_map_drive(id: &str) -> bool {
    matches!(id, "julia.scale" | "julia.turn" | "julia.twist")
}

/// Native surface authoring has one complex path. The two visible lanes are
/// projections of that path, and drive ports have no persistent authored value.
pub fn surface_instrument_parameters() -> Vec<Parameter> {
    instrument_parameters([-0.745, 0.186])
        .into_iter()
        .filter(|p| !is_seed_projection(&p.id))
        .collect()
}

/// Positive quartic regularization floor. A larger floor caps the modeled
/// sensitivity more strongly, allowing the path to traverse sensitive regions.
/// This is the actual epsilon, edited logarithmically; no UI-only remapping.
pub fn shore_permeability_descriptor() -> ParameterDescriptor {
    ParameterDescriptor {
        id: SHORE_PERMEABILITY.into(), owner: "map".into(),
        label: "Shore permeability".into(), unit: Unit::Unitless,
        composition: Composition::MultiplyOnePlus,
        edit_coordinate: Coordinate::NaturalLog,
        bounds: bounds(0.001, 100.0), preferred_bounds: bounds(0.05, 5.0),
        default: 0.5, automation_eligible: true, modulation_eligible: true,
        route_depth_unit: Some(Unit::Unitless),
        preferred_depth_bounds: Some(bounds(-0.9, 4.0)),
        authoring_forms: continuous_forms(), rate: EvaluationRate::Preparation,
        target: ParameterTarget::MapGeometry,
        description: "Positive sensitivity floor ε. Higher permeability lowers the maximum modeled sensitivity (1/ε). The shared Scale/Twist spline uses the authored and routed floor throughout each span; musical node times remain fixed. Editing recompiles the future performance before playback.",
    }
}

pub fn sensitivity_instrument_parameters() -> Vec<Parameter> {
    let mut parameters = surface_instrument_parameters();
    parameters.push(shore_permeability_descriptor().parameter());
    parameters
}

pub fn map_drive_descriptors() -> Vec<ParameterDescriptor> {
    use crate::project_map_drive::DriveAxis;
    [("julia.scale", "Scale", DriveAxis::Scale), ("julia.turn", "Turn", DriveAxis::Turn)]
        .into_iter().map(|(id,label,axis)| ParameterDescriptor {
            id: id.into(), owner: "julia".into(), label: label.into(),
            unit: Unit::ComplexCoordinate, composition: Composition::Add,
            edit_coordinate: Coordinate::Linear, bounds: bounds(-1.0e6,1.0e6),
            preferred_bounds: bounds(-0.1,0.1), default: 0.0,
            automation_eligible: false, modulation_eligible: true,
            route_depth_unit: Some(Unit::ComplexCoordinate),
            preferred_depth_bounds: Some(bounds(-0.1,0.1)), authoring_forms: Vec::new(),
            rate: EvaluationRate::RenderTime, target: ParameterTarget::MapDrive { axis },
            description: "Signal-only local Julia effect direction, evaluated at the authored Map position. Signed route depth is in complex-coordinate units; automate the route depth to shape its influence.",
        }).collect()
}

/// Native v5 projects expose two projections of the same intrinsic path.
/// Values are inverse-return natural-log scale and a continuous radian twist.
/// Bounds describe the editor's supported numerical range; the coupled chart
/// domain is checked by the path compiler and final modulation evaluator.
pub fn scale_twist_descriptors() -> Vec<ParameterDescriptor> {
    let initial = crate::project_scale_twist::to_coordinates([-0.745, 0.186])
        .expect("the native default pose belongs to the marked repelling chart");
    [
        ("julia.scale", "Scale", Unit::Unitless, MapComponent::Scale, bounds(-2.0, 0.0), initial[0]),
        ("julia.twist", "Twist", Unit::Radians, MapComponent::Twist, bounds(-std::f64::consts::TAU, 0.0), initial[1]),
    ].into_iter().map(|(id, label, unit, component, preferred, default)| ParameterDescriptor {
        id: id.into(), owner: "julia".into(), label: label.into(), unit,
        composition: Composition::Add, edit_coordinate: Coordinate::Linear,
        bounds: if component == MapComponent::Scale { bounds(-1.0e6, 0.0) } else { bounds(-std::f64::consts::TAU, 0.0) },
        preferred_bounds: preferred, default,
        automation_eligible: true, modulation_eligible: true,
        route_depth_unit: Some(unit), preferred_depth_bounds: Some(bounds(-0.1, 0.1)),
        authoring_forms: vec![AuthoringForm::Constant, AuthoringForm::MapPath],
        rate: EvaluationRate::RenderTime, target: ParameterTarget::MapProjection { component },
        description: "Projection of one intrinsic Map Surface path in the marked multiplier chart. Scale is negative log multiplier magnitude; Twist is continuous radians in (-2π,0). Signal depths add in these coordinates before conversion to c.",
    }).collect()
}

pub fn scale_twist_instrument_descriptors() -> Vec<ParameterDescriptor> {
    let mut descriptors: Vec<_> = instrument_descriptors([-0.745, 0.186])
        .into_iter()
        .filter(|d| !is_seed_projection(&d.id))
        .collect();
    descriptors.extend(scale_twist_descriptors());
    descriptors
}

/// Routing executes offsets with neutral zero adapters. Their values are not
/// authoring state: the actual baseline belongs only to scale_twist_path.
pub fn scale_twist_drive_parameters() -> Vec<Parameter> {
    scale_twist_descriptors()
        .into_iter()
        .map(|descriptor| {
            let mut parameter = descriptor.parameter();
            parameter.authored = Authored::Constant { value: 0.0 };
            // These are signed offsets, not the domain of the authored position.
            parameter.bounds = bounds(-1.0e6, 1.0e6);
            parameter.automation_eligible = false;
            parameter
        })
        .collect()
}

pub fn project_instrument_descriptors(surface: bool) -> Vec<ParameterDescriptor> {
    let mut descriptors = instrument_descriptors([-0.745, 0.186]);
    if surface {
        for d in &mut descriptors {
            if is_seed_projection(&d.id) {
                d.label = if d.id == "julia.seed_real" {
                    "c · Real"
                } else {
                    "c · Imaginary"
                }
                .into();
                d.target = ParameterTarget::MapProjection {
                    component: if d.id == "julia.seed_real" {
                        MapComponent::Real
                    } else {
                        MapComponent::Imag
                    },
                };
                d.modulation_eligible = false;
                d.route_depth_unit = None;
                d.preferred_depth_bounds = None;
                d.authoring_forms = vec![AuthoringForm::Constant, AuthoringForm::MapPath];
                d.description = "Coordinate projection of the single Map Surface path. Both timeline lanes edit the same complex node; signals enter through Scale and Turn.";
            }
        }
        descriptors.extend(map_drive_descriptors());
    }
    descriptors
}

pub fn validate_surface_parameters(parameters: &[Parameter]) -> Result<(), String> {
    if parameters
        .iter()
        .any(|p| is_seed_projection(&p.id) || is_map_drive(&p.id))
    {
        return Err(
            "Map projections and Scale/Turn ports must not store independent scalar automation"
                .into(),
        );
    }
    let mut compatibility: Vec<_> = parameters
        .iter()
        .filter(|p| p.id != SHORE_PERMEABILITY)
        .cloned()
        .collect();
    let permeability: Vec<_> = parameters
        .iter()
        .filter(|p| p.id == SHORE_PERMEABILITY)
        .collect();
    if permeability.len() > 1 {
        return Err("duplicate Shore permeability control".into());
    }
    if let Some(parameter) = permeability.first() {
        validate_descriptor(parameter, &shore_permeability_descriptor())?;
    }
    compatibility.extend(
        instrument_parameters([-0.745, 0.186])
            .into_iter()
            .filter(|p| is_seed_projection(&p.id)),
    );
    validate_parameters(&compatibility)
}

/// Match capability semantics while allowing user labels, narrower bounds and
/// disabled automation/modulation. Authored values are validated separately by
/// the shared project compiler, including any spline extrema between keys.
pub fn validate_parameters(parameters: &[Parameter]) -> Result<(), String> {
    let registry = instrument_descriptors([-0.745, 0.186]);
    let mut ids = BTreeSet::new();
    for parameter in parameters {
        let expected = registry
            .iter()
            .find(|entry| entry.id == parameter.id)
            .ok_or_else(|| format!("unsupported native instrument parameter: {}", parameter.id))?;
        if !ids.insert(parameter.id.as_str()) {
            return Err(format!(
                "duplicate native instrument parameter: {}",
                parameter.id
            ));
        }
        validate_descriptor(parameter, expected)?;
    }
    for expected in &registry {
        if !ids.contains(expected.id.as_str()) {
            return Err(format!(
                "native instrument requires parameter {}",
                expected.id
            ));
        }
    }
    Ok(())
}

fn validate_descriptor(
    parameter: &Parameter,
    expected: &ParameterDescriptor,
) -> Result<(), String> {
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
    if !parameter.bounds.min.is_finite()
        || !parameter.bounds.max.is_finite()
        || parameter.bounds.min > parameter.bounds.max
        || parameter.bounds.min < expected.bounds.min
        || parameter.bounds.max > expected.bounds.max
    {
        return Err(format!(
            "native instrument bounds for {} must stay within [{}, {}]",
            parameter.id, expected.bounds.min, expected.bounds.max,
        ));
    }
    Ok(())
}

pub fn dsp_parameter_id(source_id: &str, setting: AudioRmsSetting) -> String {
    format!("{source_id}.dsp.{}", setting.key())
}

/// RMS recipe settings belong to their source, so changes affect all consuming
/// routes. Modulation is deliberately unavailable: this source recipe does not
/// define processor-to-processor connections, stateful cycles or feedback.
pub fn audio_rms_descriptors(source_id: &str) -> Vec<ParameterDescriptor> {
    let entries = [
        (AudioRmsSetting::LowHz, "Low crossover", Unit::Hertz,
         bounds(28.0_f64.next_up(), 5700.0_f64.next_down()), bounds(40.0, 600.0), 180.0,
         Coordinate::NaturalLog, EvaluationRate::CanonicalAudioSample, true,
         "Acoustic cutoff target, evaluated each canonical sample; the existing 50 ms log-frequency smoother controls coefficient updates."),
        (AudioRmsSetting::HighHz, "High crossover", Unit::Hertz,
         bounds(28.0_f64.next_up(), 5700.0_f64.next_down()), bounds(800.0, 5000.0), 1600.0,
         Coordinate::NaturalLog, EvaluationRate::CanonicalAudioSample, true,
         "Acoustic cutoff target; certified low-cutoff bounds must remain strictly below high-cutoff bounds."),
        (AudioRmsSetting::NormalizationGain, "Calibration gain", Unit::LinearGain,
         bounds(0.0, f64::MAX), bounds(0.0, 20.0), 1.0,
         Coordinate::Linear, EvaluationRate::AudioObservation, true,
         "Stored gain applied to each completed causal RMS observation before smooth bounded normalization and reconstruction."),
        (AudioRmsSetting::RmsWindowSeconds, "RMS window", Unit::Seconds,
         bounds(0.001, 1.0), bounds(0.005, 0.2), 0.045,
         Coordinate::Linear, EvaluationRate::Preparation, false,
         "Static causal window length; changing it rebuilds preparation from zero state rather than resizing a running window."),
    ];
    entries
        .into_iter()
        .map(
            |(
                setting,
                label,
                unit,
                supported,
                preferred,
                default,
                coordinate,
                rate,
                eligible,
                description,
            )| {
                ParameterDescriptor {
                    id: dsp_parameter_id(source_id, setting),
                    owner: source_id.into(),
                    label: label.into(),
                    unit,
                    composition: Composition::Add,
                    edit_coordinate: coordinate,
                    bounds: supported,
                    preferred_bounds: preferred,
                    default,
                    automation_eligible: eligible,
                    modulation_eligible: false,
                    route_depth_unit: None,
                    preferred_depth_bounds: None,
                    authoring_forms: if eligible {
                        continuous_forms()
                    } else {
                        vec![AuthoringForm::Constant]
                    },
                    rate,
                    target: ParameterTarget::AudioRms { setting },
                    description,
                }
            },
        )
        .collect()
}
