//! Authored paths on the Map Surface, with one authoritative complex node list.
//!
//! Version 1 spans solve the geodesic boundary-value problem for the Map metric G.
//! The numerical solution is compiled to C³ Hermite dense output, then traversed
//! with a septic timing function whose first three derivatives vanish at each
//! authored anchor. Re(c) and Im(c) are projections of this single path. They
//! are not independently authored scalar splines.
//!
//! Version 2 delegates to `project_map_spline`: degree-seven Riemannian
//! polynomials interpolate freely authored covariant velocity, acceleration and
//! jerk. Version 1 keeps its original stationary-anchor evaluator exactly;
//! conversion is explicit. Version 3 delegates to `project_map_bezier` for
//! actual control points with automatically reconciled shared endpoint jets.
//! Its versioned intrinsic control-polygon construction has a flat cubic
//! limit; it does not claim exact geodesic de Casteljau. No version claims a global shortest-path or
//! minimum-snap solution. Shooting may fail outside a normal neighborhood.
//! Failure leaves the prior project intact; it never substitutes a straight
//! segment. RK4 step doubling supplies an error estimate, not a formal error
//! bound. The persisted raster-bridge policy permits explicitly reported
//! resolution-limited geometry, but never a singular/outside/failed sample.
//!
//! Dense-output polynomial seams and authored anchor joins are structurally
//! C³ in complex coordinates. The interpretation as a smooth intrinsic path is
//! conditional on the provider's smoothness and validity. The current raster
//! bridge is an approximation; neither the integration check nor its sampled
//! validity diagnostics certifies a globally smooth true Mandelbrot distance.

use crate::choreography_routing::Bounds;
use crate::geometry_provider::{
    GeometryJet, GeometryValidity, AUTHORING_GEOMETRY_PROVIDER_VERSION, GEOMETRY_PROVIDER_VERSION,
};
use crate::manifold_geometry::{self as manifold, ManifoldConfig};
use crate::project_spline::{
    CompiledSpline, EndpointContinuation, JetNode, Spline, SplineCoordinate,
};
use crate::project_transport::AutomationClock;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub const VERSION: &str = "map-path/1";
pub const VERSION_V2: &str = "map-path/2";
pub const VERSION_V3: &str = "map-path/3";
pub const SOLVER_VERSION: &str = "map-geodesic-rk4-c3/1";
const INITIAL_STEPS: usize = 32;
const MAX_STEPS: usize = 1024;
const MAX_SHOOTING_ITERATIONS: usize = 16;
const MAX_NODES: usize = 4096;
const ABSOLUTE_TOLERANCE: f64 = 2e-8;
const RELATIVE_TOLERANCE: f64 = 2e-5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GeometryQuality {
    /// Permit Regular and resolution-limited Unresolved samples from the
    /// explicitly named raster bridge. The latter remain visible in diagnostics.
    RasterBridge,
    /// Every queried sample must be classified Regular by the provider.
    RegularOnly,
}

/// Explicit versioned authoring-only metric selection. The legacy raster
/// remains a project dependency, not a source of sensitivity derivatives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanningSensitivityPolicy {
    OperationalContinuation,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanningSensitivityMetric {
    pub provider_version: String,
    pub epsilon: f64,
    pub policy: PlanningSensitivityPolicy,
}

/// Exact authored positive-floor evaluator in the Map path's saved clock.
/// The second component is d epsilon / d clock. The caller supplies an identity
/// covering the complete authored control, routing, audio and clock dependency
/// set. No sampled approximation is introduced by the intrinsic planner.
///
/// The evaluator must be deterministic and continuously differentiable. Native
/// project controls provide the stronger C³ reconstruction. Time-varying
/// geometry uses the family of spatial Levi-Civita connections Gamma(c,t);
/// there is no added force or variational-mechanics model.
#[derive(Clone)]
pub struct PlanningSensitivitySchedule {
    identity: String,
    evaluator: Arc<dyn Fn(f64) -> Result<[f64; 2], String> + Send + Sync>,
    breakpoints: Arc<[f64]>,
}

impl std::fmt::Debug for PlanningSensitivitySchedule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlanningSensitivitySchedule")
            .field("identity", &self.identity)
            .finish_non_exhaustive()
    }
}

impl PlanningSensitivitySchedule {
    pub fn new(
        identity: String,
        evaluator: Arc<dyn Fn(f64) -> Result<[f64; 2], String> + Send + Sync>,
    ) -> Result<Self, String> {
        if identity.trim().is_empty() {
            return Err("sensitivity schedule requires a dependency identity".into());
        }
        Ok(Self {
            identity,
            evaluator,
            breakpoints: Arc::from([]),
        })
    }

    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Exact reconstruction/clock joins. Integration splits at these clocks
    /// so a short authored event cannot fall between every numerical stage.
    pub fn with_breakpoints(mut self, mut times: Vec<f64>) -> Result<Self, String> {
        if times.iter().any(|time| !time.is_finite()) {
            return Err("sensitivity breakpoints must be finite".into());
        }
        times.sort_by(f64::total_cmp);
        times.dedup();
        self.breakpoints = times.into();
        Ok(self)
    }

    pub fn breakpoints(&self) -> &[f64] {
        &self.breakpoints
    }

    pub fn sample(&self, time: f64) -> Result<[f64; 2], String> {
        if !time.is_finite() {
            return Err("sensitivity schedule clock must be finite".into());
        }
        let jet = (self.evaluator)(time)?;
        if jet.iter().any(|v| !v.is_finite()) || jet[0] <= 0.0 {
            return Err(
                "sensitivity schedule requires a positive finite floor and finite derivative"
                    .into(),
            );
        }
        Ok(jet)
    }

    pub(crate) fn same_identity(a: Option<&Self>, b: Option<&Self>) -> bool {
        a.map(|s| (s.identity(), s.breakpoints())) == b.map(|s| (s.identity(), s.breakpoints()))
    }

    /// Instantaneous metric used to interpret an authored node's controls.
    pub fn geometry_at(&self, geometry: &MapGeometry, time: f64) -> Result<MapGeometry, String> {
        let mut result = geometry.clone();
        let metric = result
            .sensitivity_metric
            .as_mut()
            .ok_or("sensitivity schedule requires sensitivity geometry")?;
        metric.epsilon = self.sample(time)?[0];
        Ok(result)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MapGeometry {
    pub provider_version: String,
    pub raster_sha256: String,
    pub d_ref: f64,
    pub epsilon: f64,
    pub lambda_sq: f64,
    pub quality: GeometryQuality,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sensitivity_metric: Option<PlanningSensitivityMetric>,
}

impl Default for MapGeometry {
    fn default() -> Self {
        let config = ManifoldConfig::default();
        Self {
            provider_version: GEOMETRY_PROVIDER_VERSION.into(),
            raster_sha256: crate::distance_field::builtin_distance_field_identity(),
            d_ref: config.d_ref,
            epsilon: config.epsilon,
            lambda_sq: config.lambda_sq,
            quality: GeometryQuality::RasterBridge,
            sensitivity_metric: None,
        }
    }
}

impl MapGeometry {
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.provider_version != GEOMETRY_PROVIDER_VERSION
            && self.provider_version != AUTHORING_GEOMETRY_PROVIDER_VERSION
        {
            return Err(format!(
                "unsupported Map geometry provider {}",
                self.provider_version
            ));
        }
        if self.raster_sha256.len() != 64
            || !self
                .raster_sha256
                .bytes()
                .all(|x| x.is_ascii_digit() || (b'a'..=b'f').contains(&x))
        {
            return Err("Map raster_sha256 must be a lowercase SHA-256 content identity".into());
        }
        if !self.d_ref.is_finite()
            || self.d_ref <= 0.0
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.0
            || !self.lambda_sq.is_finite()
            || self.lambda_sq < 0.0
        {
            return Err("Map geometry requires positive finite d_ref/epsilon and nonnegative finite lambda_sq".into());
        }
        if let Some(metric) = &self.sensitivity_metric {
            if !metric.epsilon.is_finite() || metric.epsilon <= 0.0 {
                return Err("sensitivity planning requires a positive finite fixed floor".into());
            }
            #[cfg(not(feature = "experimental-sensitivity-atlas"))]
            return Err(
                "sensitivity planning requires the experimental-sensitivity-atlas build feature"
                    .into(),
            );
            #[cfg(feature = "experimental-sensitivity-atlas")]
            if metric.provider_version != crate::geometry_provider::QUARTIC_METRIC_PROVIDER_VERSION
            {
                return Err("unsupported sensitivity planning metric provider".into());
            }
        }
        Ok(())
    }

    pub(crate) fn planning_provider_version(&self) -> &str {
        self.sensitivity_metric
            .as_ref()
            .map_or(self.provider_version.as_str(), |metric| {
                metric.provider_version.as_str()
            })
    }

    #[cfg(feature = "experimental-sensitivity-atlas")]
    fn sensitivity_sample_at_floor(
        &self,
        point: [f64; 2],
        epsilon: f64,
    ) -> Result<crate::geometry_provider::SensitivityMetricSample, String> {
        use crate::geometry_provider::{query_quartic_sensitivity_metric, SensitivityMetricPolicy};
        let metric = self
            .sensitivity_metric
            .as_ref()
            .ok_or("sensitivity metric not selected")?;
        if point.iter().any(|v| !v.is_finite()) || point[0] >= 0.0 {
            return Err("sensitivity planning requires a finite point with Re(c) < 0".into());
        }
        let policy = match metric.policy {
            PlanningSensitivityPolicy::OperationalContinuation => {
                SensitivityMetricPolicy::OperationalContinuation
            }
        };
        let sample =
            query_quartic_sensitivity_metric(Complex64::new(point[0], point[1]), epsilon, policy)
                .map_err(str::to_owned)?;
        if sample.provider_version != metric.provider_version {
            return Err("sensitivity planning provider identity mismatch".into());
        }
        Ok(sample)
    }

    pub(crate) fn check_planning_point(&self, point: [f64; 2]) -> Result<(), String> {
        if point.iter().any(|v| !v.is_finite()) {
            return Err("Map point must be finite".into());
        }
        if self.sensitivity_metric.is_none() {
            return if norm(point) < 2.0 {
                Ok(())
            } else {
                Err("Map point is outside the raster provider domain |c| < 2".into())
            };
        }
        #[cfg(feature = "experimental-sensitivity-atlas")]
        {
            self.sensitivity_sample_at_floor(
                point,
                self.sensitivity_metric.as_ref().unwrap().epsilon,
            )
            .map(|_| ())
        }
        #[cfg(not(feature = "experimental-sensitivity-atlas"))]
        {
            let _ = point;
            Err(
                "sensitivity planning requires the experimental-sensitivity-atlas build feature"
                    .into(),
            )
        }
    }

    pub(crate) fn check_planning_hull(&self, hull: [[f64; 2]; 2]) -> Result<(), String> {
        // The compiled polynomial must remain in the open analytic domain,
        // not merely at the RK stages and dense-output check samples.
        if hull.iter().flatten().any(|v| !v.is_finite()) {
            return Err("Map polynomial hull exceeds finite arithmetic".into());
        }
        if self.sensitivity_metric.is_some() {
            if !(hull[0][1] < 0.0) {
                return Err("cannot certify compiled Map curve remains in Re(c) < 0".into());
            }
        } else {
            let r = hull[0][0].abs().max(hull[0][1].abs());
            let i = hull[1][0].abs().max(hull[1][1].abs());
            if r.hypot(i).next_up() >= 2.0 {
                return Err("cannot certify compiled Map curve remains inside raster provider domain |c| < 2".into());
            }
        }
        Ok(())
    }

    /// The polynomial compiler needs finite scalar bounds; provider-domain
    /// hull checks remain authoritative. Sensitivity has no radius-two wall.
    pub(crate) fn polynomial_bounds(&self, legacy_extent: f64) -> Bounds {
        let extent = if self.sensitivity_metric.is_some() {
            f64::MAX / 16.0
        } else {
            legacy_extent
        };
        Bounds {
            min: -extent,
            max: extent,
        }
    }

    pub(crate) fn manifold(&self) -> ManifoldConfig {
        ManifoldConfig {
            d_ref: self.d_ref,
            epsilon: self.epsilon,
            lambda_sq: self.lambda_sq,
            // Authored paths use the metric only, without Player force or bowl.
            kappa: 0.0,
            mu: 0.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MapNode {
    pub id: String,
    pub time: f64,
    pub c: [f64; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jets: Option<MapJets>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incoming: Option<MapControlPoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outgoing: Option<MapControlPoint>,
}

/// An authored control point in the path clock and the Map chart. Its time
/// coordinate is real authoring data, not an independently displayed scale.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MapControlPoint {
    pub time: f64,
    pub c: [f64; 2],
}

/// Tangent-vector components at an authored Map point, differentiated using
/// the Levi-Civita connection and the path's persisted time coordinate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MapJets {
    pub velocity: [f64; 2],
    pub acceleration: [f64; 2],
    pub jerk: [f64; 2],
}

impl MapJets {
    pub const fn zero() -> Self {
        Self {
            velocity: [0.0; 2],
            acceleration: [0.0; 2],
            jerk: [0.0; 2],
        }
    }
    pub fn is_zero(&self) -> bool {
        self.velocity == [0.0; 2] && self.acceleration == [0.0; 2] && self.jerk == [0.0; 2]
    }

    pub fn is_finite(&self) -> bool {
        self.velocity
            .iter()
            .chain(&self.acceleration)
            .chain(&self.jerk)
            .all(|v| v.is_finite())
    }

    pub fn scaled_clock(&self, factor: f64) -> Self {
        Self {
            velocity: self.velocity.map(|v| v * factor),
            acceleration: self.acceleration.map(|v| v * factor.powi(2)),
            jerk: self.jerk.map(|v| v * factor.powi(3)),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MapPath {
    pub version: String,
    pub time_coordinate: AutomationClock,
    pub geometry: MapGeometry,
    pub nodes: Vec<MapNode>,
}

impl MapPath {
    pub fn constant(c: [f64; 2]) -> Self {
        Self {
            version: VERSION.into(),
            time_coordinate: AutomationClock::SongSeconds,
            geometry: MapGeometry::default(),
            nodes: vec![MapNode {
                id: "julia.c.node.1".into(),
                time: 0.0,
                c,
                jets: None,
                incoming: None,
                outgoing: None,
            }],
        }
    }

    pub fn constant_free(c: [f64; 2]) -> Self {
        let mut path = Self::constant(c);
        path.version = VERSION_V2.into();
        path.geometry.provider_version = AUTHORING_GEOMETRY_PROVIDER_VERSION.into();
        path.nodes[0].jets = Some(MapJets::default());
        path
    }

    pub fn constant_bezier(c: [f64; 2]) -> Self {
        let mut path = Self::constant(c);
        path.version = VERSION_V3.into();
        path.geometry.provider_version = AUTHORING_GEOMETRY_PROVIDER_VERSION.into();
        path
    }

    /// Explicit authoring conversion. The v1 solver is never silently replaced
    /// when reading an older project; this selects the v2 numerical model.
    pub fn convert_to_free_jets(&self) -> Result<Self, String> {
        if self.version != VERSION && self.version != VERSION_V2 {
            return Err(format!("unsupported Map path version {}", self.version));
        }
        let mut path = self.clone();
        path.version = VERSION_V2.into();
        path.geometry.provider_version = AUTHORING_GEOMETRY_PROVIDER_VERSION.into();
        for node in &mut path.nodes {
            node.jets.get_or_insert_with(MapJets::default);
        }
        Ok(path)
    }

    pub fn validate_shape(&self, duration: f64) -> Result<(), String> {
        if self.version != VERSION && self.version != VERSION_V2 && self.version != VERSION_V3 {
            return Err(format!("unsupported Map path version {}", self.version));
        }
        self.geometry.validate()?;
        if !duration.is_finite() || duration <= 0.0 {
            return Err("Map path duration must be finite and positive".into());
        }
        if self.nodes.is_empty() || self.nodes.len() > MAX_NODES {
            return Err(format!("Map path requires 1..={MAX_NODES} shared nodes"));
        }
        let mut ids = BTreeSet::new();
        let mut previous = None;
        for node in &self.nodes {
            match (&node.jets, self.version.as_str()) {
                (None, VERSION) if node.incoming.is_none() && node.outgoing.is_none() => {}
                (Some(jets), VERSION_V2) if jets.is_finite() && node.incoming.is_none() && node.outgoing.is_none() => {}
                (None, VERSION_V3) => {}
                _ => return Err("Map path/1 nodes contain positions only; Map path/2 requires finite covariant jets and no controls; Map path/3 contains control points and no persisted jets".into()),
            }
            if node.id.trim().is_empty()
                || node.id.trim() != node.id
                || node.id.chars().any(char::is_control)
                || !ids.insert(node.id.as_str())
            {
                return Err("Map node IDs must be valid, nonempty and unique".into());
            }
            if !node.time.is_finite()
                || node.time < 0.0
                || node.time > duration
                || previous.is_some_and(|time| node.time <= time)
            {
                return Err(
                    "Map node times must increase strictly within the project clock duration"
                        .into(),
                );
            }
            previous = Some(node.time);
            self.geometry
                .check_planning_point(node.c)
                .map_err(|error| format!("Map node {}: {error}", node.id))?;
        }
        if self.version == VERSION_V3 {
            if self.geometry.provider_version != AUTHORING_GEOMETRY_PROVIDER_VERSION {
                return Err(
                    "Map path/3 requires its pinned authoring-f64 geometry provider".into(),
                );
            }
            crate::project_map_bezier::validate_controls(self)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MapSegmentDiagnostics {
    pub from_node: String,
    pub to_node: String,
    pub solver_version: String,
    pub steps: usize,
    pub endpoint_error: f64,
    pub step_doubling_error: f64,
    pub dense_output_error: f64,
    pub tolerance: f64,
    /// Number of queried resolution-limited samples, including shooting and
    /// convergence checks. This is not a count of authored nodes.
    pub unresolved_samples: usize,
    pub provider_version: String,
    pub raster_bridge: bool,
    /// Runtime-only indication that a previous compiled spatial span was reused.
    pub reused: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_jet_error: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_doubling_jet_error: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jet_tolerance: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dense_output_jet_error: Option<[f64; 3]>,
}

#[derive(Clone, Debug)]
struct CurveSegment {
    start: f64,
    end: f64,
    axes: Arc<[CompiledSpline; 2]>,
}

/// Compiled immutable path. Playback does not query geometry or run a solver.
#[derive(Clone, Debug)]
pub struct CompiledMapPath {
    duration: f64,
    geometry: MapGeometry,
    nodes: Vec<MapNode>,
    segments: Vec<CurveSegment>,
    diagnostics: Vec<MapSegmentDiagnostics>,
    intrinsic: Option<Arc<crate::project_map_spline::CompiledIntrinsicPath>>,
    bezier: Option<Arc<crate::project_map_bezier::CompiledMapBezier>>,
    sensitivity_schedule: Option<PlanningSensitivitySchedule>,
}

impl CompiledMapPath {
    pub fn compile(path: &MapPath, duration: f64) -> Result<Self, String> {
        Self::compile_reusing(path, duration, None)
    }

    /// Reuse immutable solved spatial spans from the previous installed
    /// revision. Clock/ID edits do not alter a geodesic; moving an anchor only
    /// invalidates its adjacent spans. Reuse still validates the pinned raster,
    /// provider, new timeline and finite clock-composition arithmetic.
    pub fn compile_reusing(
        path: &MapPath,
        duration: f64,
        previous: Option<&Self>,
    ) -> Result<Self, String> {
        Self::compile_reusing_with_sensitivity(path, duration, previous, None)
    }

    pub fn compile_reusing_with_sensitivity(
        path: &MapPath,
        duration: f64,
        previous: Option<&Self>,
        schedule: Option<&PlanningSensitivitySchedule>,
    ) -> Result<Self, String> {
        if schedule.is_some()
            && (path.geometry.sensitivity_metric.is_none() || path.version == VERSION)
        {
            return Err(
                "authored sensitivity schedules require a sensitivity Map path/2 or path/3".into(),
            );
        }
        let previous = previous.filter(|old| {
            PlanningSensitivitySchedule::same_identity(old.sensitivity_schedule.as_ref(), schedule)
        });
        let compiled = Self::compile_inner(path, duration, previous, schedule)?;
        if path.geometry.sensitivity_metric.is_some() {
            for hull in compiled.coordinate_hulls() {
                path.geometry.check_planning_hull(hull)?;
            }
        }
        Ok(compiled)
    }

    fn compile_inner(
        path: &MapPath,
        duration: f64,
        previous: Option<&Self>,
        schedule: Option<&PlanningSensitivitySchedule>,
    ) -> Result<Self, String> {
        path.validate_shape(duration)?;
        if path.version == VERSION_V3 {
            let bezier =
                crate::project_map_bezier::CompiledMapBezier::compile_reusing_with_sensitivity(
                    path,
                    duration,
                    previous.and_then(|p| p.bezier.as_deref()),
                    schedule,
                )?;
            return Ok(Self {
                duration,
                geometry: path.geometry.clone(),
                nodes: path.nodes.clone(),
                segments: Vec::new(),
                diagnostics: bezier.diagnostics().to_vec(),
                intrinsic: None,
                bezier: Some(Arc::new(bezier)),
                sensitivity_schedule: schedule.cloned(),
            });
        }
        if path.version == VERSION_V2 {
            let intrinsic =
                crate::project_map_spline::CompiledIntrinsicPath::compile_reusing_with_sensitivity(
                    path,
                    duration,
                    previous.and_then(|p| p.intrinsic.as_deref()),
                    schedule,
                )?;
            return Ok(Self {
                duration,
                geometry: path.geometry.clone(),
                nodes: path.nodes.clone(),
                segments: Vec::new(),
                diagnostics: intrinsic.diagnostics().to_vec(),
                intrinsic: Some(Arc::new(intrinsic)),
                bezier: None,
                sensitivity_schedule: schedule.cloned(),
            });
        }
        let mut segments = Vec::with_capacity(path.nodes.len().saturating_sub(1));
        let mut diagnostics = Vec::with_capacity(segments.capacity());
        let stamp = crate::distance_field::raster_stamp();
        if crate::distance_field::distance_field_identity()? != path.geometry.raster_sha256 {
            return Err("Map path's pinned geometry raster is not the installed raster".into());
        }
        if let Some(pair) = path.nodes.windows(2).find(|pair| pair[0].c != pair[1].c) {
            Connection::new(&path.geometry).query(pair[0].c)?;
        }
        let mut reusable = BTreeMap::new();
        if let Some(previous) = previous.filter(|previous| {
            previous.intrinsic.is_none()
                && previous.bezier.is_none()
                && previous.geometry == path.geometry
        }) {
            for ((nodes, segment), diagnostic) in previous
                .nodes
                .windows(2)
                .zip(&previous.segments)
                .zip(&previous.diagnostics)
            {
                reusable.insert(
                    spatial_key(nodes[0].c, nodes[1].c),
                    (&segment.axes, diagnostic),
                );
            }
        }
        for pair in path.nodes.windows(2) {
            let (axes, diagnostic) = if let Some((axes, diagnostic)) =
                reusable.get(&spatial_key(pair[0].c, pair[1].c))
            {
                let mut diagnostic = (*diagnostic).clone();
                diagnostic.from_node = pair[0].id.clone();
                diagnostic.to_node = pair[1].id.clone();
                diagnostic.reused = true;
                (Arc::clone(axes), diagnostic)
            } else {
                let (axes, diagnostic) = solve_segment(&pair[0], &pair[1], &path.geometry)
                    .map_err(|error| {
                        format!("Map span {} → {}: {error}", pair[0].id, pair[1].id)
                    })?;
                (Arc::new(axes), diagnostic)
            };
            if pair[0].c != pair[1].c {
                validate_clock_arithmetic(&axes, pair[1].time - pair[0].time)?;
            }
            segments.push(CurveSegment {
                start: pair[0].time,
                end: pair[1].time,
                axes,
            });
            diagnostics.push(diagnostic);
        }
        if diagnostics.iter().any(|d| d.steps > 0)
            && crate::distance_field::raster_generation_since(stamp).is_none()
        {
            return Err("Map geometry changed while compiling the path; retry the edit".into());
        }
        Ok(Self {
            duration,
            geometry: path.geometry.clone(),
            nodes: path.nodes.clone(),
            segments,
            diagnostics,
            intrinsic: None,
            bezier: None,
            sensitivity_schedule: schedule.cloned(),
        })
    }

    pub fn evaluate(&self, time: f64) -> Result<[f64; 2], String> {
        let jets = self.coordinate_jet(time)?;
        Ok([jets[0][0], jets[1][0]])
    }

    /// Two Cartesian projections of the same path, and their first three
    /// derivatives with respect to the path's persisted clock.
    pub fn coordinate_jet(&self, time: f64) -> Result<[[f64; 4]; 2], String> {
        if let Some(bezier) = &self.bezier {
            return bezier.coordinate_jet(time);
        }
        if let Some(intrinsic) = &self.intrinsic {
            return intrinsic.coordinate_jet(time);
        }
        if !time.is_finite() || time < 0.0 || time > self.duration {
            return Err("Map path evaluation time is outside the project clock duration".into());
        }
        let index = self.nodes.partition_point(|node| node.time <= time);
        let node = &self.nodes[index.saturating_sub(1)];
        if time <= self.nodes[0].time || index == self.nodes.len() || node.time == time {
            return Ok(node.c.map(|value| [value, 0.0, 0.0, 0.0]));
        }
        let segment = &self.segments[index - 1];
        if node.c == self.nodes[index].c {
            return Ok(node.c.map(|value| [value, 0.0, 0.0, 0.0]));
        }
        let width = segment.end - segment.start;
        let timing = septic_jet((time - segment.start) / width);
        let s = timing[0];
        let v = timing[1] / width;
        let a = timing[2] / width.powi(2);
        let j = timing[3] / width.powi(3);
        let mut result = [[0.0; 4]; 2];
        for (axis, output) in result.iter_mut().enumerate() {
            let spatial = segment.axes[axis].coordinate_jet(s)?;
            *output = [
                spatial[0],
                spatial[1] * v,
                spatial[2] * v * v + spatial[1] * a,
                spatial[3] * v.powi(3) + 3.0 * spatial[2] * v * a + spatial[1] * j,
            ];
        }
        if result.iter().flatten().any(|x| !x.is_finite()) {
            return Err(
                "Map path derivatives exceed finite arithmetic; separate the node times".into(),
            );
        }
        Ok(result)
    }

    pub fn has_explicit_zero_jet(&self, time: f64) -> bool {
        if let Some(bezier) = &self.bezier {
            return bezier.has_explicit_zero_jet(time);
        }
        if let Some(intrinsic) = &self.intrinsic {
            return intrinsic.has_explicit_zero_jet(time);
        }
        if !time.is_finite() || time < 0.0 || time > self.duration {
            return false;
        }
        let first = &self.nodes[0];
        let last = self.nodes.last().expect("validated nonempty path");
        if time <= first.time
            || time >= last.time
            || self.nodes.iter().any(|node| node.time == time)
        {
            return true;
        }
        let index = self.nodes.partition_point(|node| node.time <= time);
        self.nodes[index - 1].c == self.nodes[index].c
    }

    pub fn diagnostics(&self) -> &[MapSegmentDiagnostics] {
        &self.diagnostics
    }

    /// Outward-rounded Bernstein hulls [[re_min,re_max],[im_min,im_max]].
    /// Septic timing is monotone into [0,1], so spatial polynomial hulls also
    /// cover the timed trajectory. Held tails and one-node paths are included.
    pub fn coordinate_hulls(&self) -> Vec<[[f64; 2]; 2]> {
        if let Some(bezier) = &self.bezier {
            return bezier.coordinate_hulls();
        }
        if let Some(intrinsic) = &self.intrinsic {
            return intrinsic.coordinate_hulls();
        }
        let mut hulls = Vec::new();
        for node in [
            &self.nodes[0],
            self.nodes.last().expect("validated nonempty path"),
        ] {
            hulls.push(node.c.map(|x| [x, x]));
        }
        for segment in &self.segments {
            let real = segment.axes[0].coordinate_hulls();
            let imag = segment.axes[1].coordinate_hulls();
            debug_assert_eq!(real.len(), imag.len());
            hulls.extend(real.into_iter().zip(imag).map(|(x, y)| [x, y]));
        }
        hulls
    }

    /// Speed estimate for the compiled Map trajectory, including its
    /// monotone clock and finite continuations.
    pub fn maximum_coordinate_speed(&self) -> Result<f64, String> {
        if let Some(bezier) = &self.bezier {
            return bezier.maximum_coordinate_speed();
        }
        if let Some(intrinsic) = &self.intrinsic {
            return intrinsic.maximum_coordinate_speed();
        }
        let mut maximum = 0.0_f64;
        for segment in &self.segments {
            let x = segment.axes[0].maximum_coordinate_derivatives()?[0];
            let y = segment.axes[1].maximum_coordinate_derivatives()?[0];
            // max derivative of septic timing is 35/16.
            maximum = maximum.max(x.hypot(y) * (35.0 / 16.0) / (segment.end - segment.start));
        }
        if !maximum.is_finite() {
            return Err("nonfinite Map speed bound".into());
        }
        Ok(maximum)
    }
    pub fn covariant_jet(&self, time: f64) -> Result<MapJets, String> {
        if let Some(bezier) = &self.bezier {
            return bezier.covariant_jet(time);
        }
        if let Some(node) = self.nodes.iter().find(|n| n.time == time) {
            return Ok(node.jets.unwrap_or_default());
        }
        crate::project_map_spline::coordinate_to_covariant_at(
            self.coordinate_jet(time)?,
            &self.geometry,
            self.sensitivity_schedule.as_ref(),
            time,
        )
    }
}

// Stable evaluation near either endpoint avoids rounding the seventh-degree
// polynomial above 1. The timing law is a beta(4,4) cumulative distribution.
fn septic_jet(u: f64) -> [f64; 4] {
    let u = u.clamp(0.0, 1.0);
    let s = if u <= 0.5 {
        u.powi(4) * (35.0 + u * (-84.0 + u * (70.0 - 20.0 * u)))
    } else {
        let v = 1.0 - u;
        1.0 - v.powi(4) * (35.0 + v * (-84.0 + v * (70.0 - 20.0 * v)))
    };
    let v = 1.0 - u;
    [
        s,
        140.0 * u.powi(3) * v.powi(3),
        420.0 * u.powi(2) * v.powi(2) * (1.0 - 2.0 * u),
        840.0 * u * v * (1.0 - 5.0 * u + 5.0 * u * u),
    ]
}

#[derive(Clone, Copy, Debug)]
struct State {
    p: [f64; 2],
    v: [f64; 2],
}

impl State {
    fn add(self, rhs: Self, factor: f64) -> Self {
        Self {
            p: std::array::from_fn(|i| self.p[i] + factor * rhs.p[i]),
            v: std::array::from_fn(|i| self.v[i] + factor * rhs.v[i]),
        }
    }
}

pub(crate) type ConnectionGamma = [[[f64; 2]; 2]; 2];

pub(crate) enum ConnectionSample {
    Raster(GeometryJet),
    #[cfg(feature = "experimental-sensitivity-atlas")]
    Sensitivity(crate::geometry_provider::SensitivityMetricSample),
}

#[cfg(feature = "experimental-sensitivity-atlas")]
pub(crate) fn conformal_christoffel(gradient: [f64; 2]) -> Result<ConnectionGamma, String> {
    let gamma: ConnectionGamma = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            std::array::from_fn(|k| {
                let delta = |a: usize, b: usize| if a == b { 1.0 } else { 0.0 };
                delta(i, j) * gradient[k] + delta(i, k) * gradient[j] - delta(j, k) * gradient[i]
            })
        })
    });
    if gamma.iter().flatten().flatten().any(|v| !v.is_finite()) {
        return Err("sensitivity connection exceeds finite arithmetic".into());
    }
    Ok(gamma)
}

pub(crate) struct Connection<'a> {
    geometry: &'a MapGeometry,
    pub(crate) config: ManifoldConfig,
    pub(crate) unresolved: usize,
    pub(crate) bridge: bool,
    schedule: Option<&'a PlanningSensitivitySchedule>,
    clock_origin: f64,
    clock_width: f64,
    time: f64,
}

impl<'a> Connection<'a> {
    pub(crate) fn new(geometry: &'a MapGeometry) -> Self {
        Self {
            geometry,
            config: geometry.manifold(),
            unresolved: 0,
            bridge: false,
            schedule: None,
            clock_origin: 0.0,
            clock_width: 1.0,
            time: 0.0,
        }
    }

    pub(crate) fn with_schedule(
        geometry: &'a MapGeometry,
        schedule: Option<&'a PlanningSensitivitySchedule>,
        origin: f64,
        width: f64,
    ) -> Self {
        Self {
            schedule,
            clock_origin: origin,
            clock_width: width,
            time: origin,
            ..Self::new(geometry)
        }
    }

    pub(crate) fn set_parameter(&mut self, s: f64) {
        self.time = self.clock_origin + self.clock_width * s;
    }

    pub(crate) fn geometry(&self) -> &MapGeometry {
        self.geometry
    }

    pub(crate) fn parameter_breakpoints(&self) -> Vec<f64> {
        let mut points: Vec<_> = self
            .schedule
            .into_iter()
            .flat_map(|s| s.breakpoints())
            .map(|time| (*time - self.clock_origin) / self.clock_width)
            .filter(|time| *time > 0.0 && *time < 1.0)
            .collect();
        points.sort_by(f64::total_cmp);
        points.dedup();
        points
    }

    #[cfg(feature = "experimental-sensitivity-atlas")]
    fn floor_jet(&self) -> Result<[f64; 2], String> {
        match self.schedule {
            Some(schedule) => schedule.sample(self.time),
            None => Ok([
                self.geometry
                    .sensitivity_metric
                    .as_ref()
                    .ok_or("sensitivity metric not selected")?
                    .epsilon,
                0.0,
            ]),
        }
    }

    #[cfg(feature = "experimental-sensitivity-atlas")]
    pub(crate) fn temporal_log_gradient(
        &self,
        sample: &crate::geometry_provider::SensitivityMetricSample,
    ) -> Result<[f64; 2], String> {
        let [epsilon, derivative] = self.floor_jet()?;
        if derivative == 0.0 {
            return Ok([0.0; 2]);
        }
        // h=-ln(|Z|²+epsilon⁴)/4, so partial_epsilon grad(h)
        // = -4 epsilon³/(|Z|²+epsilon⁴) grad(h). The log form avoids
        // unnecessarily forming epsilon⁴ or the reciprocal denominator.
        let factor =
            -4.0 * (4.0 * (epsilon.ln() + sample.log_gain_jet.log_gain)).exp() * derivative
                / epsilon;
        let gradient = sample.log_gain_jet.gradient.map(|g| factor * g);
        if gradient.iter().any(|v| !v.is_finite()) {
            return Err("time-dependent sensitivity connection exceeds finite arithmetic".into());
        }
        Ok(gradient)
    }

    pub(crate) fn query(&mut self, p: [f64; 2]) -> Result<ConnectionSample, String> {
        if self.geometry.sensitivity_metric.is_some() {
            #[cfg(feature = "experimental-sensitivity-atlas")]
            return self
                .geometry
                .sensitivity_sample_at_floor(p, self.floor_jet()?[0])
                .map(ConnectionSample::Sensitivity);
            #[cfg(not(feature = "experimental-sensitivity-atlas"))]
            return Err(
                "sensitivity planning requires the experimental-sensitivity-atlas build feature"
                    .into(),
            );
        }
        if p.iter().any(|x| !x.is_finite()) || p[0].hypot(p[1]) >= 2.0 {
            return Err("geodesic left the Map provider domain |c| < 2".into());
        }
        let c = Complex64::new(p[0], p[1]);
        let jet = if self.geometry.provider_version == AUTHORING_GEOMETRY_PROVIDER_VERSION {
            crate::geometry_provider::query_authoring_geometry(c, self.config.epsilon)?
        } else {
            manifold::geometry_jet(c, &self.config)?
        };
        if jet.provider_version != self.geometry.provider_version {
            return Err(format!(
                "Map path requires {}, current provider is {}",
                self.geometry.provider_version, jet.provider_version
            ));
        }
        self.bridge |= jet.is_bridge;
        match jet.validity {
            GeometryValidity::Regular => {}
            GeometryValidity::Unresolved
                if jet.is_bridge && self.geometry.quality == GeometryQuality::RasterBridge =>
            {
                self.unresolved += 1;
            }
            _ => {
                return Err(format!(
                    "Map geometry is {} ({}) at [{:.8}, {:.8}]",
                    jet.validity.as_str(),
                    jet.singularity.as_str(),
                    p[0],
                    p[1]
                ))
            }
        }
        Ok(ConnectionSample::Raster(jet))
    }

    pub(crate) fn gamma(&mut self, p: [f64; 2]) -> Result<ConnectionGamma, String> {
        match self.query(p)? {
            ConnectionSample::Raster(jet) => {
                manifold::christoffel_symbols_from_jet(&jet, &self.config)
            }
            #[cfg(feature = "experimental-sensitivity-atlas")]
            ConnectionSample::Sensitivity(sample) => {
                conformal_christoffel(sample.log_gain_jet.gradient)
            }
        }
    }

    fn derivative(&mut self, state: State) -> Result<State, String> {
        let gamma = self.gamma(state.p)?;
        let mut acceleration = [0.0; 2];
        for (i, value) in acceleration.iter_mut().enumerate() {
            for j in 0..2 {
                for k in 0..2 {
                    *value -= gamma[i][j][k] * state.v[j] * state.v[k];
                }
            }
        }
        if state
            .v
            .iter()
            .chain(acceleration.iter())
            .any(|x| !x.is_finite())
        {
            return Err("Map geodesic integration exceeded finite arithmetic".into());
        }
        Ok(State {
            p: state.v,
            v: acceleration,
        })
    }

    fn integrate(
        &mut self,
        start: [f64; 2],
        velocity: [f64; 2],
        steps: usize,
    ) -> Result<Vec<State>, String> {
        let h = 1.0 / steps as f64;
        let mut state = State {
            p: start,
            v: velocity,
        };
        let mut states = Vec::with_capacity(steps + 1);
        states.push(state);
        for _ in 0..steps {
            let k1 = self.derivative(state)?;
            let k2 = self.derivative(state.add(k1, h * 0.5))?;
            let k3 = self.derivative(state.add(k2, h * 0.5))?;
            let k4 = self.derivative(state.add(k3, h))?;
            state = state
                .add(k1, h / 6.0)
                .add(k2, h / 3.0)
                .add(k3, h / 3.0)
                .add(k4, h / 6.0);
            self.query(state.p)?;
            states.push(state);
        }
        Ok(states)
    }

    fn shoot(
        &mut self,
        start: [f64; 2],
        target: [f64; 2],
        initial: [f64; 2],
        steps: usize,
        tolerance: f64,
    ) -> Result<([f64; 2], Vec<State>), String> {
        let mut velocity = initial;
        let mut states = self.integrate(start, velocity, steps)?;
        for _ in 0..MAX_SHOOTING_ITERATIONS {
            let end = states.last().expect("integration has endpoint").p;
            let residual = sub(end, target);
            let error = norm(residual);
            if error <= tolerance {
                return Ok((velocity, states));
            }
            let delta = 1e-5 * norm(velocity).max(1e-3);
            let mut jacobian = [[0.0; 2]; 2];
            for axis in 0..2 {
                let mut plus = velocity;
                plus[axis] += delta;
                let mut minus = velocity;
                minus[axis] -= delta;
                let p = self
                    .integrate(start, plus, steps)?
                    .last()
                    .expect("endpoint")
                    .p;
                let m = self
                    .integrate(start, minus, steps)?
                    .last()
                    .expect("endpoint")
                    .p;
                for row in 0..2 {
                    jacobian[row][axis] = (p[row] - m[row]) / (2.0 * delta);
                }
            }
            let determinant = jacobian[0][0] * jacobian[1][1] - jacobian[0][1] * jacobian[1][0];
            let scale = jacobian
                .iter()
                .flatten()
                .copied()
                .map(f64::abs)
                .fold(0.0, f64::max);
            if !determinant.is_finite() || determinant.abs() <= 1e-10 * scale * scale {
                return Err(
                    "Map geodesic shooting is ill-conditioned; add an intermediate anchor".into(),
                );
            }
            let correction = [
                (jacobian[1][1] * residual[0] - jacobian[0][1] * residual[1]) / determinant,
                (jacobian[0][0] * residual[1] - jacobian[1][0] * residual[0]) / determinant,
            ];
            let mut accepted = None;
            for backtrack in 0..12 {
                let alpha = 0.5_f64.powi(backtrack);
                let candidate = std::array::from_fn(|i| velocity[i] - alpha * correction[i]);
                if let Ok(trial) = self.integrate(start, candidate, steps) {
                    if norm(sub(trial.last().expect("endpoint").p, target)) < error {
                        accepted = Some((candidate, trial));
                        break;
                    }
                }
            }
            let Some((next_velocity, next_states)) = accepted else {
                return Err(
                    "Map geodesic shooting did not converge; add an intermediate anchor".into(),
                );
            };
            velocity = next_velocity;
            states = next_states;
        }
        Err(
            "Map geodesic shooting exceeded its iteration budget; add an intermediate anchor"
                .into(),
        )
    }
}

pub(crate) fn solve_segment(
    start: &MapNode,
    end: &MapNode,
    geometry: &MapGeometry,
) -> Result<([CompiledSpline; 2], MapSegmentDiagnostics), String> {
    let mut connection = Connection::new(geometry);
    let displacement = sub(end.c, start.c);
    let tolerance = ABSOLUTE_TOLERANCE.max(RELATIVE_TOLERANCE * norm(displacement));
    let mut diagnostic = MapSegmentDiagnostics {
        from_node: start.id.clone(),
        to_node: end.id.clone(),
        solver_version: SOLVER_VERSION.into(),
        steps: 0,
        endpoint_error: 0.0,
        step_doubling_error: 0.0,
        dense_output_error: 0.0,
        tolerance,
        unresolved_samples: 0,
        provider_version: geometry.planning_provider_version().into(),
        raster_bridge: false,
        reused: false,
        endpoint_jet_error: None,
        step_doubling_jet_error: None,
        jet_tolerance: None,
        dense_output_jet_error: None,
    };
    if start.c == end.c {
        let states = vec![
            State {
                p: start.c,
                v: [0.0; 2]
            };
            2
        ];
        return Ok((dense_curve(&states, &[[0.0; 2]; 2], geometry)?, diagnostic));
    }
    let mut steps = INITIAL_STEPS;
    let mut velocity = displacement;
    loop {
        let (new_velocity, coarse) =
            connection.shoot(start.c, end.c, velocity, steps, tolerance * 0.125)?;
        velocity = new_velocity;
        let fine = connection.integrate(start.c, velocity, steps * 2)?;
        let error = coarse
            .iter()
            .zip(fine.iter().step_by(2))
            .map(|(a, b)| norm(sub(a.p, b.p)))
            .fold(0.0, f64::max);
        if error <= tolerance {
            let (fine_velocity, mut states) =
                connection.shoot(start.c, end.c, velocity, steps * 2, tolerance * 0.125)?;
            velocity = fine_velocity;
            diagnostic.endpoint_error = norm(sub(states.last().expect("endpoint").p, end.c));
            // Exact authored endpoint interpolation. The correction is bounded
            // by the reported shooting residual and only changes the final
            // Hermite span, leaving all shared dense-output jets intact.
            states.last_mut().expect("endpoint").p = end.c;
            let accelerations = states
                .iter()
                .map(|s| connection.derivative(*s).map(|d| d.v))
                .collect::<Result<Vec<_>, _>>()?;
            let axes = dense_curve(&states, &accelerations, geometry)?;
            if geometry.sensitivity_metric.is_some() {
                for (real, imag) in axes[0]
                    .coordinate_hulls()
                    .into_iter()
                    .zip(axes[1].coordinate_hulls())
                {
                    geometry.check_planning_hull([real, imag])?;
                }
            }
            let reference = connection.integrate(start.c, velocity, steps * 4)?;
            let mut dense_error: f64 = 0.0;
            // Validate the actual C³ dense path, not just the integration grid.
            // This is a sampled provider check, explicitly not a proof that no
            // unresolved/singular point exists between queried locations.
            for index in 0..steps * 4 + 1 {
                let s = index as f64 / (steps * 4) as f64;
                let point = [axes[0].evaluate(s)?, axes[1].evaluate(s)?];
                connection.query(point)?;
                dense_error = dense_error.max(norm(sub(point, reference[index].p)));
            }
            if dense_error > tolerance {
                steps *= 2;
                if steps > MAX_STEPS / 2 {
                    return Err(format!("Map geodesic dense output could not meet position tolerance {tolerance:e}; add an intermediate anchor"));
                }
                continue;
            }
            diagnostic.steps = steps * 2;
            diagnostic.step_doubling_error = error;
            diagnostic.dense_output_error = dense_error;
            diagnostic.unresolved_samples = connection.unresolved;
            diagnostic.raster_bridge = connection.bridge;
            return Ok((axes, diagnostic));
        }
        steps *= 2;
        if steps > MAX_STEPS / 2 {
            return Err(format!("Map geodesic integration could not meet position tolerance {tolerance:e}; add an intermediate anchor"));
        }
    }
}

fn dense_curve(
    states: &[State],
    accelerations: &[[f64; 2]],
    geometry: &MapGeometry,
) -> Result<[CompiledSpline; 2], String> {
    let steps = states.len() - 1;
    let h = 1.0 / steps as f64;
    let mut jets: [Vec<JetNode>; 2] = [
        Vec::with_capacity(states.len()),
        Vec::with_capacity(states.len()),
    ];
    for (i, state) in states.iter().enumerate() {
        let jerk = if steps == 1 {
            [0.0; 2]
        } else if i == 0 {
            std::array::from_fn(|axis| {
                (-3.0 * accelerations[0][axis] + 4.0 * accelerations[1][axis]
                    - accelerations[2][axis])
                    / (2.0 * h)
            })
        } else if i == steps {
            std::array::from_fn(|axis| {
                (3.0 * accelerations[i][axis] - 4.0 * accelerations[i - 1][axis]
                    + accelerations[i - 2][axis])
                    / (2.0 * h)
            })
        } else {
            std::array::from_fn(|axis| {
                (accelerations[i + 1][axis] - accelerations[i - 1][axis]) / (2.0 * h)
            })
        };
        for axis in 0..2 {
            jets[axis].push(JetNode {
                id: format!("dense.{i}"),
                time: i as f64 / steps as f64,
                value: state.p[axis],
                velocity: state.v[axis],
                acceleration: accelerations[i][axis],
                jerk: jerk[axis],
            });
        }
    }
    let compile = |nodes: Vec<JetNode>| {
        CompiledSpline::compile(
            &Spline {
                time_coordinate: AutomationClock::SongSeconds,
                coordinate: SplineCoordinate::Linear,
                continuation: EndpointContinuation::Taylor,
                nodes,
            },
            &geometry.polynomial_bounds(2.0),
            1.0,
        )
    };
    let [x, y] = jets;
    let axes = [compile(x)?, compile(y)?];
    for (real, imag) in axes[0]
        .coordinate_hulls()
        .into_iter()
        .zip(axes[1].coordinate_hulls())
    {
        geometry.check_planning_hull([real, imag])?;
    }
    Ok(axes)
}

fn validate_clock_arithmetic(axes: &[CompiledSpline; 2], width: f64) -> Result<(), String> {
    // Deliberately generous upper bounds for the three normalized timing jets.
    // A very short clock span must fail at installation, not at playback.
    let v = 140.0 / width;
    let a = 420.0 / width.powi(2);
    let j = 840.0 / width.powi(3);
    for axis in axes {
        let [d1, d2, d3] = axis.maximum_coordinate_derivatives()?;
        let bounds = [
            d1 * v,
            d2 * v * v + d1 * a,
            d3 * v.powi(3) + 3.0 * d2 * v * a + d1 * j,
        ];
        if bounds.iter().any(|bound| !bound.is_finite()) {
            return Err(
                "Map path derivatives exceed finite arithmetic; separate the node times".into(),
            );
        }
    }
    Ok(())
}

fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}
fn norm(a: [f64; 2]) -> f64 {
    a[0].hypot(a[1])
}

fn spatial_key(a: [f64; 2], b: [f64; 2]) -> [u64; 4] {
    [
        a[0].to_bits(),
        a[1].to_bits(),
        b[0].to_bits(),
        b[1].to_bits(),
    ]
}

/// A local logarithm for intrinsic authoring controls. This deliberately uses
/// tighter endpoint convergence than the retained version-1 display solver.
pub(crate) fn geodesic_log(
    from: [f64; 2],
    to: [f64; 2],
    geometry: &MapGeometry,
) -> Result<[f64; 2], String> {
    if from == to {
        return Ok([0.0; 2]);
    }
    let mut connection = Connection::new(geometry);
    let mut steps = INITIAL_STEPS;
    let tolerance = 2e-11_f64.max(2e-8 * norm(sub(to, from)));
    let mut initial = sub(to, from);
    loop {
        let (velocity, coarse) = connection.shoot(from, to, initial, steps, tolerance * 0.25)?;
        let fine = connection.integrate(from, velocity, steps * 2)?;
        let error = coarse
            .iter()
            .zip(fine.iter().step_by(2))
            .map(|(a, b)| norm(sub(a.p, b.p)))
            .fold(0.0, f64::max);
        if error <= tolerance {
            let (velocity, _) =
                connection.shoot(from, to, velocity, steps * 2, tolerance * 0.25)?;
            return Ok(velocity);
        }
        steps *= 2;
        initial = velocity;
        if steps > MAX_STEPS / 2 {
            return Err("Map control logarithm did not converge; shorten the handle".into());
        }
    }
}

pub(crate) fn geodesic_exp(
    from: [f64; 2],
    tangent: [f64; 2],
    geometry: &MapGeometry,
) -> Result<[f64; 2], String> {
    if tangent == [0.0; 2] {
        return Ok(from);
    }
    let mut connection = Connection::new(geometry);
    let tolerance = 2e-11_f64.max(2e-8 * norm(tangent));
    let mut steps = INITIAL_STEPS;
    loop {
        let coarse = connection.integrate(from, tangent, steps)?;
        let fine = connection.integrate(from, tangent, steps * 2)?;
        let error = coarse
            .iter()
            .zip(fine.iter().step_by(2))
            .map(|(a, b)| norm(sub(a.p, b.p)).max(norm(sub(a.v, b.v))))
            .fold(0.0, f64::max);
        if error <= tolerance {
            return Ok(fine.last().unwrap().p);
        }
        steps *= 2;
        if steps > MAX_STEPS / 2 {
            return Err("Map control exponential did not converge; shorten the handle".into());
        }
    }
}
