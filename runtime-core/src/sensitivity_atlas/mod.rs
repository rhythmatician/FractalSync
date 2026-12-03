//! Experimental analytic-factor atlas for exterior Julia sensitivity.
//!
//! Offline, exact outward intervals cover every inverse address and every
//! boundary segment of accepted tiles. The maximum-modulus principle transfers
//! those value bounds to tile interiors. Runtime queries evaluate one analytic
//! function across all tiles; they do not interpolate independent tile fits.
//! This is not a Shore-distance provider, a global Map Surface, or a certificate
//! for derivatives of the possibly nonsmooth whole-Julia supremum.

pub mod certificate;
pub mod domain;
pub mod field;
pub mod interval;
pub mod membership;
pub mod planning;
pub mod refinement;
pub mod shore_bounds;
pub mod shore_field;
#[cfg(test)]
mod tests;

pub use certificate::EnclosureMethod;
use certificate::{certify_with_method, SearchBudget, Termination};
use domain::validate_motion_domain;
pub use domain::MotionDomainGuard;
use field::{exterior_preimage_jet, SensitivityJet};
use interval::{ComplexInterval, Interval, Rational};
pub use membership::CoordinateChart;
use num_complex::Complex64;
use num_traits::{One, ToPrimitive};
pub use refinement::RefinementOrder;
use refinement::RefinementQueue;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const ATLAS_VERSION: &str =
    "experimental-sensitivity-atlas/3;exterior-preimage;value-bound-only";
const PREVIOUS_ATLAS_VERSION: &str =
    "experimental-sensitivity-atlas/2;exterior-preimage;value-bound-only";
const LEGACY_ATLAS_VERSION: &str =
    "experimental-sensitivity-atlas/1;exterior-preimage;value-bound-only";
pub type Box2 = [[f64; 2]; 2];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuildConfig {
    pub chart: CoordinateChart,
    pub bounds: Box2,
    /// Absolute residual requirement: k/|B| <= 1 + residual_tolerance.
    pub residual_tolerance: f64,
    pub max_tile_depth: usize,
    pub max_leaves: usize,
    pub max_boundary_depth: usize,
    pub max_boundary_segments: usize,
    pub max_prefixes: usize,
    pub max_address_depth: usize,
    /// Missing fields in v1 artifacts select the original algorithms.
    #[serde(default)]
    pub enclosure_method: EnclosureMethod,
    #[serde(default)]
    pub refinement_order: RefinementOrder,
    #[serde(default)]
    pub motion_domain: MotionDomainGuard,
}

impl Default for BuildConfig {
    fn default() -> Self {
        Self {
            chart: CoordinateChart::Cartesian,
            bounds: [[-10.125, -9.875], [-0.125, 0.125]],
            residual_tolerance: 0.01,
            max_tile_depth: 6,
            max_leaves: 64,
            max_boundary_depth: 10,
            max_boundary_segments: 512,
            max_prefixes: 255,
            max_address_depth: 16,
            enclosure_method: EnclosureMethod::CenteredTaylor,
            refinement_order: RefinementOrder::LargestAreaFirst,
            motion_domain: MotionDomainGuard::PointwiseDisks,
        }
    }
}

impl BuildConfig {
    fn validate(&self) -> Result<(), String> {
        if !valid_box(self.bounds, false)
            || !self.residual_tolerance.is_finite()
            || self.residual_tolerance <= 0.0
            || self.residual_tolerance > 1.0
            || self.max_tile_depth > 16
            || self.max_leaves == 0
            || self.max_leaves > 65_536
            || self.max_boundary_depth > 24
            || self.max_boundary_segments < 4
            || self.max_boundary_segments > 65_536
            || self.max_prefixes == 0
            || self.max_prefixes > 1_000_000
            || self.max_address_depth == 0
            || self.max_address_depth > 128
            || (self.chart == CoordinateChart::Multiplier && self.bounds[0][1] >= 1.0)
        {
            return Err("invalid sensitivity-atlas configuration".into());
        }
        Ok(())
    }
    fn target(&self) -> Rational {
        Rational::one() + exact(self.residual_tolerance)
    }
    fn budget(&self) -> SearchBudget {
        SearchBudget {
            max_prefixes: self.max_prefixes,
            max_depth: self.max_address_depth,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EdgeEvidence {
    edge: usize,
    bounds: Box2,
    residual_upper_exact: String,
    evaluated_prefixes: usize,
    address_depth: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
enum NodeKind {
    Accepted {
        residual_upper_exact: String,
        boundary: Vec<EdgeEvidence>,
    },
    Unresolved {
        reason: String,
    },
    Split {
        children: [usize; 4],
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Node {
    bounds: Box2,
    depth: usize,
    kind: NodeKind,
}

/// Portable evidence, including complete continuous-edge covers and exact bounds.
/// Loading replays accepted boundary certificates before preparing runtime data.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AtlasArtifact {
    version: String,
    config: BuildConfig,
    nodes: Vec<Node>,
    certificate_calls: usize,
    evaluated_prefixes: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct AtlasStatistics {
    pub nodes: usize,
    pub accepted_leaves: usize,
    pub unresolved_leaves: usize,
    pub accepted_chart_area_fraction: f64,
    pub deepest_leaf: usize,
    pub accepted_boundary_segments: usize,
    pub certificate_calls: usize,
    pub evaluated_prefixes: usize,
    pub largest_residual_upper: Option<f64>,
    pub smallest_accepted_chart_width: Option<f64>,
    pub largest_accepted_chart_width: Option<f64>,
}

fn exact(value: f64) -> Rational {
    Rational::from_float(value).expect("validated finite binary64 endpoint")
}

fn valid_box(bounds: Box2, degenerate: bool) -> bool {
    bounds.iter().all(|b| {
        b[0].is_finite()
            && b[1].is_finite()
            && if degenerate {
                b[0] <= b[1]
            } else {
                b[0] < b[1]
            }
    })
}

fn rational_upper(value: &Rational) -> Result<f64, String> {
    let mut result = value
        .to_f64()
        .filter(|v| v.is_finite())
        .ok_or("bound is not representable")?;
    if exact(result) < *value {
        result = result.next_up();
    }
    if !result.is_finite() {
        return Err("bound overflow".into());
    }
    Ok(result)
}

/// Enclose the entire chart rectangle, including curved multiplier edges.
fn parameter_box(chart: CoordinateChart, bounds: Box2) -> Result<ComplexInterval, String> {
    if !valid_box(bounds, true) {
        return Err("invalid chart box".into());
    }
    let z = ComplexInterval::new(
        Interval::new(exact(bounds[0][0]), exact(bounds[0][1])).map_err(|e| e.to_string())?,
        Interval::new(exact(bounds[1][0]), exact(bounds[1][1])).map_err(|e| e.to_string())?,
    );
    match chart {
        CoordinateChart::Cartesian => Ok(z),
        CoordinateChart::Multiplier => {
            if bounds[0][1] >= 1.0 {
                return Err("multiplier chart crosses its marked sheet".into());
            }
            z.mul(&ComplexInterval::integer(2).sub(&z))
                .div(&ComplexInterval::integer(4))
                .map_err(|e| e.to_string())
        }
    }
}

/// Require a representable exact midpoint so runtime partitions equal the
/// rational domains proved offline; never silently round a tile boundary.
fn midpoint(bounds: [f64; 2]) -> Result<f64, String> {
    let rational = (exact(bounds[0]) + exact(bounds[1])) / Rational::from_integer(2.into());
    let mid = rational.to_f64().ok_or("unrepresentable tile midpoint")?;
    if exact(mid) != rational || mid <= bounds[0] || mid >= bounds[1] {
        return Err("tile midpoint cannot be represented exactly in binary64".into());
    }
    Ok(mid)
}

fn quadrants(bounds: Box2) -> Result<[Box2; 4], String> {
    let x = midpoint(bounds[0])?;
    let y = midpoint(bounds[1])?;
    Ok([
        [[bounds[0][0], x], [bounds[1][0], y]],
        [[x, bounds[0][1]], [bounds[1][0], y]],
        [[bounds[0][0], x], [y, bounds[1][1]]],
        [[x, bounds[0][1]], [y, bounds[1][1]]],
    ])
}

fn edges(bounds: Box2) -> [Box2; 4] {
    [
        [bounds[0], [bounds[1][0]; 2]],
        [bounds[0], [bounds[1][1]; 2]],
        [[bounds[0][0]; 2], bounds[1]],
        [[bounds[0][1]; 2], bounds[1]],
    ]
}

struct Builder {
    artifact: AtlasArtifact,
    leaves: usize,
    // Repeated edges in neighboring leaves can reuse an exact value bound.
    edge_cache: HashMap<[u64; 4], (Rational, usize, usize)>,
}

impl Builder {
    fn certify_tile(&mut self, bounds: Box2) -> Result<(Rational, Vec<EdgeEvidence>), String> {
        let c = parameter_box(self.artifact.config.chart, bounds)?;
        validate_motion_domain(&c, self.artifact.config.motion_domain)
            .map_err(|e| e.to_string())?;
        let target = self.artifact.config.target();
        let mut upper = Rational::one();
        let mut evidence = Vec::new();
        let mut attempted = 0;
        for (edge, initial) in edges(bounds).into_iter().enumerate() {
            let mut stack = vec![(initial, 0)];
            while let Some((segment, depth)) = stack.pop() {
                if attempted >= self.artifact.config.max_boundary_segments {
                    return Err("continuous boundary cover exceeded its segment budget".into());
                }
                attempted += 1;
                let key = [
                    segment[0][0].to_bits(),
                    segment[0][1].to_bits(),
                    segment[1][0].to_bits(),
                    segment[1][1].to_bits(),
                ];
                let mut accepted = self.edge_cache.get(&key).cloned();
                let mut reason = "boundary value tolerance not met".to_string();
                if accepted.is_none() {
                    let parameter = parameter_box(self.artifact.config.chart, segment)?;
                    self.artifact.certificate_calls += 1;
                    match certify_with_method(
                        &parameter,
                        &target,
                        self.artifact.config.budget(),
                        self.artifact.config.enclosure_method,
                    ) {
                        Ok(result) => {
                            self.artifact.evaluated_prefixes += result.evaluated_prefixes;
                            if result.termination == Termination::Certified
                                && result.upper <= target
                            {
                                accepted = Some((
                                    result.upper,
                                    result.evaluated_prefixes,
                                    result.max_depth,
                                ));
                            } else if result.termination == Termination::BaselineExceedsTolerance {
                                return Err("a genuine Julia response exceeds the analytic-factor tolerance".into());
                            } else {
                                reason = format!("boundary search {:?}", result.termination);
                            }
                        }
                        Err(error) => reason = error.to_string(),
                    }
                }
                if let Some((bound, prefixes, address_depth)) = accepted {
                    self.edge_cache
                        .insert(key, (bound.clone(), prefixes, address_depth));
                    upper = upper.max(bound.clone());
                    evidence.push(EdgeEvidence {
                        edge,
                        bounds: segment,
                        residual_upper_exact: bound.to_string(),
                        evaluated_prefixes: prefixes,
                        address_depth,
                    });
                } else {
                    if depth >= self.artifact.config.max_boundary_depth {
                        return Err(reason);
                    }
                    let axis = if edge < 2 { 0 } else { 1 };
                    let mid = midpoint(segment[axis])?;
                    let mut left = segment;
                    let mut right = segment;
                    left[axis][1] = mid;
                    right[axis][0] = mid;
                    stack.push((right, depth + 1));
                    stack.push((left, depth + 1));
                }
            }
        }
        Ok((upper, evidence))
    }

    fn build_tiles(&mut self, bounds: Box2) {
        self.artifact.nodes.push(Node {
            bounds,
            depth: 0,
            kind: NodeKind::Unresolved {
                reason: "not evaluated".into(),
            },
        });
        let mut queue = RefinementQueue::new(self.artifact.config.refinement_order);
        queue.push_root(0);
        while let Some(id) = queue.pop() {
            let bounds = self.artifact.nodes[id].bounds;
            let depth = self.artifact.nodes[id].depth;
            match self.certify_tile(bounds) {
                Ok((upper, boundary)) => {
                    self.artifact.nodes[id].kind = NodeKind::Accepted {
                        residual_upper_exact: upper.to_string(),
                        boundary,
                    };
                }
                Err(reason) => {
                    self.artifact.nodes[id].kind = NodeKind::Unresolved { reason };
                    if depth < self.artifact.config.max_tile_depth
                        && self.leaves + 3 <= self.artifact.config.max_leaves
                    {
                        if let Ok(boxes) = quadrants(bounds) {
                            self.leaves += 3;
                            let children = boxes.map(|bounds| {
                                let child = self.artifact.nodes.len();
                                self.artifact.nodes.push(Node {
                                    bounds,
                                    depth: depth + 1,
                                    kind: NodeKind::Unresolved {
                                        reason: "not evaluated".into(),
                                    },
                                });
                                child
                            });
                            self.artifact.nodes[id].kind = NodeKind::Split { children };
                            queue.push_children(children, depth + 1);
                        }
                    }
                }
            }
        }
    }
}

impl AtlasArtifact {
    /// Offline construction. No fitting, address search, or interval allocation
    /// is performed by the returned prepared runtime evaluator.
    pub fn build(config: BuildConfig) -> Result<(Self, PreparedAtlas), String> {
        config.validate()?;
        let root = config.bounds;
        let mut builder = Builder {
            artifact: Self {
                version: ATLAS_VERSION.into(),
                config,
                nodes: Vec::new(),
                certificate_calls: 0,
                evaluated_prefixes: 0,
            },
            leaves: 1,
            edge_cache: HashMap::new(),
        };
        builder.build_tiles(root);
        let artifact = builder.artifact;
        let prepared = artifact.prepare(false)?;
        Ok((artifact, prepared))
    }

    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| e.to_string())
    }

    /// Recheck topology, domain, full boundary coverage and every accepted
    /// segment with exact arithmetic. A serialized "accepted" flag is not trusted.
    pub fn verify_and_load(json: &str) -> Result<(Self, PreparedAtlas), String> {
        let artifact: Self = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let prepared = artifact.prepare(true)?;
        Ok((artifact, prepared))
    }

    pub fn statistics(&self) -> AtlasStatistics {
        let area_fraction = |b: Box2| {
            ((b[0][1] - b[0][0]) / (self.config.bounds[0][1] - self.config.bounds[0][0]))
                * ((b[1][1] - b[1][0]) / (self.config.bounds[1][1] - self.config.bounds[1][0]))
        };
        let mut stats = AtlasStatistics {
            nodes: self.nodes.len(),
            accepted_leaves: 0,
            unresolved_leaves: 0,
            accepted_chart_area_fraction: 0.0,
            deepest_leaf: 0,
            accepted_boundary_segments: 0,
            certificate_calls: self.certificate_calls,
            evaluated_prefixes: self.evaluated_prefixes,
            largest_residual_upper: None,
            smallest_accepted_chart_width: None,
            largest_accepted_chart_width: None,
        };
        for node in &self.nodes {
            match &node.kind {
                NodeKind::Accepted {
                    residual_upper_exact,
                    boundary,
                } => {
                    stats.accepted_leaves += 1;
                    stats.accepted_chart_area_fraction += area_fraction(node.bounds);
                    stats.accepted_boundary_segments += boundary.len();
                    stats.deepest_leaf = stats.deepest_leaf.max(node.depth);
                    let width = (node.bounds[0][1] - node.bounds[0][0])
                        .max(node.bounds[1][1] - node.bounds[1][0]);
                    stats.smallest_accepted_chart_width = Some(
                        stats
                            .smallest_accepted_chart_width
                            .map_or(width, |v| v.min(width)),
                    );
                    stats.largest_accepted_chart_width = Some(
                        stats
                            .largest_accepted_chart_width
                            .map_or(width, |v| v.max(width)),
                    );
                    if let Ok(r) = residual_upper_exact.parse::<Rational>() {
                        if let Ok(u) = rational_upper(&r) {
                            stats.largest_residual_upper =
                                Some(stats.largest_residual_upper.map_or(u, |v| v.max(u)));
                        }
                    }
                }
                NodeKind::Unresolved { .. } => {
                    stats.unresolved_leaves += 1;
                    stats.deepest_leaf = stats.deepest_leaf.max(node.depth);
                }
                NodeKind::Split { .. } => {}
            }
        }
        stats
    }

    fn prepare(&self, replay: bool) -> Result<PreparedAtlas, String> {
        self.config.validate()?;
        let legacy = self.version == LEGACY_ATLAS_VERSION;
        let previous = self.version == PREVIOUS_ATLAS_VERSION;
        if (self.version != ATLAS_VERSION && !legacy && !previous)
            || self.nodes.is_empty()
            || self.nodes.len() > self.config.max_leaves * 2
            || (legacy
                && (self.config.enclosure_method != EnclosureMethod::Box
                    || self.config.refinement_order != RefinementOrder::DepthFirst
                    || self.config.motion_domain != MotionDomainGuard::CommonDisk))
            || (previous
                && (self.config.enclosure_method == EnclosureMethod::CauchyBox
                    || self.config.motion_domain == MotionDomainGuard::TrappingDisks))
        {
            return Err("invalid atlas version or node count".into());
        }
        let mut visited = vec![false; self.nodes.len()];
        let mut nodes = vec![
            PreparedNode {
                bounds: [[0.0; 2]; 2],
                kind: PreparedKind::Unresolved
            };
            self.nodes.len()
        ];
        self.check_node(0, self.config.bounds, 0, replay, &mut visited, &mut nodes)?;
        if visited.iter().any(|v| !v) {
            return Err("unreachable atlas node".into());
        }
        if self
            .nodes
            .iter()
            .filter(|node| !matches!(node.kind, NodeKind::Split { .. }))
            .count()
            > self.config.max_leaves
        {
            return Err("atlas exceeds its leaf budget".into());
        }
        Ok(PreparedAtlas {
            chart: self.config.chart,
            nodes: nodes.into_boxed_slice(),
        })
    }

    fn check_node(
        &self,
        id: usize,
        expected: Box2,
        depth: usize,
        replay: bool,
        visited: &mut [bool],
        prepared: &mut [PreparedNode],
    ) -> Result<(), String> {
        let node = self.nodes.get(id).ok_or("invalid child index")?;
        if visited[id]
            || node.bounds != expected
            || node.depth != depth
            || depth > self.config.max_tile_depth
        {
            return Err("atlas is not a complete disjoint quadtree partition".into());
        }
        visited[id] = true;
        let kind = match &node.kind {
            NodeKind::Unresolved { .. } => PreparedKind::Unresolved,
            NodeKind::Split { children } => {
                let boxes = quadrants(node.bounds)?;
                for i in 0..4 {
                    self.check_node(children[i], boxes[i], depth + 1, replay, visited, prepared)?;
                }
                PreparedKind::Split(*children)
            }
            NodeKind::Accepted {
                residual_upper_exact,
                boundary,
            } => {
                let upper: Rational = residual_upper_exact
                    .parse()
                    .map_err(|_| "invalid residual bound")?;
                if upper < Rational::one()
                    || upper > self.config.target()
                    || boundary.len() > self.config.max_boundary_segments
                {
                    return Err("accepted tile exceeds its value tolerance".into());
                }
                validate_motion_domain(
                    &parameter_box(self.config.chart, node.bounds)?,
                    self.config.motion_domain,
                )
                .map_err(|e| e.to_string())?;
                for (edge, whole) in edges(node.bounds).into_iter().enumerate() {
                    let axis = if edge < 2 { 0 } else { 1 };
                    let fixed = 1 - axis;
                    let mut pieces: Vec<_> = boundary.iter().filter(|p| p.edge == edge).collect();
                    pieces.sort_by(|a, b| a.bounds[axis][0].total_cmp(&b.bounds[axis][0]));
                    let mut next = whole[axis][0];
                    for piece in pieces {
                        if !valid_box(piece.bounds, true)
                            || piece.bounds[fixed] != whole[fixed]
                            || piece.bounds[axis][0] != next
                            || piece.bounds[axis][1] <= next
                            || piece.bounds[axis][1] > whole[axis][1]
                        {
                            return Err(
                                "boundary evidence has a gap, overlap, or invalid segment".into()
                            );
                        }
                        next = piece.bounds[axis][1];
                        let bound: Rational = piece
                            .residual_upper_exact
                            .parse()
                            .map_err(|_| "invalid edge bound")?;
                        if bound < Rational::one() || bound > upper {
                            return Err("invalid edge residual bound".into());
                        }
                        if replay {
                            let checked = certify_with_method(
                                &parameter_box(self.config.chart, piece.bounds)?,
                                // Replay the original search choices. Taylor work and
                                // prefix priority can depend on the acceptance target.
                                // The stored tighter bound is checked independently below.
                                &self.config.target(),
                                self.config.budget(),
                                self.config.enclosure_method,
                            )
                            .map_err(|e| e.to_string())?;
                            if checked.termination != Termination::Certified
                                || checked.upper > bound
                            {
                                return Err("boundary certificate replay did not establish its claimed bound".into());
                            }
                        }
                    }
                    if next != whole[axis][1] {
                        return Err("incomplete continuous boundary cover".into());
                    }
                }
                if boundary.iter().any(|p| p.edge > 3) {
                    return Err("invalid boundary edge identifier".into());
                }
                PreparedKind::Accepted(rational_upper(&upper)?)
            }
        };
        prepared[id] = PreparedNode {
            bounds: node.bounds,
            kind,
        };
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum PreparedKind {
    Accepted(f64),
    Unresolved,
    Split([usize; 4]),
}
#[derive(Clone, Copy)]
struct PreparedNode {
    bounds: Box2,
    kind: PreparedKind,
}

/// Immutable runtime representation. Only bounds, tree indices and one scalar
/// error bound per accepted tile survive preparation; proof transcripts stay offline.
pub struct PreparedAtlas {
    chart: CoordinateChart,
    nodes: Box<[PreparedNode]>,
}

#[derive(Clone, Copy, Debug)]
pub struct AtlasSample {
    pub jet: SensitivityJet,
    /// Mathematical k/|B| envelope. Binary64 evaluation error is not included.
    pub residual_upper: f64,
    pub intersected_tiles: usize,
}

impl PreparedAtlas {
    pub fn runtime_bytes(&self) -> usize {
        std::mem::size_of_val(self.nodes.as_ref()) + std::mem::size_of::<Self>()
    }
    pub fn provider_version(&self) -> &'static str {
        ATLAS_VERSION
    }

    pub fn query(&self, c: Complex64) -> Result<AtlasSample, &'static str> {
        let coordinates = membership::coordinate_box(c, self.chart)?;
        let root = self.nodes[0].bounds;
        if (0..2).any(|a| coordinates[a][0] < root[a][0] || coordinates[a][1] > root[a][1]) {
            return Err("query is outside the certified atlas domain");
        }
        let mut upper: f64 = 1.0;
        let mut leaves = 0;
        self.cover_query(0, coordinates, &mut upper, &mut leaves)?;
        if leaves == 0 {
            return Err("query has no certified tile");
        }
        Ok(AtlasSample {
            jet: exterior_preimage_jet(c)?,
            residual_upper: upper,
            intersected_tiles: leaves,
        })
    }

    fn cover_query(
        &self,
        id: usize,
        coordinates: Box2,
        upper: &mut f64,
        leaves: &mut usize,
    ) -> Result<(), &'static str> {
        let node = &self.nodes[id];
        if (0..2)
            .any(|a| coordinates[a][1] < node.bounds[a][0] || coordinates[a][0] > node.bounds[a][1])
        {
            return Ok(());
        }
        match node.kind {
            PreparedKind::Accepted(bound) => {
                *upper = upper.max(bound);
                *leaves += 1;
                Ok(())
            }
            PreparedKind::Unresolved => Err("query intersects an unresolved atlas tile"),
            PreparedKind::Split(children) => {
                for child in children {
                    self.cover_query(child, coordinates, upper, leaves)?;
                }
                Ok(())
            }
        }
    }
}
