//! Authoring coordinates for the existing intrinsic Map control polygon.
//!
//! Scale and Twist are persisted here; the complex points produced by
//! `to_map_path` are a derived solver chart. The intrinsic Map metric and
//! control-polygon construction remain unchanged. In particular, the compiler
//! never substitutes a Euclidean spline in these observable coordinates.
use crate::project_map_path::{MapControlPoint, MapGeometry, MapNode, MapPath, VERSION_V3};
use crate::project_scale_twist::{self, CHART_VERSION};
use crate::project_transport::AutomationClock;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const VERSION: &str = "scale-twist-map-path/1";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScaleTwistPath {
    pub version: String,
    pub chart: String,
    pub time_coordinate: AutomationClock,
    pub geometry: MapGeometry,
    pub nodes: Vec<ScaleTwistNode>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScaleTwistNode {
    pub id: String,
    pub time: f64,
    pub scale_twist: [f64; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incoming: Option<ScaleTwistControlPoint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outgoing: Option<ScaleTwistControlPoint>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScaleTwistControlPoint {
    pub time: f64,
    pub scale_twist: [f64; 2],
}

impl ScaleTwistPath {
    pub fn constant(c: [f64; 2]) -> Result<Self, String> {
        Self::from_map_path(&MapPath::constant_bezier(c))
    }

    pub fn to_map_path(&self) -> Result<MapPath, String> {
        if self.version != VERSION || self.chart != CHART_VERSION {
            return Err("unsupported Scale/Twist path version or marked coordinate chart".into());
        }
        fn control(h: &ScaleTwistControlPoint) -> Result<MapControlPoint, String> {
            Ok(MapControlPoint {
                time: h.time,
                c: project_scale_twist::to_complex(h.scale_twist)?,
            })
        }
        Ok(MapPath {
            version: VERSION_V3.into(),
            time_coordinate: self.time_coordinate,
            geometry: self.geometry.clone(),
            nodes: self
                .nodes
                .iter()
                .map(|node| {
                    Ok(MapNode {
                        id: node.id.clone(),
                        time: node.time,
                        c: project_scale_twist::to_complex(node.scale_twist)
                            .map_err(|e| format!("Scale/Twist node {}: {e}", node.id))?,
                        jets: None,
                        incoming: node.incoming.as_ref().map(control).transpose()?,
                        outgoing: node.outgoing.as_ref().map(control).transpose()?,
                    })
                })
                .collect::<Result<_, String>>()?,
        })
    }

    pub fn validate_shape(&self, duration: f64) -> Result<(), String> {
        self.to_map_path()?.validate_shape(duration)
    }

    /// Explicit coordinate conversion, never a file-load migration. Numerical
    /// inverse conversion may round c by a few ULPs; the solver model is kept.
    pub fn from_map_path(path: &MapPath) -> Result<Self, String> {
        Self::from_map_path_preserving(path, None)
    }

    /// Retain original observable values whenever the derived complex point
    /// is unchanged. Retiming and unrelated edits must not repeatedly round
    /// trip persisted coordinates through logarithms and exponentials.
    pub fn from_map_path_preserving(
        path: &MapPath,
        previous: Option<&Self>,
    ) -> Result<Self, String> {
        Self::from_map_path_with_hints(path, previous, &[])
    }

    /// A new anchor or a collapsed control may duplicate an existing solver
    /// point. It must receive that point's original authoring coordinates,
    /// including explicit edits made in the current transaction, to retain
    /// exact constants and zero jets despite nonlinear floating-point roundoff.
    pub(crate) fn from_map_path_with_hints(
        path: &MapPath,
        previous: Option<&Self>,
        hints: &[[f64; 2]],
    ) -> Result<Self, String> {
        if path.version != VERSION_V3 || path.nodes.iter().any(|n| n.jets.is_some()) {
            return Err(
                "Scale/Twist coordinates require the intrinsic Map control-point representation"
                    .into(),
            );
        }
        let mut known = BTreeMap::new();
        let mut old_nodes = BTreeMap::new();
        if let Some(previous) = previous {
            for node in &previous.nodes {
                old_nodes.insert(node.id.as_str(), node);
                for w in std::iter::once(node.scale_twist).chain(
                    [&node.incoming, &node.outgoing]
                        .into_iter()
                        .flatten()
                        .map(|h| h.scale_twist),
                ) {
                    known
                        .entry(project_scale_twist::to_complex(w)?.map(f64::to_bits))
                        .or_insert(w);
                }
            }
        }
        for &w in hints {
            known.insert(project_scale_twist::to_complex(w)?.map(f64::to_bits), w);
        }
        fn coordinates(
            c: [f64; 2],
            old: Option<[f64; 2]>,
            known: &BTreeMap<[u64; 2], [f64; 2]>,
        ) -> Result<[f64; 2], String> {
            if let Some(old) = old {
                if project_scale_twist::to_complex(old)? == c {
                    return Ok(old);
                }
            }
            if let Some(w) = known.get(&c.map(f64::to_bits)) {
                return Ok(*w);
            }
            project_scale_twist::to_coordinates(c)
        }
        fn control(
            value: &MapControlPoint,
            previous: Option<&ScaleTwistControlPoint>,
            known: &BTreeMap<[u64; 2], [f64; 2]>,
        ) -> Result<ScaleTwistControlPoint, String> {
            Ok(ScaleTwistControlPoint {
                time: value.time,
                scale_twist: coordinates(value.c, previous.map(|p| p.scale_twist), known)?,
            })
        }
        let nodes = path
            .nodes
            .iter()
            .map(|node| {
                let old = old_nodes.get(node.id.as_str()).copied();
                Ok(ScaleTwistNode {
                    id: node.id.clone(),
                    time: node.time,
                    scale_twist: coordinates(node.c, old.map(|n| n.scale_twist), &known)?,
                    incoming: node
                        .incoming
                        .as_ref()
                        .map(|h| control(h, old.and_then(|n| n.incoming.as_ref()), &known))
                        .transpose()?,
                    outgoing: node
                        .outgoing
                        .as_ref()
                        .map(|h| control(h, old.and_then(|n| n.outgoing.as_ref()), &known))
                        .transpose()?,
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            version: VERSION.into(),
            chart: CHART_VERSION.into(),
            time_coordinate: path.time_coordinate,
            geometry: path.geometry.clone(),
            nodes,
        })
    }
}
