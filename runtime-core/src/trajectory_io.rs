//! Shared versioned trajectory interchange. Bindings do not interpret motion.

use crate::trajectory::{Jet, TrajectoryKnot, TrajectoryScore, TRAJECTORY_VERSION};
use serde::{Deserialize, Serialize};

/// One paired Cartesian seed trajectory with a single clock and full knot jets.
/// This is an execution document, not a replacement for the editor's automation
/// schema, a Scale/Twist authoring chart, or a metric route planner.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryDocument {
    pub version: String,
    pub knots: Vec<TrajectoryKnot>,
}

impl TrajectoryDocument {
    pub fn compile(self) -> Result<TrajectoryScore, &'static str> {
        if self.version != TRAJECTORY_VERSION {
            return Err("unsupported trajectory version");
        }
        TrajectoryScore::new(self.knots)
    }
}

pub fn decode_score(json: &str) -> Result<TrajectoryScore, String> {
    let document: TrajectoryDocument = serde_json::from_str(json).map_err(|e| e.to_string())?;
    document.compile().map_err(str::to_owned)
}

/// Shared binding layout: position, velocity, acceleration, jerk, each x then y.
pub fn jet_values(jet: Jet) -> [f64; 8] {
    [
        jet.position[0],
        jet.position[1],
        jet.velocity[0],
        jet.velocity[1],
        jet.acceleration[0],
        jet.acceleration[1],
        jet.jerk[0],
        jet.jerk[1],
    ]
}

pub fn position_pair(values: &[f64]) -> Result<[f64; 2], &'static str> {
    values
        .try_into()
        .map_err(|_| "a trajectory position must have two components")
}
