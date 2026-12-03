//! Bounded, explicitly marked inverse branches for native choreography.
//!
//! The initial parameter and a sign word specify every ancestor. Never
//! infer identity from a rounded endpoint or from the last rendered frame.
//! For this first increment, the entire disk around the initialization must
//! satisfy a conservative local branch test. This avoids replay-dependent
//! choices and is intentionally narrower than multi-chart continuation.
//!
//! The disk inequalities follow from the noncritical square-root germs
//! investigated in #324. The f64 padding below is an operational margin,
//! not an outward-rounded numerical certificate or renderer error bound.

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::project_landmark_camera::{self as camera, Landmark};

pub const MAX_DEPTH: u8 = 12;
pub const MAX_CANDIDATES: usize = 40;
const MIN_MARKER_DISTANCE_PX: f64 = 20.0;
const MAX_VIEWPORT: u32 = 8192;
const MAX_COORDINATE: f64 = 1.0e6;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InverseBranch {
    pub anchor: Landmark,
    pub initial_c: [f64; 2],
    pub depth: u8,
    /// Bit i selects the negative principal root at initialization on
    /// inverse level i+1. The principal root on the negative real cut has
    /// positive imaginary part, independent of signed zero. Low bits first;
    /// unused high bits must be zero.
    pub word: u16,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InverseSample {
    pub position: [f64; 2],
    pub max_residual: f64,
    /// Numerical estimate of the displacement from initialization, not
    /// an estimate of the position error of the current root.
    pub displacement_bound: f64,
}

fn complex(p: [f64; 2]) -> Complex64 {
    Complex64::new(p[0], p[1])
}

fn pair(z: Complex64) -> [f64; 2] {
    [z.re, z.im]
}

/// JSON/browser round-trips do not preserve the sign of zero. Define the
/// initialization cut explicitly instead of inheriting an extra identity
/// bit from num_complex's IEEE signed-zero square-root convention.
pub(crate) fn principal_root(z: Complex64) -> Complex64 {
    Complex64::new(
        if z.re == 0.0 { 0.0 } else { z.re },
        if z.im == 0.0 { 0.0 } else { z.im },
    ).sqrt()
}

fn supported(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
        && z.re.abs() <= MAX_COORDINATE && z.im.abs() <= MAX_COORDINATE
}

fn padding(scale: f64) -> f64 {
    1.0e-12 * (1.0 + scale)
}

/// If a² is the central radicand and its perturbation is at most d,
/// d < |a|² keeps a continuous square-root branch over the disk.
/// Re(sqrt(1 + delta/a²)) >= sqrt(1 - d/|a|²) gives the denominator
/// below. Use a stricter half-radius condition and numerical padding.
pub(crate) fn root_motion(a: Complex64, d: f64) -> Result<f64, String> {
    let pad = padding(a.norm() + d);
    let n = a.norm() - pad;
    let d = d + pad;
    if !n.is_finite() || n <= 0.0 || !d.is_finite() || d < 0.0
        || d >= 0.5 * n * n
    {
        return Err("inverse branch local disk is inconclusive near a critical root".into());
    }
    let bound = d / (n * (1.0 + (1.0 - d / (n * n)).sqrt())) + pad;
    if !bound.is_finite() {
        return Err("inverse branch displacement bound is nonfinite".into());
    }
    Ok(bound)
}

impl InverseBranch {
    pub fn label(self) -> String {
        let anchor = if self.anchor == Landmark::MarkedFixedPoint { "Marked" } else { "Other" };
        let signs: String = (0..self.depth.min(MAX_DEPTH))
            .map(|i| if self.word & (1u16 << i) == 0 { '+' } else { '-' })
            .collect();
        format!("{anchor} inverse {} ({signs})", self.depth)
    }

    pub fn key(self) -> String {
        let anchor = if self.anchor == Landmark::MarkedFixedPoint { "marked" } else { "other" };
        format!("inverse:{anchor}:{}:{:x}", self.depth, self.word)
    }

    pub fn sample(self, c: [f64; 2]) -> Result<InverseSample, String> {
        if !matches!(self.anchor, Landmark::MarkedFixedPoint | Landmark::OtherFixedPoint)
            || !(1..=MAX_DEPTH).contains(&self.depth)
            || self.word >= (1u16 << self.depth)
        {
            return Err("invalid inverse landmark anchor, depth or sign word".into());
        }
        let c0 = complex(self.initial_c);
        let c = complex(c);
        if !supported(c0) || !supported(c) {
            return Err("invalid inverse landmark parameter".into());
        }
        let r = (c - c0).norm() + padding(c0.norm() + c.norm());
        // Avoid the global principal fixed-point cut on the whole local disk.
        let clearance = if c0.re >= 0.25 { c0.im.abs() }
            else { (c0 - Complex64::new(0.25, 0.0)).norm() };
        if r >= clearance {
            return Err("inverse landmark disk reaches the fixed-point branch cut".into());
        }
        let mut a = complex(self.anchor.sample(self.initial_c)?.position);
        let mut b = complex(self.anchor.sample(pair(c))?.position);
        let discriminant_root = Complex64::new(1.0, 0.0) - 2.0 * a;
        let mut motion = 0.5 * root_motion(discriminant_root, 4.0 * r)?;
        // Keep the marked chart and the selected anchor repelling throughout
        // the disk; the competing fixed point uses the same discriminant.
        let marked = if self.anchor == Landmark::MarkedFixedPoint { a } else { 1.0 - a };
        if (2.0 * a).norm() - 2.0 * motion <= 1.0 + padding(a.norm())
            || (2.0 * marked).norm() - 2.0 * motion <= 1.0 + padding(marked.norm())
        {
            return Err("inverse landmark disk cannot retain a repelling anchor".into());
        }
        if (a - b).norm() > motion {
            return Err("fixed-point motion exceeded the local inverse landmark guard".into());
        }
        let mut max_residual = (b * b + c - b).norm();
        for i in 0..self.depth {
            let parent_a = a;
            let parent_b = b;
            let principal = principal_root(parent_a - c0);
            a = if self.word & (1u16 << i) == 0 { principal } else { -principal };
            motion = root_motion(a, motion + r)?;
            // The valid disk excludes zero and places the desired root in
            // the open half-plane centered on a. Select relative to the
            // initialized ancestor, not to a previous time sample.
            let root = principal_root(parent_b - c);
            b = if (root - a).norm() <= (root + a).norm() { root } else { -root };
            let residual = (b * b + c - parent_b).norm();
            if !supported(a) || !supported(b)
                || (a - b).norm() > motion
                || residual > padding(b.norm_sqr() + c.norm() + parent_b.norm())
            {
                return Err(format!("inverse landmark root failed the numerical guard at level {}", i + 1));
            }
            max_residual = max_residual.max(residual);
        }
        Ok(InverseSample { position: pair(b), max_residual, displacement_bound: motion })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InverseCandidate {
    pub id: String,
    pub label: String,
    pub branch: InverseBranch,
    pub position: [f64; 2],
    pub viewport_offset: [f64; 2],
    pub max_residual: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InverseCatalog {
    pub depth_limit: u8,
    pub examined: usize,
    pub visible_before_dedup: usize,
    pub candidates: Vec<InverseCandidate>,
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Search the complete bounded nontrivial inverse tree of each fixed point.
/// A failed prefix cannot support its descendants under this local guard.
/// Do not prune offscreen parents: they can have visible children. The
/// viewport and marker density determine presentation, not branch identity.
pub fn catalog(c: [f64; 2], center: [f64; 2], zoom: f64, rotation: f64,
    width: u32, height: u32) -> Result<InverseCatalog, String>
{
    if width == 0 || height == 0 || width > MAX_VIEWPORT || height > MAX_VIEWPORT
        || !zoom.is_finite() || zoom <= 0.0
    {
        return Err("invalid inverse landmark catalog viewport".into());
    }
    let base = camera::candidates(c, center, zoom, rotation)?;
    let min = f64::from(width.min(height));
    let inside = |p: [f64; 2]| {
        p[0].abs() * min <= 0.5 * f64::from(width)
            && p[1].abs() * min <= 0.5 * f64::from(height)
    };
    let depth_limit = (4 + zoom.max(1.0).log2().floor().min(f64::from(MAX_DEPTH)) as u8).min(MAX_DEPTH);
    let mut examined = 0;
    let mut frontier = Vec::new();
    for anchor in [Landmark::MarkedFixedPoint, Landmark::OtherFixedPoint] {
        if let Ok(p) = anchor.sample(c) {
            // The first nontrivial preimage is -p. Omit the fixed-point
            // self-loop, which would duplicate whole subtrees.
            let p = complex(p.position);
            let principal = principal_root(p - complex(c));
            let word = u16::from((principal + p).norm() > (principal - p).norm());
            let branch = InverseBranch { anchor, initial_c: c, depth: 1, word };
            examined += 1;
            if branch.sample(c).is_ok() {
                frontier.push(branch);
            }
        }
    }
    let mut visible = Vec::new();
    for depth in 2..=depth_limit {
        let mut next = Vec::new();
        for parent in frontier {
            for sign in [0u16, 1u16] {
                let branch = InverseBranch { depth, word: parent.word | (sign << (depth - 1)), ..parent };
                examined += 1;
                let sample = match branch.sample(c) {
                    Ok(s) => s,
                    Err(_) => continue,
                };
                next.push(branch);
                let viewport_offset = camera::viewport_offset(sample.position, center, zoom, rotation)?;
                if inside(viewport_offset) {
                    visible.push(InverseCandidate {
                        id: branch.key(), label: branch.label(), branch,
                        position: sample.position, viewport_offset,
                        max_residual: sample.max_residual,
                    });
                }
            }
        }
        frontier = next;
    }
    let visible_before_dedup = visible.len();
    let centrality = |candidate: &InverseCandidate| distance(candidate.viewport_offset, [0.0, 0.0]);
    // Favor simpler identities when two points are visually indistinguishable.
    // Within a depth, favor points near the current center.
    visible.sort_by(|a,b| a.branch.depth.cmp(&b.branch.depth)
        .then_with(|| centrality(a).total_cmp(&centrality(b)))
        .then_with(|| a.id.cmp(&b.id)));
    let mut occupied: Vec<_> = base.into_iter().filter(|c| inside(c.viewport_offset))
        .map(|c| c.viewport_offset).collect();
    let mut candidates = Vec::new();
    for candidate in visible {
        if occupied.iter().any(|p| distance(*p, candidate.viewport_offset) * min < MIN_MARKER_DISTANCE_PX) {
            continue;
        }
        occupied.push(candidate.viewport_offset);
        candidates.push(candidate);
    }
    candidates.sort_by(|a,b| centrality(a).total_cmp(&centrality(b))
        .then_with(|| a.branch.depth.cmp(&b.branch.depth)).then_with(|| a.id.cmp(&b.id)));
    candidates.truncate(MAX_CANDIDATES);
    Ok(InverseCatalog { depth_limit, examined, visible_before_dedup, candidates })
}
