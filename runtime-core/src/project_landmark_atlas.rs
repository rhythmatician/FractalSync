//! Moving local charts for a selected inverse-chain identity.
//!
//! The provider supplies the actual parameter curve and an enclosure radius
//! about its left endpoint over each closed time interval. A sample-only
//! provider is not sufficient. A polygonal provider is valid only if that
//! interpolation is explicitly the intended path.
//!
//! Local disk guards reuse the inverse-landmark operational f64 margins.
//! They are not outward-certified arithmetic. The atlas is derived from an
//! immutable trajectory; it must never be reused for edited inputs.
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};

use crate::project_inverse_landmark::{principal_root, root_motion, InverseBranch};
use crate::project_landmark_camera::Landmark;

pub const MAX_DEPTH: u16 = 255;
pub const WORD_BYTES: usize = 32;
pub const MAX_CHARTS: usize = 250_000;
const MAX_SPLIT_DEPTH: u8 = 52;
const MAX_COORDINATE: f64 = 1.0e6;

fn complex(p: [f64; 2]) -> C { C::new(p[0], p[1]) }
fn pair(z: C) -> [f64; 2] { [z.re, z.im] }
fn finite(z: C) -> bool {
    z.re.is_finite() && z.im.is_finite()
        && z.re.abs() <= MAX_COORDINATE && z.im.abs() <= MAX_COORDINATE
}
fn pad(x: f64) -> f64 { 1e-12 * (1.0 + x) }

/// One fixed-point sign bit followed by one bit per inverse level,
/// low bit first. The fixed point is (1 +/- sqrt(1-4c))/2.
/// Unused bits must be zero. Negative-real square roots use the
/// positive-imaginary principal root, independent of signed zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BranchWord {
    pub depth: u16,
    pub bits: [u8; WORD_BYTES],
}
impl BranchWord {
    pub fn empty(depth: u16) -> Result<Self, String> {
        if depth == 0 || depth > MAX_DEPTH { return Err("invalid moving landmark depth".into()); }
        Ok(Self { depth, bits: [0; WORD_BYTES] })
    }
    fn bit(self, i: usize) -> bool { self.bits[i / 8] & (1 << (i % 8)) != 0 }
    fn set(&mut self, i: usize, negative: bool) {
        if negative { self.bits[i / 8] |= 1 << (i % 8); }
    }
    pub fn validate(self) -> Result<(), String> {
        Self::empty(self.depth)?;
        if (usize::from(self.depth) + 1..WORD_BYTES * 8).any(|i| self.bit(i)) {
            return Err("nonzero unused moving landmark word bits".into());
        }
        Ok(())
    }
    pub fn used_bytes(self) -> usize { (usize::from(self.depth) + 1).div_ceil(8) }

    /// Decode from the anchor forward through the inverse chain. No rounded
    /// deepest endpoint is used to reconstruct an ancestor.
    pub fn decode(self, c: [f64; 2]) -> Result<Vec<C>, String> {
        self.validate()?;
        let c = complex(c);
        if !finite(c) { return Err("invalid moving landmark parameter".into()); }
        let mut p = fixed(c, self.bit(0));
        if !finite(p) || 2.0 * p.norm() <= 1.0 + pad(p.norm()) {
            return Err("moving landmark anchor is not strictly repelling".into());
        }
        if (p*p+c-p).norm()>pad(p.norm_sqr()+c.norm()+p.norm()) {return Err("invalid moving fixed-point residual".into());}
        let mut levels = vec![p];
        for i in 1..=usize::from(self.depth) {
            let parent = p;
            let r = principal_root(parent - c);
            p = if self.bit(i) { -r } else { r };
            if !finite(p) || p.norm() <= pad(p.norm()) ||
                (p*p+c-parent).norm() > pad(p.norm_sqr()+c.norm()+parent.norm()) {
                return Err(format!("invalid moving inverse root at level {i}"));
            }
            levels.push(p);
        }
        Ok(levels)
    }

    /// Explicit complete-state import, not automatic visual reacquisition.
    /// Encode relative to reconstructed parents and reject an inconsistent
    /// supplied ancestor, even if its deepest point happens to agree.
    pub fn encode(c: [f64; 2], levels: &[C]) -> Result<Self, String> {
        let depth = levels.len().checked_sub(1).and_then(|n| u16::try_from(n).ok())
            .ok_or("invalid moving landmark chain length")?;
        let mut word = Self::empty(depth)?;
        let c = complex(c);
        if !finite(c) || levels.iter().any(|p| !finite(*p)) { return Err("nonfinite chain".into()); }
        let (negative, mut p) = choose(fixed(c, false), fixed(c, true), levels[0])?;
        word.set(0, negative);
        if (p-levels[0]).norm() > pad(p.norm()) { return Err("supplied anchor mismatch".into()); }
        for (i, &previous) in levels.iter().enumerate().skip(1) {
            let r = principal_root(p-c);
            let (negative, selected) = choose(r, -r, previous)?;
            word.set(i, negative);
            p = selected;
            if (p-previous).norm() > pad(p.norm()) {
                return Err(format!("supplied inverse chain mismatch at level {i}"));
            }
        }
        word.decode(pair(c))?;
        Ok(word)
    }
}

fn fixed(c: C, negative: bool) -> C {
    let r = principal_root(C::new(1.0, 0.0)-4.0*c);
    (C::new(1.0,0.0)+if negative {-r} else {r})*0.5
}
fn choose(a: C, b: C, old: C) -> Result<(bool,C),String> {
    let da=(a-old).norm();
    let db=(b-old).norm();
    if !da.is_finite() || !db.is_finite() || (da-db).abs() <= pad(da+db) {
        return Err("ambiguous moving landmark branch".into());
    }
    Ok(if da<db {(false,a)} else {(true,b)})
}

/// Authored identity. The starting parameter is bound to the actual
/// resolved c at the event. Edits which change that c require explicit
/// re-binding, not an automatic nearest-feature replacement.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MovingBranch {
    pub initial_c: [f64; 2],
    pub word: BranchWord,
}
impl MovingBranch {
    pub fn from_inverse(branch: InverseBranch) -> Result<Self,String> {
        branch.sample(branch.initial_c)?;
        let mut p=complex(branch.anchor.sample(branch.initial_c)?.position);
        let c=complex(branch.initial_c);
        let mut levels=vec![p];
        if !matches!(branch.anchor, Landmark::MarkedFixedPoint | Landmark::OtherFixedPoint) {
            return Err("moving inverse requires a fixed-point anchor".into());
        }
        for i in 0..usize::from(branch.depth) {
            let r=principal_root(p-c);
            p=if branch.word & (1u16<<i)!=0 {-r} else {r};
            levels.push(p);
        }
        let word=BranchWord::encode(branch.initial_c,&levels)?;
        let result=Self{initial_c:branch.initial_c,word};
        let decoded=word.decode(result.initial_c)?;
        let original=complex(branch.sample(branch.initial_c)?.position);
        if (*decoded.last().unwrap()-original).norm()>pad(original.norm()) {
            return Err("moving landmark conversion changes the initialized root".into());
        }
        Ok(result)
    }
    pub fn validate(self) -> Result<(),String> { self.word.decode(self.initial_c).map(|_|()) }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct State { c: [f64;2], word: BranchWord }

/// Propagate the initialized germ over a disk containing the whole
/// parameter subpath. Recenter only after all levels pass.
fn step(old: State, next: [f64;2], radius: f64) -> Result<State,String> {
    let c0=complex(old.c); let c=complex(next);
    if !finite(c) || !radius.is_finite() || radius<0.0 ||
        (c-c0).norm()>radius+pad(c.norm()+c0.norm()) {
        return Err("invalid moving landmark path enclosure".into());
    }
    let levels=old.word.decode(old.c)?;
    let r=radius+pad(2.0*c0.norm()+radius);
    let mut motion=0.5*root_motion(2.0*levels[0]-C::new(1.0,0.0),4.0*r)?;
    if 2.0*(levels[0].norm()-motion)<=1.0+pad(levels[0].norm()) {
        return Err("moving landmark disk cannot retain a repelling anchor".into());
    }
    let mut word=BranchWord::empty(old.word.depth)?;
    let (negative, mut p)=choose(fixed(c,false),fixed(c,true),levels[0])?;
    word.set(0,negative);
    if (p-levels[0]).norm()>motion || (p*p+c-p).norm()>pad(p.norm_sqr()+c.norm()+p.norm()) {
        return Err("moving anchor failed numerical guard".into());
    }
    for (i,&a) in levels.iter().enumerate().skip(1) {
        motion=root_motion(a,motion+r)?;
        let parent=p;
        let root=principal_root(parent-c);
        let (negative,b)=choose(root,-root,a)?;
        if !finite(b) || (b-a).norm()>motion ||
            (b*b+c-parent).norm()>pad(b.norm_sqr()+c.norm()+parent.norm()) {
            return Err(format!("moving inverse root failed guard at level {i}"));
        }
        word.set(i,negative);
        p=b;
    }
    word.decode(next)?;
    Ok(State { c:next,word })
}

/// Immutable interval chart. No full ancestor vector is retained.
/// The same disk supports a query anywhere in the closed interval.
#[derive(Clone, Copy, Debug)]
struct Chart {
    start:f64,
    end:f64,
    initial:State,
    radius:f64,
}
#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
pub struct AtlasReport {
    pub charts:usize,
    pub subdivisions:usize,
    pub branch_depth:u16,
    /// Actual fixed-width packed storage, not just the significant prefix.
    pub packed_word_bytes:usize,
    pub significant_word_bytes:usize,
    pub start_seconds:f64,
    pub end_seconds:f64,
}
#[derive(Clone, Debug)]
pub struct LandmarkAtlas {
    charts:Vec<Chart>,
    terminal:State,
    report:AtlasReport,
}
impl LandmarkAtlas {
    /// Compile in chronological order; on failure no partial atlas is
    /// returned. The radius callback must enclose the actual curve on
    /// [a,b]. An inconclusive enclosure may be subdivided.
    pub fn compile(
        branch:MovingBranch,start:f64,end:f64,
        mut parameter:impl FnMut(f64)->Result<[f64;2],String>,
        mut radius:impl FnMut(f64,f64,[f64;2])->Result<f64,String>,
    )->Result<Self,String> {
        branch.validate()?;
        if !start.is_finite() || !end.is_finite() || start<0.0 || end<start {
            return Err("invalid moving landmark interval".into());
        }
        let c=parameter(start)?;
        if c!=branch.initial_c { return Err("moving landmark initialization changed; explicitly reselect it".into()); }
        let mut state=State{c,word:branch.word};
        let mut charts=Vec::new();
        let mut subdivisions=0;
        // LIFO, left interval first. Only accepted endpoints advance state.
        let mut pending=if start==end {Vec::new()} else {vec![(start,end,0u8)]};
        while let Some((a,b,depth))=pending.pop() {
            let next=parameter(b)?;
            let trial=radius(a,b,state.c).and_then(|r| step(state,next,r).map(|s|(r,s)));
            match trial {
                Ok((r,accepted))=>{
                    if charts.len()>=MAX_CHARTS { return Err("moving landmark atlas chart budget exceeded".into()); }
                    charts.push(Chart{start:a,end:b,initial:state,radius:r});
                    state=accepted;
                }
                Err(reason)=>{
                    let m=a+(b-a)*0.5;
                    if depth>=MAX_SPLIT_DEPTH || m<=a || m>=b || subdivisions>=MAX_CHARTS {
                        return Err(format!("moving landmark continuation inconclusive on [{a:.12}, {b:.12}]: {reason}"));
                    }
                    subdivisions+=1;
                    pending.push((m,b,depth+1));
                    pending.push((a,m,depth+1));
                }
            }
        }
        let report=AtlasReport{charts:charts.len(),subdivisions,branch_depth:branch.word.depth,
            packed_word_bytes:WORD_BYTES,significant_word_bytes:branch.word.used_bytes(),start_seconds:start,end_seconds:end};
        Ok(Self{charts,terminal:state,report})
    }
    pub fn report(&self)->AtlasReport { self.report }
    /// Caller supplies c evaluated by the same immutable path provider.
    /// A different c inside the disk is NOT a cache provenance check.
    pub fn word_at(&self,time:f64,c:[f64;2])->Result<BranchWord,String> {
        if !time.is_finite() || time<self.report.start_seconds || time>self.report.end_seconds {
            return Err("moving landmark seek outside atlas interval".into());
        }
        if time==self.report.end_seconds {
            if c!=self.terminal.c {return Err("moving landmark terminal parameter mismatch".into());}
            return Ok(self.terminal.word);
        }
        let index=self.charts.partition_point(|chart|chart.start<=time).saturating_sub(1);
        let chart=self.charts.get(index).filter(|chart|time<=chart.end).ok_or("missing moving landmark chart")?;
        if time==chart.start {
            if c!=chart.initial.c {return Err("moving landmark checkpoint parameter mismatch".into());}
            return Ok(chart.initial.word);
        }
        Ok(step(chart.initial,c,chart.radius)?.word)
    }
    pub fn position(&self,time:f64,c:[f64;2])->Result<[f64;2],String> {
        let levels=self.word_at(time,c)?.decode(c)?;
        Ok(pair(*levels.last().ok_or("empty moving landmark chain")?))
    }
}
