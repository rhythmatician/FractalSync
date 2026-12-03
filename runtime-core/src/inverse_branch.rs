//! Offline Julia inverse-branch continuation for an ordered seed trajectory.
//!
//! The historical spiral is traced backwards from a fixed reference seed,
//! unwrapping phase along the whole trajectory at every branch depth. This
//! is a batch algorithm, not a causal live tracker or a perceptual detector.
use num_complex::Complex64 as C;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidBranchPath { NonFinite, BranchPoint, InvalidSign }

/// Reproduce the recorded reverse-time continuation. `seeds` is in forward
/// time; output has the same order and length. Signs are the explicitly bound
/// inverse branches, each either -1 or +1. The caller chooses the smallest
/// acceptable radicand magnitude; this is conditioning, not visual confidence.
pub fn inverse_branch_path(anchor:C,seeds:&[C],signs:&[i8],minimum_radicand:f64)->Result<Vec<C>,InvalidBranchPath> {
    if !anchor.re.is_finite() || !anchor.im.is_finite() || !minimum_radicand.is_finite() || minimum_radicand<0.
        || seeds.iter().any(|z|!z.re.is_finite() || !z.im.is_finite()) {
        return Err(InvalidBranchPath::NonFinite);
    }
    if signs.iter().any(|s|*s!=1 && *s!=-1) { return Err(InvalidBranchPath::InvalidSign); }
    let mut trajectory=Vec::with_capacity(seeds.len()+1);
    trajectory.push(anchor);
    trajectory.extend(seeds.iter().rev().copied());
    let mut points:Vec<C>=trajectory.iter().map(|c| (C::new(1.,0.)+(C::new(1.,0.)-4.*c).sqrt())*0.5).collect();
    for sign in signs {
        let mut previous_angle:Option<f64>=None;
        let mut unwrapped=0.;
        for (point,c) in points.iter_mut().zip(&trajectory) {
            let delta=*point-*c;
            let magnitude=delta.norm();
            if !magnitude.is_finite() { return Err(InvalidBranchPath::NonFinite); }
            if magnitude<=minimum_radicand { return Err(InvalidBranchPath::BranchPoint); }
            let angle=delta.arg();
            if let Some(previous)=previous_angle {
                let difference=angle-previous;
                let mut adjusted=(difference+std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)-std::f64::consts::PI;
                if adjusted==-std::f64::consts::PI && difference>0. { adjusted=std::f64::consts::PI; }
                unwrapped+=adjusted;
            } else { unwrapped=angle; }
            previous_angle=Some(angle);
            *point=C::from_polar(magnitude.sqrt(),unwrapped*0.5)*f64::from(*sign);
        }
    }
    Ok(points[1..].iter().rev().copied().collect())
}
