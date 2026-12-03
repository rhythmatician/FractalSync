//! Metric scoring and clock dilation for a continuous Cartesian score.
//! No force, connection, potential, or energy ledger advances the trajectory.
//! A sampled screen is NOT a continuous-domain certificate.

use crate::trajectory::{TrajectoryKnot, TrajectoryScore};
use crate::manifold::{induced_metric, ManifoldConfig};
use num_complex::Complex64;
use serde::Serialize;

type Metric = [[f64;2];2];

#[derive(Clone, Copy, Debug, Serialize)]
pub struct CostScreen {
    pub length: f64,
    pub peak_speed: f64,
    pub samples: usize,
}

#[derive(Clone, Debug)]
pub struct PacedScore {
    pub score: TrajectoryScore,
    pub original: CostScreen,
    pub paced: CostScreen,
    pub time_scale: f64,
}

fn speed(position: [f64;2], velocity: [f64;2],
    metric: &mut impl FnMut([f64;2]) -> Result<Metric,String>) -> Result<f64,String> {
    let g = metric(position)?;
    if !g.iter().flatten().all(|x| x.is_finite()) || g[0][0]<=0.0 || g[1][1]<=0.0
        || g[0][1]!=g[1][0] {
        return Err("metric must be finite, symmetric and positive definite".into());
    }
    // Cholesky evaluation avoids a cancellation-prone quadratic form.
    let a=g[0][0].sqrt(); let d=g[1][1].sqrt();
    let corr=(g[0][1]/a)/d;
    if !corr.is_finite() || corr.abs()>=1.0 {
        return Err("metric is not positive definite at sample".into());
    }
    let x=a*velocity[0]+corr*d*velocity[1];
    let y=d*(1.0-corr*corr).sqrt()*velocity[1];
    let s=x.hypot(y);
    if s.is_finite() {Ok(s)} else {Err("intrinsic speed not representable".into())}
}

/// Composite trapezoid estimate and sampled maximum, including all knots.
/// Caller supplies the geometry; a refused query refuses the entire screen.
pub fn screen(score:&TrajectoryScore, intervals:u32,
    metric:&mut impl FnMut([f64;2])->Result<Metric,String>) -> Result<CostScreen,String> {
    if !(2..=65536).contains(&intervals) {return Err("invalid screen resolution".into());}
    let knots=score.knots();
    let mut report=CostScreen{length:0.0,peak_speed:0.0,samples:0};
    if knots.len()==1 {
        let jet=score.sample(knots[0].time)?;
        report.peak_speed=speed(jet.position,jet.velocity,metric)?;
        report.samples=1;
        return Ok(report);
    }
    for pair in knots.windows(2) {
        let t0=pair[0].time; let t1=pair[1].time;
        let mut previous=None;
        for i in 0..=intervals {
            let t=if i==intervals{t1}else{t0+(t1-t0)*f64::from(i)/f64::from(intervals)};
            let jet=score.sample(t)?;
            let s=speed(jet.position,jet.velocity,metric)?;
            if let Some((last_t,last_s))=previous {
                if t<=last_t {return Err("screen time grid collapsed".into());}
                report.length+=(last_s*0.5+s*0.5)*(t-last_t);
            }
            report.peak_speed=report.peak_speed.max(s);
            report.samples+=1;
            previous=Some((t,s));
        }
    }
    if report.length.is_finite(){Ok(report)}else{Err("length estimate not representable".into())}
}

fn dilate(score:&TrajectoryScore, scale:f64) -> Result<TrajectoryScore,String> {
    let start=score.knots()[0].time;
    let knots:Vec<TrajectoryKnot>=score.knots().iter().map(|k|{
        let mut jet=k.jet;
        for a in 0..2 {
            jet.velocity[a]/=scale;
            jet.acceleration[a]=jet.acceleration[a]/scale/scale;
            jet.jerk[a]=jet.jerk[a]/scale/scale/scale;
        }
        TrajectoryKnot{time:start+(k.time-start)*scale,jet}
    }).collect();
    TrajectoryScore::new(knots).map_err(str::to_owned)
}

/// Offline clock choice for a complete score with at-rest endpoints.
/// All knots and spatial geometry are preserved in real arithmetic, and
/// all time derivatives scale with their order. Does not change a live jet
/// or preserve fixed musical arrival times; not suitable for live retargets.
/// Two distinct sampling lattices plus a requested headroom are a diagnostic,
/// not a continuous proof of the peak speed.
pub fn pace(score:&TrajectoryScore,budget:f64,intervals:u32,headroom:f64,
    metric:&mut impl FnMut([f64;2])->Result<Metric,String>) -> Result<PacedScore,String>{
    if !budget.is_finite()||budget<=0.0||!headroom.is_finite()||headroom<=0.0||headroom>1.0
        || !(2..65536).contains(&intervals) {
        return Err("invalid pacing policy".into());
    }
    let original=screen(score,intervals,metric)?;
    let other=screen(score,intervals+1,metric)?;
    let peak=original.peak_speed.max(other.peak_speed);
    let scale=(peak/(budget*headroom)).max(1.0);
    if !scale.is_finite() {return Err("duration dilation not representable".into());}
    let paced=dilate(score,scale)?;
    let mut checked=screen(&paced,intervals,metric)?;
    let alternate=screen(&paced,intervals+1,metric)?;
    checked.peak_speed=checked.peak_speed.max(alternate.peak_speed);
    checked.samples+=alternate.samples;
    if checked.peak_speed>budget {
        return Err("retimed path failed sampled speed screen".into());
    }
    let mut original=original;
    original.peak_speed=peak;original.samples+=other.samples;
    Ok(PacedScore{score:paced,original,paced:checked,time_scale:scale})
}

pub fn pace_on_map(score:&TrajectoryScore,budget:f64,intervals:u32,headroom:f64,
    config:&ManifoldConfig)->Result<PacedScore,String>{
    pace(score,budget,intervals,headroom,&mut |p|induced_metric(Complex64::new(p[0],p[1]),config))
}
