//! Continuous full-presentation audition, independent of legacy force controls.
use crate::trajectory::{Jet, SepticSegment, TrajectoryKnot, TrajectoryScore, TrajectoryExecutor};
use serde::{Deserialize, Serialize};

pub const PERFORMANCE_VERSION: &str = "performance/1";
pub const CHANNELS: usize = 10;
// Coordinates: c.re,c.im, center.re,center.im, ln(zoom), rotation radians,
// unwrapped palette phase (turns), saturation, brightness, accent.
const BRIGHTNESS: usize = 8;
type Values = [f64; CHANNELS];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerformanceKnot {
    pub time: f64,
    pub position: Values,
    pub velocity: Values,
    pub acceleration: Values,
    pub jerk: Values,
}

impl PerformanceKnot {
    fn pair(&self, i: usize) -> TrajectoryKnot {
        let pair = |v: &Values| [v[2*i], v[2*i+1]];
        TrajectoryKnot {
            time: self.time,
            jet: Jet {
                position: pair(&self.position), velocity: pair(&self.velocity),
                acceleration: pair(&self.acceleration), jerk: pair(&self.jerk),
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LevelEvent {
    pub time: f64,
    pub value: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BrightnessDrive {
    pub initial: f64,
    pub duration: f64,
    pub mix: f64,
    pub events: Vec<LevelEvent>,
}

fn unit(x: f64) -> bool { (0.0..=1.0).contains(&x) }

/// The input is a right-continuous, piecewise constant level history. Smoothing
/// is convolution with the nonnegative derivative of a septic step, supported
/// on [0,duration]. This is causal even for a score containing future events.
/// Each step and its first three derivatives vanish at its start; the first
/// three derivatives also vanish at its end. Overlapping steps remain C3.
/// The weights on successive held levels telescope to one in real arithmetic.
#[derive(Clone, Debug)]
pub struct CausalLevel {
    drive: BrightnessDrive,
    step: SepticSegment,
}

impl CausalLevel {
    pub fn new(drive: BrightnessDrive) -> Result<Self, &'static str> {
        if !unit(drive.initial) || !unit(drive.mix)
            || drive.events.iter().any(|e| !e.time.is_finite() || !unit(e.value))
            || drive.events.windows(2).any(|w| w[0].time >= w[1].time)
        {
            return Err("invalid normalized causal level history");
        }
        let step = SepticSegment::new(Jet::at_rest([0.0,0.0]),
            Jet::at_rest([1.0,0.0]), drive.duration)?;
        Ok(Self { drive, step })
    }

    /// [level, first, second, third time derivatives].
    pub fn sample(&self, time: f64) -> Result<[f64;4], &'static str> {
        if !time.is_finite() { return Err("invalid level sample time"); }
        let events = &self.drive.events;
        let right = events.partition_point(|e| e.time <= time);
        let left = events[..right].partition_point(|e| time-e.time >= self.drive.duration);
        let mut held = if left == 0 { self.drive.initial } else { events[left-1].value };
        let mut result = [held,0.0,0.0,0.0];
        // Only the unfinished transitions contribute. No interpolation from a
        // later observation, no dependence on render-frame cadence.
        for e in &events[left..right] {
            let j = self.step.sample(time-e.time)?;
            let delta = e.value - held;
            result[0] += delta*j.position[0];
            result[1] += delta*j.velocity[0];
            result[2] += delta*j.acceleration[0];
            result[3] += delta*j.jerk[0];
            held = e.value;
        }
        if result.iter().all(|x| x.is_finite()) { Ok(result) }
        else { Err("level evaluation is not representable") }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerformanceDocument {
    pub version: String,
    pub knots: Vec<PerformanceKnot>,
    #[serde(default)]
    pub brightness_drive: Option<BrightnessDrive>,
}

/// Flattened derivative order: 10 positions, 10 velocities, 10 accelerations,
/// 10 jerks. Derivatives are in the authored coordinates, not pixels.
#[derive(Clone, Debug)]
pub struct PerformanceScore {
    pairs: Vec<TrajectoryScore>,
    drive: Option<CausalLevel>,
}

impl PerformanceScore {
    pub fn compile(doc: PerformanceDocument) -> Result<Self, &'static str> {
        if doc.version != PERFORMANCE_VERSION { return Err("unsupported performance version"); }
        let mut pairs = Vec::with_capacity(CHANNELS/2);
        for i in 0..CHANNELS/2 {
            let score = TrajectoryScore::new(doc.knots.iter().map(|k| k.pair(i)).collect())?;
            let bounds = score.position_control_bounds();
            validate_pair_bounds(i,bounds)?;
            pairs.push(score);
        }
        let drive = doc.brightness_drive.map(CausalLevel::new).transpose()?;
        Ok(Self { pairs, drive })
    }

    pub fn sample(&self, time: f64) -> Result<[f64;CHANNELS*4], &'static str> {
        let mut values = [0.0;CHANNELS*4];
        for (i, score) in self.pairs.iter().enumerate() {
            let j = score.sample(time)?;
            for (order,pair) in [j.position,j.velocity,j.acceleration,j.jerk].into_iter().enumerate() {
                values[order*CHANNELS+2*i..order*CHANNELS+2*i+2].copy_from_slice(&pair);
            }
        }
        if let Some(drive) = &self.drive {
            let level = drive.sample(time)?;
            for order in 0..4 {
                let i = order*CHANNELS+BRIGHTNESS;
                values[i] = (1.0-drive.drive.mix)*values[i] + drive.drive.mix*level[order];
            }
        }
        if values.iter().all(|x| x.is_finite()) { Ok(values) }
        else { Err("performance evaluation is not representable") }
    }

    /// Renderer position layout matches the authored layout except log zoom
    /// is converted to physical magnification. No independent TS interpolation.
    pub fn render_values(&self,time: f64) -> Result<Values,&'static str> {
        renderer_values(&self.sample(time)?)
    }
}

pub fn decode_performance(json: &str) -> Result<PerformanceScore,String> {
    let doc: PerformanceDocument = serde_json::from_str(json).map_err(|e| e.to_string())?;
    PerformanceScore::compile(doc).map_err(str::to_owned)
}


fn validate_pair_bounds(i:usize,bounds:[[f64;2];2])->Result<(),&'static str>{
    for (axis,[lo,hi]) in bounds.into_iter().enumerate(){
        let ch=2*i+axis;
        if !lo.is_finite()||!hi.is_finite()||lo>hi
            ||lo < -f64::from(f32::MAX)||hi>f64::from(f32::MAX){
            return Err("presentation control hull outside finite renderer range");
        }
        if ch==4&&(lo<1e-6_f64.ln()||hi.exp()>f64::from(f32::MAX)){
            return Err("log zoom control hull outside renderer range");
        }
        if ch>=7&&(!unit(lo)||!unit(hi)){
            return Err("normalized presentation control hull outside [0,1]");
        }
    }
    Ok(())
}

fn flatten_pairs(pairs:&[TrajectoryExecutor])->[f64;CHANNELS*4]{
    let mut result=[0.0;CHANNELS*4];
    for (i,executor) in pairs.iter().enumerate(){
        let j=executor.state();
        for (order,p) in [j.position,j.velocity,j.acceleration,j.jerk].into_iter().enumerate(){
            result[order*CHANNELS+2*i..order*CHANNELS+2*i+2].copy_from_slice(&p);
        }
    }
    result
}

/// An explicit new live context starts at rest. Every retarget is a transaction
/// across all channels, and preserves all incoming jets. A range refusal in
/// even one channel rejects the whole proposed motion and clock advancement.
#[derive(Clone,Debug)]
pub struct PerformanceExecutor {
    pairs:Vec<TrajectoryExecutor>,
}

impl PerformanceExecutor {
    pub fn new(time:f64,position:Values)->Result<Self,&'static str>{
        let mut pairs=Vec::with_capacity(CHANNELS/2);
        for i in 0..CHANNELS/2{
            let p=[position[2*i],position[2*i+1]];
            validate_pair_bounds(i,p.map(|v|[v,v]))?;
            pairs.push(TrajectoryExecutor::new(time,Jet::at_rest(p))?);
        }
        Ok(Self{pairs})
    }

    pub fn state(&self)->[f64;CHANNELS*4]{flatten_pairs(&self.pairs)}
    pub fn time(&self)->f64{self.pairs[0].time()}

    pub fn advance(&mut self,time:f64)->Result<[f64;CHANNELS*4],&'static str>{
        let mut candidate=self.pairs.clone();
        for p in &mut candidate{p.advance(time)?;}
        self.pairs=candidate;
        Ok(self.state())
    }

    pub fn retarget(&mut self,time:f64,target:Values,duration:f64)
        ->Result<[f64;CHANNELS*4],&'static str>{
        let mut candidate=self.pairs.clone();
        for (i,p) in candidate.iter_mut().enumerate(){
            p.retarget(time,[target[2*i],target[2*i+1]],duration)?;
            validate_pair_bounds(i,p.position_control_bounds())?;
        }
        self.pairs=candidate;
        Ok(self.state())
    }

    pub fn render_values(&self)->Result<Values,&'static str>{
        let jet=self.state();
        renderer_values(&jet)
    }
}

pub fn position_values(values:&[f64])->Result<Values,&'static str>{
    values.try_into().map_err(|_|"performance position must have ten components")
}

fn renderer_values(jet:&[f64;CHANNELS*4])->Result<Values,&'static str>{
    let mut values=[0.0;CHANNELS];
    values.copy_from_slice(&jet[..CHANNELS]);
    values[4]=values[4].exp();
    if values.iter().all(|x|x.is_finite()&&x.abs()<=f64::from(f32::MAX)){
        Ok(values)
    }else{Err("renderer values are not representable")}
}
