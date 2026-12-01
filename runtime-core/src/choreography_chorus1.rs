//! Source-clock gain edits for the historical Chorus 1 mini-Julia shot.
//!
//! This is an isolated, opt-in seam. The caller must verify the recording and
//! band hashes and reject competing seed routes or retuned crossover inputs.
//! Other historical corrections remain recorded in the reference frames.
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};
use crate::choreography::{Interpolation, Keyframe};
use crate::choreography_gain_curve::{sample,validate};
use crate::choreography_chorus1_kick_zoom::KickZoom;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chorus1Gains {
    pub approach_orbit: f64,
    pub approach_low: f64,
    pub approach_high: f64,
    pub mini_orbit: f64,
    pub mini_low: f64,
    pub mini_high: f64,
}
impl Default for Chorus1Gains {
    fn default() -> Self {
        Self { approach_orbit: 0.00008 * 0.44, approach_low: 0.00008 * 0.42,
            approach_high: 0.00008 * 0.32, mini_orbit: 0.00016 * 0.44,
            mini_low: 0.00016 * 0.42, mini_high: 0.00016 * 0.32 }
    }
}
/// Optional source-clock automation for the six historical coefficients.
/// Empty lanes use the corresponding constant in `Chorus1Gains`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Chorus1GainTimeline {
    pub approach_orbit: Vec<Keyframe>, pub approach_low: Vec<Keyframe>,
    pub approach_high: Vec<Keyframe>, pub mini_orbit: Vec<Keyframe>,
    pub mini_low: Vec<Keyframe>, pub mini_high: Vec<Keyframe>,
    pub interpolation: Interpolation,
}
impl Chorus1GainTimeline {
    fn lanes(&self) -> [&[Keyframe]; 6] { [&self.approach_orbit,&self.approach_low,&self.approach_high,&self.mini_orbit,&self.mini_low,&self.mini_high] }
    fn at(&self, base: Chorus1Gains, t: f64) -> Chorus1Gains {
        let lanes=self.lanes();
        let values=[base.approach_orbit,base.approach_low,base.approach_high,base.mini_orbit,base.mini_low,base.mini_high];
        let v=std::array::from_fn::<_,6,_>(|i|sample(lanes[i],self.interpolation,values[i],t));
        Chorus1Gains { approach_orbit:v[0], approach_low:v[1], approach_high:v[2], mini_orbit:v[3], mini_low:v[4], mini_high:v[5] }
    }
}
#[derive(Clone, Debug, Deserialize)]
pub struct Chorus1SourceFrame { pub seed: [f64; 2], pub zoom: f64, pub attack: f64 }
#[derive(Clone, Debug, Deserialize)]
pub struct Chorus1SourceTrace {
    pub reference_sha256: String,
    pub bands_sha256: String,
    pub sample_rate_hz: u32,
    pub first_frame: usize,
    pub frames: Vec<Chorus1SourceFrame>,
}
fn ease(x: f64) -> f64 { let u=x.clamp(0.0,1.0); u.powi(4)*(35.0+u*(-84.0+u*(70.0-20.0*u))) }
fn product(c:C) -> C { let mut z=c; let mut p=C::new(1.0,0.0); for _ in 0..10 { p*=2.0*z; z=z*z+c; } p }
fn finite(c:C) -> bool { c.re.is_finite() && c.im.is_finite() }

/// Apply only changes relative to the recorded gains, preserving untouched frames.
/// Bands are the original 60 Hz studio low/mid/high inputs, not retuned bands.
pub fn apply_chorus1_gains(output: &mut [[f64;10]], bands: &[[f64;3]], trace: &Chorus1SourceTrace,
    reference_hash: &str, bands_hash: &str, gains: Chorus1Gains) -> Result<(), String> {
 let kick=KickZoom{gain:0.045,reference_gain:0.045,interpolation:Interpolation::Linear,keyframes:vec![]};
 apply_chorus1_joint(output,bands,trace,reference_hash,bands_hash,gains,&kick)
}

/// Recompute seed, tracked zoom and kick jointly before the historical retime.
pub fn apply_chorus1_joint(output: &mut [[f64;10]], bands: &[[f64;3]], trace: &Chorus1SourceTrace,
 reference_hash: &str, bands_hash: &str, gains: Chorus1Gains, kick:&KickZoom) -> Result<(), String> {
    apply_chorus1_joint_timeline(output,bands,trace,reference_hash,bands_hash,gains,None,kick)
}
/// Replays source-time gain lanes jointly with the kick and tracked camera.
pub fn apply_chorus1_joint_timeline(output: &mut [[f64;10]], bands: &[[f64;3]], trace: &Chorus1SourceTrace,
 reference_hash: &str, bands_hash: &str, gains: Chorus1Gains, timeline:Option<&Chorus1GainTimeline>, kick:&KickZoom) -> Result<(), String> {
    if let Some(timeline)=timeline { for lane in timeline.lanes() { validate(lane).map_err(str::to_string)?; } }
    let values=[gains.approach_orbit,gains.approach_low,gains.approach_high,gains.mini_orbit,gains.mini_low,gains.mini_high];
    if !values.iter().all(|x| x.is_finite()) { return Err("Chorus 1 gains must be finite".into()); }
 if kick.reference_gain!=0.045||!kick.gain.is_finite()||kick.gain<0.0||kick.keyframes.iter().any(|k|k.value<0.0){return Err("Invalid Chorus 1 kick gain".into())}
 validate(&kick.keyframes).map_err(str::to_string)?;
 if gains == Chorus1Gains::default() && timeline.map_or(true, |tl| tl.lanes().iter().all(|lane| lane.is_empty())) && kick.gain==0.045 && kick.keyframes.is_empty() { return Ok(()); }
    if trace.reference_sha256 != reference_hash || trace.bands_sha256 != bands_hash || trace.sample_rate_hz != 60
        || bands.len()!=output.len() || trace.first_frame!=9351 || trace.frames.len()!=669 || output.len()<10248 {
        return Err("Chorus 1 source recording, clock, or band provenance mismatch".into());
    }
    if bands.iter().any(|b| !b.iter().all(|v|v.is_finite())) { return Err("Invalid Chorus 1 bands".into()); }
    let n=output.len(); let mut low=vec![0.0;n]; let mut high=vec![0.0;n];
    for i in 1..n { low[i]=low[i-1]+0.1*(bands[i][0]-low[i-1]); high[i]=high[i-1]+0.1*(bands[i][2]-high[i-1]); }
    let d=Chorus1Gains::default(); let mut changes=vec![[0.0;4];n];
    for i in 9201..9351 { let t=i as f64/60.0; if t>=155.84 { break; }
        let gains=timeline.map_or(gains, |tl| tl.at(gains,t));
        let w=ease((t-153.35)/0.65); let orbit=C::from_polar(1.0,0.58*(t-155.84));
        let dc=w*((gains.approach_orbit-d.approach_orbit)*orbit+C::new((gains.approach_low-d.approach_low)*(low[i]-0.48),(gains.approach_high-d.approach_high)*(high[i]-0.34)));
        if !finite(dc) { return Err("Non-finite Chorus 1 approach edit".into()); }
        changes[i][0]=dc.re; changes[i][1]=dc.im;
    }
    let p0=product(C::new(-0.6942364732799464,0.3690863564258329));
    for (j,source) in trace.frames.iter().enumerate() { let i=trace.first_frame+j; let t=i as f64/60.0;
        let gains=timeline.map_or(gains, |tl| tl.at(gains,t));
        let w=ease((t-155.84)/0.8)*(1.0-ease((t-166.2)/0.8));
        let orbit=C::from_polar(1.0,0.58*(t-155.84)); let base=C::new(source.seed[0],source.seed[1]);
        let delta=|o:f64,l:f64,h:f64| w*(o*orbit+C::new(l*(low[i]-0.48),h*(high[i]-0.34)));
        let old=base+delta(d.mini_orbit,d.mini_low,d.mini_high); let new=base+delta(gains.mini_orbit,gains.mini_low,gains.mini_high);
        let po=product(old)/p0; let pn=product(new)/p0;
        if !finite(po)||!finite(pn)||po.norm()==0.0||pn.norm()==0.0||!source.zoom.is_finite()||!source.attack.is_finite() { return Err("Invalid Chorus 1 camera compensation".into()); }
  let zoom=|p:C,g:f64| source.zoom*(w*p.norm().clamp(0.9,1.1).ln()).exp()*(1.0+g*source.attack*w);
  changes[i]=[(new-old).re,(new-old).im,zoom(pn,sample(&kick.keyframes,kick.interpolation,kick.gain,t))-zoom(po,0.045),w*(pn.arg().clamp(-0.12,0.12)-po.arg().clamp(-0.12,0.12))];
        if !changes[i].iter().all(|x|x.is_finite()) { return Err("Non-finite Chorus 1 edit".into()); }
    }
    // Compute before mutating output, so errors leave the input untouched.
    let mut pending=Vec::with_capacity(10248-9201);
    for i in 9201..10248 { let t=i as f64/60.0;
        let s=if t>=166.2 { t-ease((t-166.2)/4.6) } else { t };
        let x=s*60.0; let a=x.floor() as usize; let f=x-a as f64;
        let mut v=[0.0;4]; for k in 0..4 { v[k]=changes[a][k]*(1.0-f)+changes[a+1][k]*f; }
        let mut row=output[i]; row[0]+=v[0]; row[1]+=v[1]; row[4]+=v[2]; row[9]+=v[3];
        if ![row[0],row[1],row[4],row[9]].iter().all(|x|x.is_finite()) || row[4]<=0.0 {
            return Err("Chorus 1 edit produced invalid seed or zoom".into());
        }
        pending.push(row);
    }
    output[9201..10248].copy_from_slice(&pending);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (Vec<[f64;10]>, Vec<[f64;3]>, Chorus1SourceTrace) {
        let mut frames=vec![[0.0;10]; 11000]; for frame in &mut frames { frame[4]=1.0; }
        let bands=(0..11000).map(|i| [0.5+0.1*(i as f64*0.03).sin(),0.2,0.4]).collect();
        let trace=Chorus1SourceTrace { reference_sha256:"score".into(),bands_sha256:"bands".into(),sample_rate_hz:60,first_frame:9351,
            frames:vec![Chorus1SourceFrame {seed:[-0.6942364732799464,0.3690863564258329],zoom:390.0,attack:0.3};669] };
        (frames,bands,trace)
    }
    #[test]
    fn default_is_bit_exact_and_gain_edits_preserve_other_channels() {
        let (mut frames,bands,trace)=fixture(); let initial=frames.clone();
        apply_chorus1_gains(&mut frames,&bands,&trace,"score","bands",Chorus1Gains::default()).unwrap(); assert_eq!(frames,initial);
        let mut gains=Chorus1Gains::default(); gains.mini_low*=2.0; gains.approach_low*=2.0;
        apply_chorus1_gains(&mut frames,&bands,&trace,"score","bands",gains).unwrap();
        assert_ne!(frames[9300][0],0.0); assert_ne!(frames[9600][0],0.0); assert_ne!(frames[9600][4],0.0);
        assert_eq!(frames[9199],initial[9199]); assert_eq!(frames[10247],initial[10247]);
        for frame in &frames { for k in [2,3,5,6,7,8] { assert_eq!(frame[k],0.0); } }
    }
    #[test]
    fn mismatched_provenance_rejects_without_mutation() {
        let (mut frames,bands,trace)=fixture(); let initial=frames.clone(); let mut gains=Chorus1Gains::default(); gains.mini_high*=2.0;
        assert!(apply_chorus1_gains(&mut frames,&bands,&trace,"wrong","bands",gains).is_err()); assert_eq!(frames,initial);
    }
 #[test]
 fn joint_replay_preserves_individual_edits_and_recomputes_interaction() {
  let (frames,bands,trace)=fixture();let d=Chorus1Gains::default();let mut changed=d;changed.mini_low*=3.0;
  let kick=KickZoom{gain:0.25,reference_gain:0.045,interpolation:Interpolation::Linear,keyframes:vec![]};
  let default_kick=KickZoom{gain:0.045,reference_gain:0.045,interpolation:Interpolation::Linear,keyframes:vec![]};
  let mut old=frames.clone();let mut joint=frames.clone();apply_chorus1_gains(&mut old,&bands,&trace,"score","bands",changed).unwrap();apply_chorus1_joint(&mut joint,&bands,&trace,"score","bands",changed,&default_kick).unwrap();assert_eq!(old,joint);
  let mut seed=frames.clone();let mut pulse=frames.clone();let mut both=frames.clone();apply_chorus1_joint(&mut seed,&bands,&trace,"score","bands",changed,&default_kick).unwrap();apply_chorus1_joint(&mut pulse,&bands,&trace,"score","bands",d,&kick).unwrap();apply_chorus1_joint(&mut both,&bands,&trace,"score","bands",changed,&kick).unwrap();
  assert!((9351..10020).any(|i| (both[i][4]-(seed[i][4]+pulse[i][4]-frames[i][4])).abs()>1e-10));
  let before=both.clone();let invalid=KickZoom{gain:-1.0,..kick};assert!(apply_chorus1_joint(&mut both,&bands,&trace,"score","bands",changed,&invalid).is_err());assert_eq!(before,both);
 }
 #[test]
 fn source_clock_lanes_preserve_constant_replay_and_validate_atomically() {
  use crate::choreography::Keyframe;
  let (frames,bands,trace)=fixture(); let mut gains=Chorus1Gains::default(); gains.mini_low*=2.0; gains.approach_high*=1.5;
  let kick=KickZoom{gain:0.1,reference_gain:0.045,interpolation:Interpolation::Linear,keyframes:vec![]};
  let mut fixed=frames.clone(); apply_chorus1_joint(&mut fixed,&bands,&trace,"score","bands",gains,&kick).unwrap();
  let key=|v| vec![Keyframe{time:150.0,value:v},Keyframe{time:171.0,value:v}];
  let lanes=Chorus1GainTimeline {approach_high:key(gains.approach_high),mini_low:key(gains.mini_low),..Default::default()};
  let mut keyed=frames.clone(); apply_chorus1_joint_timeline(&mut keyed,&bands,&trace,"score","bands",Chorus1Gains::default(),Some(&lanes),&kick).unwrap(); assert_eq!(keyed,fixed);
  let mut invalid=lanes; invalid.mini_low.reverse(); let before=keyed.clone();
  assert!(apply_chorus1_joint_timeline(&mut keyed,&bands,&trace,"score","bands",gains,Some(&invalid),&kick).is_err()); assert_eq!(keyed,before);
 }
 #[test]
 fn varying_lane_samples_source_before_retime() {
  use crate::choreography::Keyframe;
  let (frames,bands,trace)=fixture();let gains=Chorus1Gains::default();let kick=KickZoom{gain:0.045,reference_gain:0.045,interpolation:Interpolation::Linear,keyframes:vec![]};
  let lane=Chorus1GainTimeline {mini_low:vec![Keyframe{time:155.0,value:gains.mini_low},Keyframe{time:170.0,value:gains.mini_low*4.0}],..Default::default()};
  let mut keyed=frames.clone();apply_chorus1_joint_timeline(&mut keyed,&bands,&trace,"score","bands",gains,Some(&lane),&kick).unwrap();
  // Before retiming a fixed gain sampled at this source instant gives identical output.
  for i in [9450,9600,9900] { let mut at=gains; at.mini_low=sample(&lane.mini_low,lane.interpolation,gains.mini_low,i as f64/60.0);let mut fixed=frames.clone();apply_chorus1_joint(&mut fixed,&bands,&trace,"score","bands",at,&kick).unwrap();for k in [0,1,4,9] {assert!((keyed[i][k]-fixed[i][k]).abs()<1e-12);} }
  assert_ne!(keyed[9600][0],frames[9600][0]);
 }


 #[test]
 fn keyed_gain_joint_and_tail_match_independent_historical_numpy_replay() {
  use crate::choreography::Keyframe;
  let (frames,bands,trace)=fixture();let d=Chorus1Gains::default();
  let key=|v:f64| vec![Keyframe{time:150.0,value:v},Keyframe{time:171.0,value:2.0*v}];
  let lane=Chorus1GainTimeline{approach_orbit:key(d.approach_orbit),approach_low:key(d.approach_low),approach_high:key(d.approach_high),mini_orbit:key(d.mini_orbit),mini_low:key(d.mini_low),mini_high:key(d.mini_high),interpolation:Interpolation::Linear};
  let kick=KickZoom{gain:0.045,reference_gain:0.045,interpolation:Interpolation::Linear,keyframes:vec![Keyframe{time:150.0,value:0.045},Keyframe{time:171.0,value:0.2}]};
  let mut result=frames.clone();apply_chorus1_joint_timeline(&mut result,&bands,&trace,"score","bands",d,Some(&lane),&kick).unwrap();
  let probe:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/chorus1-keyed-synthetic-probe.json")).unwrap();
  let values=probe["deltas"].as_array().unwrap(); assert_eq!(values.len(),1047);
  let mut max=0.0_f64;for (j,row) in values.iter().enumerate(){let expected=row.as_array().unwrap();let i=9201+j;for (k,col) in [0,1,4,9].iter().enumerate(){let actual=result[i][*col]-frames[i][*col];max=max.max((actual-expected[k].as_f64().unwrap()).abs());}}
  assert!(max<5e-12,"independent replay max error {max}");
 }

}
