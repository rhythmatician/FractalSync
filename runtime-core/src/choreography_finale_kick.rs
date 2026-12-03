//! Recorded studio kick routed through the original finale camera pipeline.
use serde::Deserialize;
use crate::choreography::{Interpolation, Keyframe};
use crate::choreography_gain_curve::{sample, validate};
use crate::choreography_finale_camera_warp::Source as WarpSource;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FinaleKick { pub gain:f64, pub reference_gain:f64, #[serde(default)] pub interpolation:Interpolation, #[serde(default)] pub keyframes:Vec<Keyframe> }
#[derive(Debug, Deserialize)]
pub struct Source { pub fps:f64, pub reference_sha256:String, pub bands_sha256:String, pub first_frame:usize, pub end_frame_exclusive:usize, pub kick_input:Vec<f64> }
const REFERENCE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const BANDS:&str="7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884";
fn smooth(x:f64)->f64 {let x=x.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
fn ease(x:f64)->f64 {let x=x.clamp(0.0,1.0);x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))}
fn gain(c:&FinaleKick,t:f64)->f64 {sample(&c.keyframes,c.interpolation,c.gain,t)}
fn input(s:&Source,i:usize)->f64 {if i<s.first_frame || i>=s.end_frame_exclusive {0.0} else {s.kick_input[i-s.first_frame]}}
fn ratio(s:&Source,c:&FinaleKick,i:usize)->f64 {let t=i as f64/60.0;(1.0+gain(c,t)*input(s,i))/(1.0+0.32*input(s,i))}
fn shifted(t:f64)->f64 {t+0.75*ease((t-437.5)/0.75)*(1.0-ease(t-439.0))}
fn warped_ratio(s:&Source,c:&FinaleKick,w:&WarpSource,t:f64)->f64 {
    let p=shifted(t)*60.0-w.source_first_frame as f64; let k=p.floor() as usize; let x=p-k as f64;
    let source=|j:usize| {let i=w.source_first_frame+j; let z=w.source_zoom[j]; let r=ratio(s,c,i).powf(smooth((i as f64/60.0-439.0)/0.7)); (z,z*r)};
    let (a,aa)=source(k); if x.abs()<1e-12 {return aa/a} let (b,bb)=source(k+1); (aa+(bb-aa)*x)/(a+(b-a)*x)
}
/// Caller authenticates score and both source files and rejects overlapping
/// camera/clock edits; recorded signal uses a noncausal studio smoother.
pub fn apply_finale_kick(frames:&mut [[f64;10]],fps:f64,c:&FinaleKick,s:&Source,w:&WarpSource)->Result<(), &'static str> {
    if fps!=60.0 || frames.len()!=33856 || s.fps!=fps || s.reference_sha256!=REFERENCE || s.bands_sha256!=BANDS || s.first_frame!=26250 || s.end_frame_exclusive!=29040 || s.kick_input.len()!=2790 || s.kick_input.iter().any(|v|!v.is_finite() || *v<0.0) || w.reference_sha256!=REFERENCE || w.zoom_source_sha256!="5c386667cc093db805ad95535cf77e99c8f5eb6aba9aea4e63c638e969c71662" || w.fps!=fps || w.source_first_frame!=26249 || w.source_zoom.len()!=153 || w.source_zoom.iter().any(|v|!v.is_finite() || *v<=0.0) || c.reference_gain!=0.32 || !c.gain.is_finite() || c.gain<0.0 || c.keyframes.iter().any(|k|k.value<0.0) { return Err("Invalid finale kick source or gain"); }
    validate(&c.keyframes)?;
    if c.keyframes.is_empty() && c.gain==0.32 {return Ok(())}
    let first=26250; let end=28993; let offsets:[isize;9]=[-44,-33,-22,-11,0,11,22,33,44]; let weights:[f64;9]=[1.,8.,28.,56.,70.,56.,28.,8.,1.];
    let mut values=Vec::with_capacity(end-first);
    for i in first..end {
        let t=i as f64/fps;
        let factor=if i<26400 {warped_ratio(s,c,w,t)} else {
            let center=ratio(s,c,i).ln();
            let log_ratio=if t>=449.97 {let filtered:f64=offsets.iter().zip(weights).map(|(d,w)|w*ratio(s,c,(i as isize+d) as usize).ln()).sum::<f64>()/256.0; center+(filtered-center)*0.65*smooth((t-449.97)/1.5)} else {center}; log_ratio.exp()
        };
        let z=frames[i][4]*factor;
        if !z.is_finite() || z<=0.0 || ((frames[i][9]-frames[i-1][9]).abs()>1e-9 && z<2.5 && z+1e-12<frames[i][4].min(2.5)) {return Err("Finale kick worsens a zoom or rotation constraint")}
        values.push(z);
    }
    for (frame,z) in frames[first..end].iter_mut().zip(values) {frame[4]=z} Ok(())
}

#[cfg(test)] mod tests { use super::*; use serde_json::Value;
#[test] fn exact_default_and_gain_with_clock_warp() {
 let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/finale-camera-kick-inputs.json")).unwrap(); let w:WarpSource=serde_json::from_str(include_str!("../../docs/research/lateralus/finale-camera-warp.json")).unwrap();
 let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap(); let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();
 let mut c=FinaleKick{gain:0.32,reference_gain:0.32,interpolation:Interpolation::Linear,keyframes:vec![]}; let mut f=original.clone();apply_finale_kick(&mut f,60.,&c,&s,&w).unwrap();assert_eq!(f,original);
 c.gain=0.64;apply_finale_kick(&mut f,60.,&c,&s,&w).unwrap();assert!((26250..28993).any(|i|(f[i][4]-original[i][4]).abs()>1e-5));assert_eq!(f[26249],original[26249]);assert_eq!(f[28993],original[28993]);
 let constant=f.clone();let mut keyed=original.clone();c.keyframes=vec![Keyframe{time:437.5,value:0.64},Keyframe{time:484.0,value:0.64}];apply_finale_kick(&mut keyed,60.,&c,&s,&w).unwrap();assert_eq!(keyed,constant);
 let prior=f.clone();c.gain=-1.;assert!(apply_finale_kick(&mut f,60.,&c,&s,&w).is_err());assert_eq!(f,prior);
}}
