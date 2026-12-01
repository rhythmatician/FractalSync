//! Original Post 2 exterior cardioid arc with editable progression power.
use num_complex::Complex64 as C;
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
const SCORE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const PRIOR:&str="2ae8444f1246945b8ba7098357696cead345f547e3accb2387fc5e903a9760c0";
#[derive(Clone,Debug,Deserialize)]#[serde(deny_unknown_fields)]pub struct ArcPower{pub power:f64,pub reference_power:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)]pub struct Source{pub fps:f64,pub reference_sha256:String,pub prior_sha256:String,pub first_frame:usize,pub finish_frame:usize,pub cue_frame:usize,pub reference_power:f64,pub grid:Vec<f64>,pub distance:Vec<f64>,pub radius:Vec<f64>}
fn boundary(theta:f64,radius:f64)->C{let l=C::from_polar(1.0,theta);let deriv=C::new(0.0,0.5)*(l-l*l);let normal=C::new(0.0,-1.0)*deriv/deriv.norm();l/2.0-l*l/4.0+normal*(radius-1.0).min(0.04*theta*theta)}
fn interpolate(s:&Source,x:f64)->f64{let r=s.distance.partition_point(|v|*v<x);if r==0{return s.grid[0]}if r>=s.grid.len(){return s.grid[s.grid.len()-1]}let lo=r-1;let w=(x-s.distance[lo])/(s.distance[r]-s.distance[lo]);s.grid[lo]+(s.grid[r]-s.grid[lo])*w}
fn route(s:&Source,u:f64,power:f64,radius:f64)->C{boundary(interpolate(s,u.powf(power)*s.distance[s.distance.len()-1]),radius)}

/// Caller authenticates source/score and guards edits to the upstream
/// recorded wobble. This route uses a noncausal studio radius trace.
pub fn apply_post2_arc(frames:&mut [[f64;10]],fps:f64,c:&ArcPower,s:&Source)->Result<(), &'static str>{
 if fps!=60.0||frames.len()!=33856||s.fps!=fps||s.reference_sha256!=SCORE||s.prior_sha256!=PRIOR||s.first_frame!=16896||s.finish_frame!=17338||s.cue_frame!=17340||s.reference_power!=2.1||c.reference_power!=2.1||!c.power.is_finite()||!(1.0..=8.0).contains(&c.power)||c.keyframes.iter().any(|k|!k.value.is_finite()||!(1.0..=8.0).contains(&k.value))||s.grid.len()!=10000||s.distance.len()!=10000||s.radius.len()!=443||s.grid.iter().chain(&s.distance).chain(&s.radius).any(|x|!x.is_finite())||s.distance[0]!=0.0||s.distance.windows(2).any(|w|w[0]>=w[1])||s.radius.iter().any(|x|*x<=1.0){return Err("Invalid Post 2 cardioid source or power")}
 validate(&c.keyframes)?;if (c.keyframes.is_empty()&&c.power==2.1)||(!c.keyframes.is_empty()&&c.keyframes.iter().all(|k|k.value==2.1)){return Ok(())}
 let mut values=Vec::with_capacity(443);let start=281.6;let end=17338.0/60.0;let mut previous=0.0;
 for i in s.first_frame..=s.finish_frame{let t=i as f64/fps;let u=((t-start)/(end-start)).clamp(0.0,1.0);let power=sample(&c.keyframes,c.interpolation,c.power,t);let progress=u.powf(power);if progress+1e-12<previous{return Err("Post 2 cardioid progression reverses")};previous=progress;
 let old=route(s,u,2.1,s.radius[i-s.first_frame]);let new=route(s,u,power,s.radius[i-s.first_frame]);let z=C::new(frames[i][0],frames[i][1])+(new-old);let q=(z.re-0.25).powi(2)+z.im*z.im;let exterior=q*(q+z.re-0.25)-z.im*z.im/4.0;
 if !z.re.is_finite()||!z.im.is_finite()||exterior<=0.0{return Err("Post 2 cardioid route left the exterior")};values.push(if i==s.first_frame||i==s.finish_frame{[frames[i][0],frames[i][1]]}else{[z.re,z.im]});}
 for (f,z) in frames[s.first_frame..=s.finish_frame].iter_mut().zip(values){f[0]=z[0];f[1]=z[1]}Ok(())
}
#[cfg(test)]mod tests{use super::*;use serde_json::Value;
 #[test]fn source_replay_and_fixed_snap(){let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/post2-cardioid-source.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();let start=281.6;let end=17338.0/60.;for i in 16896..=17338{let t=i as f64/60.;let p=route(&s,((t-start)/(end-start)).clamp(0.,1.),2.1,s.radius[i-16896]);assert!((p.re-original[i][0]).hypot(p.im-original[i][1])<1e-12,"frame {i}")}
 let mut c=ArcPower{power:2.1,reference_power:2.1,interpolation:Interpolation::Linear,keyframes:vec![]};let mut f=original.clone();apply_post2_arc(&mut f,60.,&c,&s).unwrap();assert_eq!(f,original);c.power=3.0;apply_post2_arc(&mut f,60.,&c,&s).unwrap();assert!((f[17000][0]-original[17000][0]).abs()>1e-5);assert_eq!(f[16895],original[16895]);assert_eq!(f[16896],original[16896]);assert_eq!(f[17338],original[17338]);assert_eq!(f[17339],original[17339]);assert_eq!(f[17340],original[17340]);let saved=f.clone();c.power=0.5;assert!(apply_post2_arc(&mut f,60.,&c,&s).is_err());assert_eq!(f,saved);
 c.power=2.1;c.keyframes=vec![Keyframe{time:281.6,value:1.0},Keyframe{time:282.0,value:8.0}];assert!(apply_post2_arc(&mut f,60.,&c,&s).is_err());assert_eq!(f,saved);c.keyframes=vec![Keyframe{time:281.,value:3.0},Keyframe{time:290.,value:3.0}];let mut keyed=original.clone();apply_post2_arc(&mut keyed,60.,&c,&s).unwrap();assert_eq!(keyed,saved);
 }}
