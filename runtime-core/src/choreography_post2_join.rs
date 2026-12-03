//! Original studio c blend into the Post 2 cardioid arc.
use serde::Deserialize;
use num_complex::Complex64 as C;
use crate::choreography_post2_arc::{boundary,Radius};
use crate::choreography_post2_arc::{apply_post2_arc_with_radius,ArcPower,Source as ArcSource};
const SCORE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const PRIOR:&str="2ae8444f1246945b8ba7098357696cead345f547e3accb2387fc5e903a9760c0";
#[derive(Clone,Copy,Debug,Deserialize)]#[serde(deny_unknown_fields)]pub struct Join{pub start_seconds:f64,pub reference_start_seconds:f64}
#[derive(Clone,Debug,Deserialize)]pub struct Source{pub fps:f64,pub reference_sha256:String,pub prior_sha256:String,pub first_frame:usize,pub end_frame_exclusive:usize,pub reference_start:f64,pub join_seconds:f64,pub prior:Vec<[f64;2]>,pub radius:Vec<f64>}
fn smooth(x:f64)->f64{let x=x.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
fn seed(s:&Source,j:usize,start:f64,radius:f64)->C{let t=(s.first_frame+j) as f64/s.fps;let old=C::new(s.prior[j][0],s.prior[j][1]);let target=boundary(std::f64::consts::PI-0.12,radius);old+(target-old)*smooth((t-start)/(s.join_seconds-start))}
/// Caller verifies score/source bytes and guards changes to the pre-route c
/// or its noncausal studio wobble. Exterior is enforced on the later arc,
/// not on this original blend into it.
pub fn apply_post2_join(frames:&mut [[f64;10]],fps:f64,c:Join,s:&Source)->Result<(), &'static str>{
 apply_post2_join_with_radius(frames,fps,c,s,Radius::default())
}
/// Jointly replay join timing and the same radius controls used by the arc.
pub fn apply_post2_join_with_radius(frames:&mut [[f64;10]],fps:f64,c:Join,s:&Source,radius_control:Radius)->Result<(), &'static str>{
 if fps!=60.0||frames.len()!=33856||s.fps!=fps||s.reference_sha256!=SCORE||s.prior_sha256!=PRIOR||s.first_frame!=16680||s.end_frame_exclusive!=16896||s.reference_start!=280.0||s.join_seconds!=281.6||s.prior.len()!=216||s.radius.len()!=216||s.prior.iter().flatten().chain(&s.radius).any(|x|!x.is_finite())||s.radius.iter().any(|x|*x<=1.0)||c.reference_start_seconds!=280.0||!c.start_seconds.is_finite()||!(278.0..=281.5).contains(&c.start_seconds){return Err("Invalid Post 2 join source or start")}
 radius_control.validate()?;if c.start_seconds==280.0&&radius_control.unchanged(){return Ok(())}
 let mut values=Vec::with_capacity(216);for i in s.first_frame..s.end_frame_exclusive{let j=i-s.first_frame;let old=seed(s,j,280.0,s.radius[j]);let new=seed(s,j,c.start_seconds,radius_control.at(s.radius[j])?);let z=if new==old{C::new(frames[i][0],frames[i][1])}else{C::new(frames[i][0],frames[i][1])+new-old};if !z.re.is_finite()||!z.im.is_finite(){return Err("Invalid Post 2 join output")};values.push([z.re,z.im])}
 for (f,z) in frames[s.first_frame..s.end_frame_exclusive].iter_mut().zip(values){f[0]=z[0];f[1]=z[1]}Ok(())
}

/// Atomically apply one radius setting to both the approach and arc.
pub fn apply_post2_joint(frames:&mut [[f64;10]],fps:f64,join:Join,join_source:&Source,arc:&ArcPower,arc_source:&ArcSource,radius:Radius)->Result<(), &'static str>{
 let mut result=frames.to_vec();apply_post2_join_with_radius(&mut result,fps,join,join_source,radius)?;apply_post2_arc_with_radius(&mut result,fps,arc,arc_source,radius)?;frames.copy_from_slice(&result);Ok(())
}

#[cfg(test)]mod tests{use super::*;use serde_json::Value;use crate::choreography::Interpolation;use crate::choreography_post2_arc::{apply_post2_arc,ArcPower,Source as ArcSource};
#[test]fn source_and_arc_composition(){let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/post2-join-source.json")).unwrap();let arc:ArcSource=serde_json::from_str(include_str!("../../docs/research/lateralus/post2-cardioid-source.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();for i in 16680..16896{let z=seed(&s,i-16680,280.0,s.radius[i-16680]);assert!((z.re-original[i][0]).hypot(z.im-original[i][1])<1e-12,"frame {i}")}
 let mut j=Join{start_seconds:280.0,reference_start_seconds:280.0};let mut a=original.clone();apply_post2_join(&mut a,60.,j,&s).unwrap();assert_eq!(a,original);j.start_seconds=279.0;let c=ArcPower{power:3.0,reference_power:2.1,interpolation:Interpolation::Linear,keyframes:vec![],end_angle:0.35,reference_end_angle:0.18};let mut b=original.clone();apply_post2_join(&mut a,60.,j,&s).unwrap();apply_post2_arc(&mut a,60.,&c,&arc).unwrap();apply_post2_arc(&mut b,60.,&c,&arc).unwrap();apply_post2_join(&mut b,60.,j,&s).unwrap();assert_eq!(a,b);assert_ne!(a[16770][0],original[16770][0]);assert_eq!(a[16679],original[16679]);assert_eq!(a[16896],original[16896]);assert_eq!(a[17340],original[17340]);let saved=a.clone();j.start_seconds=277.0;assert!(apply_post2_join(&mut a,60.,j,&s).is_err());assert_eq!(a,saved);
 j.start_seconds=279.0;let radius=Radius{base:1.014,reference_base:1.012,noise_gain:0.006,reference_noise_gain:0.004};let mut both=original.clone();apply_post2_joint(&mut both,60.,j,&s,&c,&arc,radius).unwrap();let probe:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/post2-radius-probe.json")).unwrap();for (name,first) in [("join_seed",16680),("arc_seed",16896)]{for (j,z) in probe[name].as_array().unwrap().iter().enumerate(){for k in 0..2{assert!((both[first+j][k]-z[k].as_f64().unwrap()).abs()<2e-12,"frame {}",first+j)}}}for k in 0..2{assert!((both[17339][k]-probe["snap"][k].as_f64().unwrap()).abs()<2e-12)}assert_eq!(both[17340],original[17340]);let saved=both.clone();let invalid=Radius{base:1.001,noise_gain:0.01,..radius};assert!(apply_post2_joint(&mut both,60.,j,&s,&c,&arc,invalid).is_err());assert_eq!(both,saved);
}}
