//! The continuous low-kick zoom mapping spanning pre-chorus 2 and chorus 2.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
use crate::choreography_chorus2_solo_zoom::Source as ChorusSource;

const REFERENCE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const BANDS:&str="7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884";
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KickZoom {pub gain:f64,pub reference_gain:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)]
pub struct PreSource {pub fps:f64,pub reference_sha256:String,pub bands_sha256:String,pub prechorus2:Window}
#[derive(Debug,Deserialize)]
pub struct Window {pub first_frame:usize,pub end_frame_exclusive:usize,pub kick_attack:Vec<f64>,pub kick_gain:Vec<f64>}
fn smooth(x:f64)->f64{let x=x.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}

/// The caller authenticates all source and score bytes, and guards any
/// unverified overlapping zoom/rotation operation. The attack is a recorded
/// studio feature, with filter state carried from the start of the song.
pub fn apply_chorus2_kick_zoom(frames:&mut [[f64;10]],fps:f64,c:&KickZoom,p:&PreSource,s:&ChorusSource)->Result<(), &'static str>{
 let w=&p.prechorus2;
 if fps!=60.0||frames.len()!=33856||p.fps!=fps||p.reference_sha256!=REFERENCE||p.bands_sha256!=BANDS||w.first_frame!=12213||w.end_frame_exclusive!=13862||w.kick_attack.len()!=1649||w.kick_gain.len()!=1649||s.fps!=fps||s.reference_sha256!=REFERENCE||s.bands_sha256!=BANDS||s.camera_source_sha256!="26150ddd94ec1d8b0f4c33fef91aed769345e256fcba16f44a241413b0fd40c0"||s.first_frame!=13862||s.end_frame_exclusive!=14819||s.kick_attack.len()!=957||c.reference_gain!=0.24||!c.gain.is_finite()||c.gain<0.0||c.keyframes.iter().any(|k|k.value<0.0)||w.kick_attack.iter().chain(&w.kick_gain).chain(&s.kick_attack).any(|v|!v.is_finite()||*v<0.0){return Err("Invalid Chorus 2 kick zoom source or gain")}
 validate(&c.keyframes)?;if c.keyframes.is_empty()&&c.gain==0.24{return Ok(())}
 let first=13748;let end=14073;let bar=9.0*0.705881/2.0;let mut values=Vec::with_capacity(end-first);
 for i in first..end {let t=i as f64/fps;let response=if i<w.end_frame_exclusive {let j=i-w.first_frame;w.kick_attack[j]*w.kick_gain[j]/0.24}else {s.kick_attack[i-s.first_frame]*(1.0-smooth((t-231.02-bar)/0.35))};let g=sample(&c.keyframes,c.interpolation,c.gain,t);let z=frames[i][4]*(1.0+g*response)/(1.0+0.24*response);if !z.is_finite()||z<=0.0||((frames[i][9]-frames[i-1][9]).abs()>1e-9 && z<2.5 && z+1e-12<frames[i][4].min(2.5)){return Err("Chorus 2 kick zoom worsens a rotation constraint")};values.push(z)}
 for (f,z) in frames[first..end].iter_mut().zip(values){f[4]=z}Ok(())
}

#[cfg(test)] mod tests {use super::*;use serde_json::Value;use crate::choreography_pre2_guitar_zoom::{apply_pre2_guitar_zoom,GuitarZoom,Source as GuitarSource};use crate::choreography_chorus2_solo_zoom::{apply_chorus2_solo_zoom_full,Chorus2SoloZoom};
#[test]fn continuous_handoff_and_keyed_composition(){
 let p:PreSource=serde_json::from_str(include_str!("../../docs/research/lateralus/pre2-post2-camera.json")).unwrap();let g:GuitarSource=serde_json::from_str(include_str!("../../docs/research/lateralus/pre2-post2-camera.json")).unwrap();let s:ChorusSource=serde_json::from_str(include_str!("../../docs/research/lateralus/chorus2-zoom-inputs.json")).unwrap();let v:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=v["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();
 let mut c=KickZoom{gain:0.24,reference_gain:0.24,interpolation:Interpolation::Linear,keyframes:vec![]};let mut a=original.clone();apply_chorus2_kick_zoom(&mut a,60.,&c,&p,&s).unwrap();assert_eq!(a,original);
 c.gain=0.48;let guitar=GuitarZoom{gain:0.42,reference_gain:0.21,interpolation:Interpolation::Linear,keyframes:vec![]};apply_chorus2_kick_zoom(&mut a,60.,&c,&p,&s).unwrap();apply_pre2_guitar_zoom(&mut a,60.,&guitar,&g).unwrap();let mut b=original.clone();apply_pre2_guitar_zoom(&mut b,60.,&guitar,&g).unwrap();apply_chorus2_kick_zoom(&mut b,60.,&c,&p,&s).unwrap();assert!(a.iter().zip(&b).all(|(x,y)|(x[4]-y[4]).abs()<1e-12));assert_eq!(a[13747],b[13747]);assert_eq!(a[14073],original[14073]);assert!((13862..14073).any(|i|(a[i][4]-original[i][4]).abs()>1e-5));
 let mut keyed=original.clone();c.keyframes=vec![Keyframe{time:229.,value:0.48},Keyframe{time:235.,value:0.48}];apply_chorus2_kick_zoom(&mut keyed,60.,&c,&p,&s).unwrap();let mut constant=original.clone();c.keyframes.clear();apply_chorus2_kick_zoom(&mut constant,60.,&c,&p,&s).unwrap();assert_eq!(keyed,constant);
 let control:Chorus2SoloZoom=serde_json::from_str(r#"{"start_seconds":246.98,"end_seconds":249.38,"reference_start_seconds":246.98,"reference_end_seconds":249.38,"peak_zoom":18.0}"#).unwrap();let mut x=original.clone();let mut y=original.clone();apply_chorus2_solo_zoom_full(&mut x,60.,control,Some(&s)).unwrap();apply_chorus2_kick_zoom(&mut x,60.,&c,&p,&s).unwrap();apply_chorus2_kick_zoom(&mut y,60.,&c,&p,&s).unwrap();apply_chorus2_solo_zoom_full(&mut y,60.,control,Some(&s)).unwrap();assert!(x.iter().zip(&y).all(|(a,b)|(a[4]-b[4]).abs()<1e-12));
}}
