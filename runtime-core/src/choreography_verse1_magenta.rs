//! Original Verse 1 magenta response on the pinned studio path.
pub use crate::choreography_verse1_cyan::{Cyan as Magenta,Source};
use crate::choreography_verse1_cyan::apply_response;

/// Caller hash-checks source/score and guards other unverified seed edits.
/// Cyan and magenta source responses were checked for joint composition;
/// attracting-lobe membership remains uncertified.
pub fn apply_verse1_magenta(frames:&mut [[f64;10]],fps:f64,c:Magenta,s:&Source)->Result<(), &'static str>{apply_response(frames,fps,c,s,0.14,0.28)}

#[cfg(test)]mod tests{use super::*;use crate::choreography::{Interpolation,Keyframe};use crate::choreography_verse1_cyan::{apply_verse1_cyan,Cyan};use serde_json::Value;
#[test]fn keyed_source_and_cyan_composition(){let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/verse1-magenta-gain-inputs.json")).unwrap();let cyan:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/verse1-cyan-gain-inputs.json")).unwrap();let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=score["frames"].as_array().unwrap().iter().map(|r|std::array::from_fn(|i|r[i].as_f64().unwrap())).collect();
 let mut m=Magenta{gain:0.14,reference_gain:0.14,interpolation:Interpolation::Linear,keyframes:vec![]};let mut a=original.clone();apply_verse1_magenta(&mut a,60.,m.clone(),&s).unwrap();assert_eq!(a,original);m.gain=0.28;let c=Cyan{gain:0.96,reference_gain:0.48,interpolation:Interpolation::Linear,keyframes:vec![]};apply_verse1_magenta(&mut a,60.,m.clone(),&s).unwrap();apply_verse1_cyan(&mut a,60.,c.clone(),&cyan).unwrap();let mut b=original.clone();apply_verse1_cyan(&mut b,60.,c,&cyan).unwrap();apply_verse1_magenta(&mut b,60.,m.clone(),&s).unwrap();assert!(a.iter().zip(&b).all(|(x,y)|(x[0]-y[0]).abs()<1e-14&&(x[1]-y[1]).abs()<1e-14));assert_eq!(a[5930],original[5930]);assert_eq!(a[9160],original[9160]);assert_eq!(a[13862],original[13862]);
 let mut standalone=original.clone();apply_verse1_magenta(&mut standalone,60.,m.clone(),&s).unwrap();let mut keyed=original.clone();m.keyframes=vec![Keyframe{time:90.,value:0.28},Keyframe{time:240.,value:0.28}];apply_verse1_magenta(&mut keyed,60.,m.clone(),&s).unwrap();assert_eq!(keyed,standalone);let before=keyed.clone();m.keyframes[0].value=0.3;assert!(apply_verse1_magenta(&mut keyed,60.,m,&s).is_err());assert_eq!(before,keyed);
}}
