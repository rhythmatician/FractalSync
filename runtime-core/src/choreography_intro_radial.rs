//! Recorded intro seed radial response, including the guitar-swell landing.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntroRadial{pub gain:f64,pub reference_gain:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)] pub struct Source{pub fps:f64,pub first_frame:usize,pub reference_gain:f64,pub contribution:Vec<[f64;2]>}
pub fn apply_intro_radial(frames:&mut [[f64;10]],fps:f64,g:IntroRadial,source:&Source)->Result<(), &'static str>{
 if fps!=60.0||source.fps!=fps||source.first_frame!=0||source.contribution.len()!=4405||source.contribution.len()>frames.len()||source.reference_gain!=0.19||g.reference_gain!=0.19||!g.gain.is_finite(){return Err("Invalid intro radial source or gain")}
 validate(&g.keyframes)?;
 if (g.keyframes.is_empty()&&g.gain==g.reference_gain)||(!g.keyframes.is_empty()&&g.keyframes.iter().all(|k|k.value==g.reference_gain)){return Ok(())}
 let scales:Vec<f64>=(0..source.contribution.len()).map(|i|sample(&g.keyframes,g.interpolation,g.gain,i as f64/fps)/g.reference_gain-1.0).collect();
 for (i,v) in source.contribution.iter().enumerate(){for axis in 0..2{if !(frames[i][axis]+scales[i]*v[axis]).is_finite(){return Err("Intro radial gain makes seed nonfinite")}}}
 for (i,v) in source.contribution.iter().enumerate(){for axis in 0..2{frames[i][axis]+=scales[i]*v[axis]}}
 Ok(())
}
