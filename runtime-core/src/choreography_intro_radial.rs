//! Recorded intro seed radial response, including the guitar-swell landing.
use serde::Deserialize;
#[derive(Clone,Copy,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntroRadial{pub gain:f64,pub reference_gain:f64}
#[derive(Debug,Deserialize)] pub struct Source{pub fps:f64,pub first_frame:usize,pub reference_gain:f64,pub contribution:Vec<[f64;2]>}
pub fn apply_intro_radial(frames:&mut [[f64;10]],fps:f64,g:IntroRadial,source:&Source)->Result<(), &'static str>{
 if fps!=60.0||source.fps!=fps||source.first_frame!=0||source.contribution.len()!=4405||source.contribution.len()>frames.len()||source.reference_gain!=0.19||g.reference_gain!=0.19||!g.gain.is_finite(){return Err("Invalid intro radial source or gain")}
 if g.gain==g.reference_gain{return Ok(())}
 let scale=g.gain/g.reference_gain-1.0;
 for (i,v) in source.contribution.iter().enumerate(){for axis in 0..2{if !(frames[i][axis]+scale*v[axis]).is_finite(){return Err("Intro radial gain makes seed nonfinite")}}}
 for (i,v) in source.contribution.iter().enumerate(){for axis in 0..2{frames[i][axis]+=scale*v[axis]}}
 Ok(())
}
