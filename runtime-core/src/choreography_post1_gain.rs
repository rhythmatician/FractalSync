//! Recorded Post 1 low-band radial contribution, with historical handoffs.
use serde::Deserialize;
#[derive(Clone,Copy,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Post1Gain{pub gain:f64,pub reference_gain:f64}
#[derive(Debug,Deserialize)] pub struct Source{pub fps:f64,pub first_frame:usize,pub reference_gain:f64,pub contribution:Vec<[f64;2]>}
pub fn apply_post1_gain(frames:&mut [[f64;10]],fps:f64,g:Post1Gain,source:&Source)->Result<(), &'static str>{
 if fps!=60.0||source.fps!=fps||source.first_frame!=10198||source.contribution.len()!=565||source.first_frame+source.contribution.len()>frames.len()||source.reference_gain!=0.09||g.reference_gain!=0.09||!g.gain.is_finite(){return Err("Invalid Post 1 source or gain")}
 if g.gain==g.reference_gain{return Ok(())}
 let scale=g.gain/g.reference_gain-1.0;
 for (i,v) in source.contribution.iter().enumerate(){for axis in 0..2{if !(frames[source.first_frame+i][axis]+scale*v[axis]).is_finite(){return Err("Post 1 gain makes seed nonfinite")}}}
 for (i,v) in source.contribution.iter().enumerate(){for axis in 0..2{frames[source.first_frame+i][axis]+=scale*v[axis]}}
 Ok(())
}
