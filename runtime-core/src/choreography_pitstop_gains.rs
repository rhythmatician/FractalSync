//! Captured Solo 2 pit-stop requests with their joint cardioid limiter.
use serde::Deserialize;
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_gain_curve::{sample,validate};
#[derive(Clone,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PitstopGains{pub cyan:f64,pub magenta:f64,pub reference_cyan:f64,pub reference_magenta:f64,#[serde(default)]pub interpolation:Interpolation,#[serde(default)]pub cyan_keyframes:Vec<Keyframe>,#[serde(default)]pub magenta_keyframes:Vec<Keyframe>}
#[derive(Debug,Deserialize)] pub struct Source{pub fps:f64,pub first_frame:usize,pub frames:Vec<Frame>}
#[derive(Debug,Deserialize)] pub struct Frame{pub authored:[f64;2],pub cyan_request:[f64;2],pub magenta_request:[f64;2],#[serde(rename="final")] pub recorded_final:[f64;2]}
fn inside(x:f64,y:f64)->bool{let q=(x-0.25).powi(2)+y*y;q*(q+x-0.25)<=y*y/4.0}
pub fn apply_pitstop_gains(frames:&mut [[f64;10]],fps:f64,g:PitstopGains,s:&Source)->Result<(), &'static str>{
 if fps!=60.0||s.fps!=fps||s.first_frame!=432*60||s.frames.len()!=421||s.first_frame+420>frames.len()||g.reference_cyan!=0.030||g.reference_magenta!=0.022||!g.cyan.is_finite()||!g.magenta.is_finite(){return Err("Invalid pit-stop source or gains")}
 validate(&g.cyan_keyframes)?;validate(&g.magenta_keyframes)?;
 let cyan_unchanged=if g.cyan_keyframes.is_empty(){g.cyan==g.reference_cyan}else{g.cyan_keyframes.iter().all(|k|k.value==g.reference_cyan)};
 let magenta_unchanged=if g.magenta_keyframes.is_empty(){g.magenta==g.reference_magenta}else{g.magenta_keyframes.iter().all(|k|k.value==g.reference_magenta)};
 if cyan_unchanged&&magenta_unchanged{return Ok(())}
 let mut updates=Vec::with_capacity(420);
 for (i,f) in s.frames.iter().take(420).enumerate(){
  let t=(s.first_frame+i) as f64/fps;let cyan=sample(&g.cyan_keyframes,g.interpolation,g.cyan,t);let magenta=sample(&g.magenta_keyframes,g.interpolation,g.magenta,t);
  let d=[f.cyan_request[0]*cyan/g.reference_cyan+f.magenta_request[0]*magenta/g.reference_magenta,f.cyan_request[1]*cyan/g.reference_cyan+f.magenta_request[1]*magenta/g.reference_magenta];
  let mut factor=1.0;for _ in 0..18{if inside(f.authored[0]+factor*d[0],f.authored[1]+factor*d[1]){factor*=0.5}}
  if inside(f.authored[0]+factor*d[0],f.authored[1]+factor*d[1]){return Err("Pit-stop gain cannot stay outside the cardioid after 18 limiter steps")}
  let out=[frames[s.first_frame+i][0]+f.authored[0]+factor*d[0]-f.recorded_final[0],frames[s.first_frame+i][1]+f.authored[1]+factor*d[1]-f.recorded_final[1]];
  if out.iter().any(|x|!x.is_finite()){return Err("Pit-stop gain makes seed nonfinite")}; updates.push(out);
 }
 for (i,value) in updates.into_iter().enumerate(){frames[s.first_frame+i][0]=value[0];frames[s.first_frame+i][1]=value[1];}
 Ok(())
}
