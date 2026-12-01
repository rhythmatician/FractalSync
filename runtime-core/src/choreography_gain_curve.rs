//! Shared sampling for song-clock automation of recovered routing gains.
use crate::choreography::{Interpolation,Keyframe};
pub fn validate(keys:&[Keyframe])->Result<(), &'static str>{
 if keys.iter().any(|k|!k.time.is_finite()||!k.value.is_finite()||k.time<0.0)||keys.windows(2).any(|w|w[0].time>=w[1].time){return Err("Gain keyframes must be finite and strictly time-ordered")}Ok(())
}
pub fn sample(keys:&[Keyframe],interpolation:Interpolation,constant:f64,t:f64)->f64{
 if keys.is_empty(){return constant}let right=keys.partition_point(|k|k.time<=t);if right==0{return keys[0].value}if right==keys.len(){return keys[right-1].value}let a=&keys[right-1];let b=&keys[right];let x=(t-a.time)/(b.time-a.time);let w=match interpolation{Interpolation::Linear=>x,Interpolation::Quintic=>x*x*x*(10.0+x*(-15.0+6.0*x)),Interpolation::Smooth=>x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))};a.value+(b.value-a.value)*w
}
