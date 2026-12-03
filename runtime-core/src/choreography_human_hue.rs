//! Continuous-time Human palette phase overlay from the historical page.
fn septic(x:f64)->f64{let x=x.clamp(0.,1.);x.powi(4)*(35.+x*(-84.+x*(70.-20.*x)))}
/// Additive palette cycles; caller supplies the current audio time.
pub fn human_hue_addition(time:f64,blue:f64,orange:f64)->Result<f64,&'static str>{
 if !time.is_finite()||!blue.is_finite()||!orange.is_finite()||!(0.0..=1.0).contains(&blue)||!(0.0..=1.0).contains(&orange){return Err("Invalid Human hue overlay")}
 Ok((blue*septic((time-397.5)/1.5)-orange*septic((time-398.9)/1.65))*(1.-septic((time-400.95)/1.05)))
}
#[cfg(test)]mod tests{use super::*;
#[test]fn original_and_continuous(){for i in 0..5000{let t=390.+i as f64/300.;let s=|x:f64|{let x=x.clamp(0.,1.);x*x*x*x*(35.+x*(-84.+x*(70.-20.*x)))};let expected=(0.5*s((t-397.5)/1.5)-0.4*s((t-398.9)/1.65))*(1.-s((t-400.95)/1.05));assert!((human_hue_addition(t,0.5,0.4).unwrap()-expected).abs()<1e-15)}assert_eq!(human_hue_addition(396.,0.5,0.4).unwrap(),0.);assert_eq!(human_hue_addition(403.,0.5,0.4).unwrap(),0.);assert!(human_hue_addition(399.,1.1,0.4).is_err())}
}
