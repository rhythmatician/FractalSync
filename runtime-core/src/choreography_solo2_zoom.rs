//! Original Solo 2 zoom target and coupled source-clock rotation state.
//! Studio live rehearsal only; frozen insert/export is unsupported.
use crate::choreography_swing_rotation::{apply_swing_rotation_live_with_overrides,SwingRotationSource};
use crate::choreography_solo2_rotation::solo2_rotation_offsets;
use crate::choreography_live_roll::LiveRollSource;
fn s5(x:f64)->f64{let u=x.clamp(0.,1.);u*u*u*(10.+u*(-15.+6.*u))}
fn s7(x:f64)->f64{let u=x.clamp(0.,1.);u.powi(4)*(35.+u*(-84.+u*(70.-20.*u)))}
/// Caller binds score and source identities, and rejects competing seed,
/// zoom, camera, rotation or selected live-geometry changes.
pub fn apply_solo2_zoom_live(frames:&mut [[f64;10]],swing:&SwingRotationSource,live:&LiveRollSource,reference_hash:&str,live_source_hash:&str,target:f64)->Result<(),String>{
 apply_solo2_camera_live(frames,swing,live,reference_hash,live_source_hash,target,0.46)
}
/// Recompute zoom and rotation rate in one original gate recurrence.
pub fn apply_solo2_camera_live(frames:&mut [[f64;10]],swing:&SwingRotationSource,live:&LiveRollSource,reference_hash:&str,live_source_hash:&str,target:f64,rate:f64)->Result<(),String>{
 if swing.reference_sha256!=reference_hash||swing.fps!=60||swing.first_frame!=372*60||swing.gate_zoom.len()!=swing.desired.len()||swing.gate_zoom.len()<4086||frames.len()<531*60+1{return Err("Solo 2 zoom source or clock mismatch".into())}
 if !target.is_finite()||!(3.0..=5.0).contains(&target)||!rate.is_finite()||!(0.44..=0.48).contains(&rate)||swing.gate_zoom.iter().any(|z|!z.is_finite()||*z<=0.){return Err("Invalid Solo 2 zoom target or gate".into())}if target==3.7&&rate==0.46{return Ok(())}
 let mut gate=swing.gate_zoom.clone();let mut delta=vec![0.;frames.len()];
 for i in (405.3*60.) as usize..(440.1*60.) as usize{let t=i as f64/60.;let w=s5((t-405.3)/0.7)*(1.-s5((t-439.)/0.7));let j=i-swing.first_frame;let old=gate[j];gate[j]*=(target/3.7).powf(w);delta[i]=gate[j]-old;}
 let before=delta.clone();for i in (437.5*60.) as usize..=(440.*60.) as usize{let t=i as f64/60.;let shift=0.75*s7((t-437.5)/0.75)*(1.-s7(t-439.));let x=(t+shift)*60.;let j=x.floor() as usize;let f=x-j as f64;delta[i]=before[j]*(1.-f)+before[j+1]*f;}
 let mut pending=frames.to_vec();for i in (405.3*60.) as usize..(440.1*60.) as usize{pending[i][4]+=delta[i];if !pending[i][4].is_finite()||pending[i][4]<=0.{return Err("Invalid Solo 2 zoom output".into())}}
 let offsets=solo2_rotation_offsets(swing,rate);
 apply_swing_rotation_live_with_overrides(&mut pending,swing,live,reference_hash,live_source_hash,-1.1,Some((swing.initial_zoom,&gate)),Some(&offsets))?;
 for i in 1..=531*60{let turns=(pending[i][9]-pending[i-1][9]).abs()>1e-10;let old_turns=(frames[i][9]-frames[i-1][9]).abs()>1e-10;if turns&&pending[i][4]<2.5&&(frames[i][4]>=2.5||!old_turns){return Err(format!("Solo 2 zoom would introduce rotation below 2.5x at {i}"))}}
 frames.copy_from_slice(&pending);Ok(())
}
#[cfg(test)]mod joint_tests{use super::*;
 #[test]fn source_seed_pitstops_and_camera_compose(){
  use crate::choreography::{Interpolation};use crate::choreography_verse1_cyan::Cyan;use crate::choreography_pitstop_gains::PitstopGains;use crate::choreography_solo2_joint::{Source,apply_solo2_joint};
  let s:SwingRotationSource=serde_json::from_str(include_str!("../../docs/research/lateralus/swing-long-rotation-inputs.json")).unwrap();let l:LiveRollSource=serde_json::from_str(include_str!("../../docs/research/lateralus/swing-live-roll-geometry.json")).unwrap();let input:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/solo2-joint-source.json")).unwrap();let score:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let frames:Vec<[f64;10]>=serde_json::from_value(score["frames"].clone()).unwrap();let mut actual=frames.clone();
  let c=Cyan{gain:0.0028,reference_gain:0.0014,interpolation:Interpolation::Linear,keyframes:vec![]};let m=Cyan{gain:0.01,reference_gain:0.005,interpolation:Interpolation::Linear,keyframes:vec![]};let r=Cyan{gain:0.008,reference_gain:0.004,interpolation:Interpolation::Linear,keyframes:vec![]};let pit=PitstopGains{cyan:0.045,magenta:0.011,reference_cyan:0.03,reference_magenta:0.022,interpolation:Interpolation::Linear,cyan_keyframes:vec![],magenta_keyframes:vec![]};
  apply_solo2_joint(&mut actual,60.,Some(&c),Some(&m),Some(&r),Some(&pit),&input).unwrap();apply_solo2_camera_live(&mut actual,&s,&l,&s.reference_sha256,&l.source_sha256,3.9,0.47).unwrap();
  let cp:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/solo2-joint-source.json")).unwrap();for(j,z)in cp["probe_combined"].as_array().unwrap().iter().enumerate().take(420){let i=25920+j;assert!((actual[i][0]-z[0].as_f64().unwrap()).hypot(actual[i][1]-z[1].as_f64().unwrap())<2e-12,"seed {i}");}
  let p:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/solo2-joint-camera-probe.json")).unwrap();let rows=p["deltas"].as_array().unwrap();let first=p["first_frame"].as_u64().unwrap()as usize;for(j,row)in rows.iter().enumerate(){let v=row.as_array().unwrap();for(k,c)in[2,3,4,9].iter().enumerate(){assert!((actual[first+j][*c]-frames[first+j][*c]-v[k].as_f64().unwrap()).abs()<1e-11,"camera {}",first+j);}}
  for i in 26340..=531*60{assert_eq!(&actual[i][..2],&frames[i][..2]);}
 }
 #[test]fn joint_original_generator_and_live_probe(){
  let s:SwingRotationSource=serde_json::from_str(include_str!("../../docs/research/lateralus/swing-long-rotation-inputs.json")).unwrap();let l:LiveRollSource=serde_json::from_str(include_str!("../../docs/research/lateralus/swing-live-roll-geometry.json")).unwrap();let score:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let frames:Vec<[f64;10]>=serde_json::from_value(score["frames"].clone()).unwrap();let mut a=frames.clone();
  apply_solo2_camera_live(&mut a,&s,&l,&s.reference_sha256,&l.source_sha256,3.9,0.47).unwrap();let p:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/solo2-joint-camera-probe.json")).unwrap();let rows=p["deltas"].as_array().unwrap();let first=p["first_frame"].as_u64().unwrap()as usize;let mut max=0.0_f64;for(j,row)in rows.iter().enumerate(){let v=row.as_array().unwrap();for(k,c)in[2,3,4,9].iter().enumerate(){max=max.max((a[first+j][*c]-frames[first+j][*c]-v[k].as_f64().unwrap()).abs());}}assert!(max<1e-11,"joint max {max}");
  let mut only_rate=frames.clone();apply_solo2_camera_live(&mut only_rate,&s,&l,&s.reference_sha256,&l.source_sha256,3.7,0.47).unwrap();let mut prior_rate=frames.clone();crate::choreography_solo2_rotation::apply_solo2_rotation_live(&mut prior_rate,&s,&l,&s.reference_sha256,&l.source_sha256,0.47).unwrap();assert_eq!(only_rate,prior_rate);
  let original=a.clone();assert!(apply_solo2_camera_live(&mut a,&s,&l,"bad",&l.source_sha256,3.9,0.47).is_err());assert_eq!(a,original);
 }

}
#[cfg(test)]mod tests{use super::*;#[test]fn actual_source_and_live_probe(){let s:SwingRotationSource=serde_json::from_str(include_str!("../../docs/research/lateralus/swing-long-rotation-inputs.json")).unwrap();let l:LiveRollSource=serde_json::from_str(include_str!("../../docs/research/lateralus/swing-live-roll-geometry.json")).unwrap();let score:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let frames:Vec<[f64;10]>=serde_json::from_value(score["frames"].clone()).unwrap();let mut a=frames.clone();apply_solo2_zoom_live(&mut a,&s,&l,&s.reference_sha256,&l.source_sha256,3.7).unwrap();assert_eq!(a,frames);assert!(apply_solo2_zoom_live(&mut a,&s,&l,"bad",&l.source_sha256,3.9).is_err());assert_eq!(a,frames);assert!(apply_solo2_zoom_live(&mut a,&s,&l,&s.reference_sha256,&l.source_sha256,9.0).is_err());assert_eq!(a,frames);apply_solo2_zoom_live(&mut a,&s,&l,&s.reference_sha256,&l.source_sha256,3.9).unwrap();let p:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/solo2-zoom-probe.json")).unwrap();let rows=p["deltas"].as_array().unwrap();let first=p["first_frame"].as_u64().unwrap()as usize;let mut max=0.0_f64;for(j,row)in rows.iter().enumerate(){let v=row.as_array().unwrap();for(k,c)in[2,3,4,9].iter().enumerate(){max=max.max((a[first+j][*c]-frames[first+j][*c]-v[k].as_f64().unwrap()).abs());}}assert!(max<1e-11,"max {max}");}}
