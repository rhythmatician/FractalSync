//! Original Solo 2 source rotation rate, carried through the live camera.
//! Frozen offline footage/export is separate and unsupported.
use crate::choreography_swing_rotation::{apply_swing_rotation_live_with_overrides,SwingRotationSource};
use crate::choreography_live_roll::LiveRollSource;
fn smooth(x:f64)->f64{let u=x.clamp(0.,1.);u*u*u*(10.+u*(-15.+6.*u))}
pub(crate) fn solo2_rotation_offsets(s:&SwingRotationSource,rate:f64)->Vec<f64>{
 let mut offsets=vec![0.;s.desired.len()];for i in (405.3*60.)as usize..(439.7*60.)as usize{let t=i as f64/60.;let sensitivity=if t<439.{(t-405.3)*smooth((t-405.3)/0.7)}else{(439.-1e-7-405.3)*(1.-smooth((t-439.)/0.7))};offsets[i-s.first_frame]=(rate-0.46)*sensitivity;}offsets
}
/// Caller binds recorded sources and rejects competing c/camera edits.
pub fn apply_solo2_rotation_live(frames:&mut [[f64;10]],s:&SwingRotationSource,l:&LiveRollSource,reference_hash:&str,live_hash:&str,rate:f64)->Result<(),String>{
 if s.reference_sha256!=reference_hash||s.fps!=60||s.first_frame!=372*60||s.end_frame_exclusive!=527*60+1||s.desired.len()!=s.end_frame_exclusive-s.first_frame||frames.len()<531*60+1{return Err("Solo 2 rotation source or clock mismatch".into())}
 if !rate.is_finite()||!(0.44..=0.48).contains(&rate){return Err("Solo 2 rotation rate outside tested range".into())}if rate==0.46{return Ok(())}
 let offsets=solo2_rotation_offsets(s,rate);
 let mut pending=frames.to_vec();apply_swing_rotation_live_with_overrides(&mut pending,s,l,reference_hash,live_hash,-1.1,None,Some(&offsets))?;
 for i in 1..=531*60{let turns=(pending[i][9]-pending[i-1][9]).abs()>1e-10;let old_turns=(frames[i][9]-frames[i-1][9]).abs()>1e-10;if turns&&pending[i][4]<2.5&&(frames[i][4]>=2.5||!old_turns){return Err(format!("Solo 2 rotation would introduce turning below 2.5x at {i}"))}}
 frames.copy_from_slice(&pending);Ok(())
}
#[cfg(test)]mod tests{use super::*;#[test]fn original_generator_and_live_probe(){let s:SwingRotationSource=serde_json::from_str(include_str!("../../docs/research/lateralus/swing-long-rotation-inputs.json")).unwrap();let l:LiveRollSource=serde_json::from_str(include_str!("../../docs/research/lateralus/swing-live-roll-geometry.json")).unwrap();let score:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let frames:Vec<[f64;10]>=serde_json::from_value(score["frames"].clone()).unwrap();let mut a=frames.clone();apply_solo2_rotation_live(&mut a,&s,&l,&s.reference_sha256,&l.source_sha256,0.46).unwrap();assert_eq!(a,frames);assert!(apply_solo2_rotation_live(&mut a,&s,&l,"bad",&l.source_sha256,0.47).is_err());assert_eq!(a,frames);apply_solo2_rotation_live(&mut a,&s,&l,&s.reference_sha256,&l.source_sha256,0.47).unwrap();let p:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/solo2-rotation-probe.json")).unwrap();let rows=p["deltas"].as_array().unwrap();let first=p["first_frame"].as_u64().unwrap()as usize;let mut max=0.0_f64;for(j,row)in rows.iter().enumerate(){let v=row.as_array().unwrap();for(k,c)in[2,3,9].iter().enumerate(){max=max.max((a[first+j][*c]-frames[first+j][*c]-v[k].as_f64().unwrap()).abs());}}assert!(max<1e-11,"max {max}");}}
