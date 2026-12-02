//! First source-backed batch adapter. Its runtime gate reruns both the neutral
//! and an independently implemented legacy edited-gain comparison.
use sha2::{Digest,Sha256};
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_chorus2_brightness::{apply_chorus2_brightness_high,Source};
use crate::choreography_chorus2_brightness_routing::Chorus2BrightnessFixture;
use crate::choreography_finale_brightness_routing::FinaleBrightnessFixture;
use crate::choreography_finale_brightness::{apply_finale_brightness_drives,Plan as FinalePlan,Source as FinaleSource};
use crate::choreography_finale_brightness::Gain;
use crate::choreography_routing::Authored;
use crate::choreography_routing_batch::{Adapter,Evidence,VerifiedProvider};
use crate::choreography_recorded_additive::{DriveSpec,RecordedAdditiveFixture,RecordingSpec};

pub struct Chorus2HighAdapter<'a>{pub score:&'a [u8],pub drive:&'a [u8],pub chorus:&'a [u8],pub solo:&'a [u8]}
fn hash(bytes:&[u8])->String{format!("{:x}",Sha256::digest(bytes))}
impl Adapter for Chorus2HighAdapter<'_>{
 fn id(&self)->&str{"chorus2_high_brightness"}
 fn verify(&self)->Result<VerifiedProvider,String>{
  let fixture=Chorus2BrightnessFixture::from_pinned_bytes(self.score,self.drive,self.chorus,self.solo)?;
  let source:Source=serde_json::from_slice(self.drive).map_err(|e|e.to_string())?;
  let score:serde_json::Value=serde_json::from_slice(self.score).map_err(|e|e.to_string())?;
  let mut frames:Vec<[f64;10]>=serde_json::from_value(score.get("frames").cloned().ok_or("missing score frames")?).map_err(|e|e.to_string())?;
  let original=frames.clone();let gain=Gain{gain:0.09,reference_gain:0.18,interpolation:Interpolation::Linear,keyframes:Vec::<Keyframe>::new()};
  apply_chorus2_brightness_high(&mut frames,60.0,&gain,&source,&source.reference_sha256,&source.bands_sha256)?;
  let mut edited=fixture.document.clone();edited.routes.iter_mut().find(|r|r.id=="color.brightness.high").ok_or("missing high route")?.depth.authored=Authored::Constant{value:0.09};
  let mut max=0.0_f64;let mut exact=true;for i in 13862..14918 {let (neutral,_)=fixture.evaluate_frame(i,&fixture.document)?;let (v,_)=fixture.evaluate_frame(i,&edited)?;exact&=neutral.to_bits()==original[i][7].to_bits();max=max.max((v-frames[i][7]).abs());}
  Ok(VerifiedProvider{document:fixture.document,evidence:Evidence{score_sha256:hash(self.score),source_sha256:vec![hash(self.drive),hash(self.chorus),hash(self.solo)],fps:60,first_frame:13862,end_frame_exclusive:14918,frames_verified:1056,neutral_bit_exact:exact,edited_max_abs_error:max}})
 }
}
pub fn held_spec()->RecordingSpec{RecordingSpec{score_sha256:"adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565".into(),bands_sha256:"25671e10faee6c6372ed8f46e95fc80035f829254d7e515995aba4560996271a".into(),drive_sha256:"cff7dfed0a3e45b3a2a7e239d5e10bc4acbbdc8a064acf2e93bd0b9e06d226e7".into(),components_sha256:"4723cfcec21f4e0cab0b7535a526935e7ce7430db8757e2f95c29aec471ff567".into(),first_frame:31860,end_frame_exclusive:33856,drives:vec![DriveSpec{source_id:"studio.held.low.brightness_response".into(),route_id:"color.brightness.held_chord_low".into(),label:"Held chord low".into(),drive_field:"drive".into(),component_id:"low_band".into(),reference_gain_field:"reference_gain".into(),reference_gain:0.31}]}}
pub struct HeldAdapter<'a>{pub score:&'a [u8],pub drive:&'a [u8],pub components:&'a [u8]}
impl Adapter for HeldAdapter<'_>{
 fn id(&self)->&str{"held_brightness_low"}
 fn verify(&self)->Result<VerifiedProvider,String>{
  let fixture=RecordedAdditiveFixture::from_pinned_bytes(self.score,self.drive,self.components,&held_spec())?;
  let source:crate::choreography_held_brightness::Source=serde_json::from_slice(self.drive).map_err(|e|e.to_string())?;
  let score:serde_json::Value=serde_json::from_slice(self.score).map_err(|e|e.to_string())?;let mut frames:Vec<[f64;10]>=serde_json::from_value(score.get("frames").cloned().ok_or("missing score frames")?).map_err(|e|e.to_string())?;let original=frames.clone();
  let gain=Gain{gain:0.1,reference_gain:0.31,interpolation:Interpolation::Quintic,keyframes:vec![Keyframe{time:531.0,value:0.1},Keyframe{time:564.0,value:0.2}]};crate::choreography_held_brightness::apply_held_brightness_low(&mut frames,60.0,&gain,&source,&source.reference_sha256,&source.bands_sha256)?;
  let mut edited=fixture.document.clone();edited.routes[0].depth.authored=Authored::Envelope{interpolation:crate::choreography_routing::Interpolation::Quintic,keys:vec![crate::choreography_routing::Key{id:"a".into(),time:531.0,value:0.1},crate::choreography_routing::Key{id:"b".into(),time:564.0,value:0.2}],fallback:Some(0.1)};
  let mut max=0.0_f64;let mut exact=true;for i in 31860..33856{let (neutral,_)=fixture.evaluate_frame(i,&fixture.document)?;let (v,_)=fixture.evaluate_frame(i,&edited)?;exact&=neutral.to_bits()==original[i][7].to_bits();max=max.max((v-frames[i][7]).abs());}
  Ok(VerifiedProvider{document:fixture.document,evidence:Evidence{score_sha256:hash(self.score),source_sha256:vec![hash(self.drive),hash(self.components)],fps:60,first_frame:31860,end_frame_exclusive:33856,frames_verified:1996,neutral_bit_exact:exact,edited_max_abs_error:max}})
 }
}
pub struct FinaleAdapter<'a>{pub score:&'a [u8],pub drive:&'a [u8],pub components:[&'a [u8];6]}
impl Adapter for FinaleAdapter<'_>{
 fn id(&self)->&str{"finale_brightness"}
 fn verify(&self)->Result<VerifiedProvider,String>{
  let fixture=FinaleBrightnessFixture::from_pinned_bytes(self.score,self.drive,self.components)?;let source:FinaleSource=serde_json::from_slice(self.drive).map_err(|e|e.to_string())?;
  let score:serde_json::Value=serde_json::from_slice(self.score).map_err(|e|e.to_string())?;let mut frames:Vec<[f64;10]>=serde_json::from_value(score.get("frames").cloned().ok_or("missing score frames")?).map_err(|e|e.to_string())?;let original=frames.clone();
  let low=Gain{gain:0.05,reference_gain:0.1,interpolation:Interpolation::Quintic,keyframes:vec![Keyframe{time:439.0,value:0.05},Keyframe{time:501.0,value:0.07}]};let kick=Gain{gain:0.04,reference_gain:0.08,interpolation:Interpolation::Linear,keyframes:vec![]};apply_finale_brightness_drives(&mut frames,60.0,&FinalePlan{low,kick},&source,&source.reference_sha256,&source.bands_sha256)?;
  let mut edited=fixture.document.clone();edited.routes.iter_mut().find(|r|r.id=="color.brightness.finale_low").ok_or("missing finale low route")?.depth.authored=Authored::Envelope{interpolation:crate::choreography_routing::Interpolation::Quintic,keys:vec![crate::choreography_routing::Key{id:"a".into(),time:439.0,value:0.05},crate::choreography_routing::Key{id:"b".into(),time:501.0,value:0.07}],fallback:Some(0.05)};edited.routes.iter_mut().find(|r|r.id=="color.brightness.finale_kick").ok_or("missing finale kick route")?.depth.authored=Authored::Constant{value:0.04};
  let mut max=0.0_f64;let mut exact=true;for i in 26340..30047{let (neutral,_)=fixture.evaluate_frame(i,&fixture.document)?;let (v,_)=fixture.evaluate_frame(i,&edited)?;exact&=neutral.to_bits()==original[i][7].to_bits();max=max.max((v-frames[i][7]).abs());}
  let mut sources=vec![hash(self.drive)];sources.extend(self.components.iter().map(|s|hash(s)));
  Ok(VerifiedProvider{document:fixture.document,evidence:Evidence{score_sha256:hash(self.score),source_sha256:sources,fps:60,first_frame:26340,end_frame_exclusive:30047,frames_verified:3707,neutral_bit_exact:exact,edited_max_abs_error:max}})
 }
}
