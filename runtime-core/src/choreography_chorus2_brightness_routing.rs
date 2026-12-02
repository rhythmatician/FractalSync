//! Authenticated bounded typed brightness provider; its original baseline is
//! represented by verified 60 Hz samples, not an inferred analytic curve.
use std::collections::BTreeMap;
use serde::Deserialize;
use sha2::{Digest,Sha256};
use crate::choreography_additive_routing::{self as additive,AdditiveProjection};
use crate::choreography_routing::{ActiveInterval,Authored,Bounds,Clock,Composition,Coordinate,Depth,Document,EvidenceRange,EvidenceScope,Interpolation,Key,Parameter,Port,Provenance,Route,RouteEditPolicy,Semantic,SignalSample,Source,Unit};
const SCORE:&str="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565";
const HIGH:&str="d9d98a905950496f1aee6fa7f5552c1350afcfb54cc7fafff3abc44b6b9d42ad";
const CHORUS:&str="6ef4e35557adb55a06066bc0bb9d5634bef96760b10a498fcf8a736d5b8aae5a";
const SOLO:&str="3652b5ec7e40346ca0ae62f30a9eb756aed5343bc12d48ca5a8f736a656cb23c";
const BANDS:&str="25671e10faee6c6372ed8f46e95fc80035f829254d7e515995aba4560996271a";
#[derive(Deserialize)]struct Score{fps:f64,frames:Vec<[f64;10]>}
#[derive(Deserialize)]struct Drive{reference_sha256:String,bands_sha256:String,fps:u32,first_frame:usize,end_frame_inclusive:usize,reference_gain:f64,drive:Vec<f64>}
#[derive(Deserialize)]struct Component{id:String,values:Vec<f64>}
#[derive(Deserialize)]struct Components{reference_sha256:String,bands_sha256:String,sample_rate_hz:u32,components:Vec<Component>}
pub struct Chorus2BrightnessFixture{pub document:Document,score:Score,drive:Drive,held_low:Vec<f64>}
fn sha(bytes:&[u8])->String{format!("{:x}",Sha256::digest(bytes))}
fn bounds(min:f64,max:f64)->Bounds{Bounds{min,max}}
fn component<'a>(v:&'a Components,id:&str,len:usize)->Result<&'a [f64],String>{let mut matches=v.components.iter().filter(|c|c.id==id);let c=matches.next().ok_or("missing brightness component")?;if matches.next().is_some()||c.values.len()!=len||c.values.iter().any(|v|!v.is_finite()){return Err("invalid brightness component".into())}Ok(&c.values)}
impl Chorus2BrightnessFixture{
 pub fn from_pinned_bytes(score:&[u8],drive:&[u8],chorus:&[u8],solo:&[u8])->Result<Self,String>{
  if sha(score)!=SCORE||sha(drive)!=HIGH||sha(chorus)!=CHORUS||sha(solo)!=SOLO{return Err("brightness fixture source hash mismatch".into())}
  let score:Score=serde_json::from_slice(score).map_err(|e|e.to_string())?;let drive:Drive=serde_json::from_slice(drive).map_err(|e|e.to_string())?;let chorus:Components=serde_json::from_slice(chorus).map_err(|e|e.to_string())?;let solo:Components=serde_json::from_slice(solo).map_err(|e|e.to_string())?;
  if score.fps!=60.0||score.frames.len()!=33856||drive.reference_sha256!=SCORE||drive.bands_sha256!=BANDS||drive.fps!=60||drive.first_frame!=13862||drive.end_frame_inclusive!=14917||drive.reference_gain!=0.18||drive.drive.len()!=1056||drive.drive.iter().any(|v|!v.is_finite()||*v<0.0||*v>2.0)||[&chorus,&solo].iter().any(|x|x.reference_sha256!=SCORE||x.bands_sha256!=BANDS||x.sample_rate_hz!=60){return Err("brightness fixture metadata mismatch".into())}
  let base1=component(&chorus,"baseline",1014)?;let low=component(&chorus,"held_low",1014)?;let high1=component(&chorus,"high_band",1014)?;let base2=component(&solo,"baseline",1427)?;let high2=component(&solo,"outgoing_high",1427)?;
  let mut baseline=Vec::with_capacity(1056);let mut held_low=Vec::with_capacity(1056);
  for j in 0..1056 {let (base,held,high)=if j<1014{(base1[j],low[j],high1[j])}else{(base2[j-1014],0.0,high2[j-1014])};if (high-0.18*drive.drive[j]).abs()>2e-12||(base+held+high-score.frames[13862+j][7]).abs()>2e-12{return Err("brightness component parity mismatch".into())}baseline.push(Key{id:format!("brightness.reference.{j}"),time:(13862+j)as f64/60.0,value:base});held_low.push(held);}
  let source=|id:&str,label:&str,input:&str,extra:Vec<String>|Source{id:id.into(),label:label.into(),port:Port::Control{semantic:Semantic::SignedScalar,unit:Unit::NormalizedAmplitude,bounds:bounds(-2.0,2.0)},clock:Clock::SongSeconds,provenance:Provenance::RecordedStudio{score_sha256:SCORE.into(),input_sha256:input.into(),additional_input_sha256:extra}};
  let route=|id:&str,label:&str,src:&str,value:f64,max:f64|Route{id:id.into(),label:label.into(),source_id:src.into(),weight_source_id:None,parameter_id:"color.brightness".into(),depth:Depth{parameter_id:format!("{id}.depth"),label:format!("{label} depth"),unit:Unit::Unitless,bounds:bounds(0.0,max),authored:Authored::Constant{value}},bypassed:false,active_intervals:Some(vec![ActiveInterval{start_seconds:13862.0/60.0,end_seconds:14918.0/60.0}]),edit_policy:Some(RouteEditPolicy{depth_editable:id=="color.brightness.high",depth_automatable:id=="color.brightness.high",bypass_editable:false,removable:false})};
  let document=Document{version:1,evidence_scope:Some(EvidenceScope{fps:60,parameters:vec![EvidenceRange{id:"color.brightness".into(),first_frame:13862,end_frame_exclusive:14918}],sources:vec![EvidenceRange{id:"studio.high.brightness_response".into(),first_frame:13862,end_frame_exclusive:14918},EvidenceRange{id:"studio.held_low.brightness_response".into(),first_frame:13862,end_frame_exclusive:14918}]}),parameters:vec![Parameter{id:"color.brightness".into(),owner:"color".into(),label:"Brightness (sampled source baseline)".into(),timeline_parameter:Some("brightness".into()),authored_editable:Some(false),unit:Unit::Brightness,composition:Composition::Add,edit_coordinate:Coordinate::Linear,bounds:bounds(0.0,1.0),automation_eligible:true,modulation_eligible:true,authored:Authored::Envelope{interpolation:Interpolation::Linear,keys:baseline,fallback:None}}],sources:vec![source("studio.high.brightness_response","Recorded high-band response",HIGH,vec![CHORUS.into(),SOLO.into()]),source("studio.held_low.brightness_response","Recorded held low contribution",CHORUS,vec![])],routes:vec![route("color.brightness.high","High band","studio.high.brightness_response",0.18,1.0),route("color.brightness.held_low","Held low","studio.held_low.brightness_response",1.0,1.0)]};
  document.validate()?;Ok(Self{document,score,drive,held_low})
 }
 /// This bounded provider permits only editing the high-band depth; captured
 /// sampled baseline, held-low operation and provenance remain fixed.
 pub fn validate_pinned_document(&self,edited:&Document)->Result<(),String>{
  edited.validate()?;if edited.evidence_scope!=self.document.evidence_scope||edited.parameters!=self.document.parameters||edited.sources!=self.document.sources||edited.routes.len()!=2{return Err("brightness fixture descriptor changed".into())}
  for expected in &self.document.routes{let r=edited.routes.iter().find(|r|r.id==expected.id).ok_or("missing brightness route")?;let mut normalized=r.clone();if r.id=="color.brightness.high"{normalized.depth.authored=expected.depth.authored.clone()}if normalized!=*expected{return Err("unsupported brightness route change".into())}}
  Ok(())
 }
 pub fn evaluate_frame(&self,frame:usize,edited:&Document)->Result<(f64,AdditiveProjection),String>{
  self.validate_pinned_document(edited)?;if !(13862..14918).contains(&frame){return Err("brightness outside fixture coverage".into())}let j=frame-13862;
  let signals=BTreeMap::from([("studio.high.brightness_response".into(),SignalSample::Valid{value:self.drive.drive[j]}),("studio.held_low.brightness_response".into(),SignalSample::Valid{value:self.held_low[j]})]);let t=frame as f64/60.0;
  let reference=additive::evaluate(&self.document,"color.brightness",t,&signals)?;let mut projection=additive::evaluate(edited,"color.brightness",t,&signals)?;
  let resolved=additive::resolve_pinned(&reference,&projection,self.score.frames[frame][7],&edited.parameters[0].bounds)?;projection.resolved_physical=Some(resolved);Ok((resolved,projection))
 }
 pub fn signals(&self,frame:usize)->Option<BTreeMap<String,SignalSample>>{if !(13862..14918).contains(&frame){return None}let j=frame-13862;Some(BTreeMap::from([("studio.high.brightness_response".into(),SignalSample::Valid{value:self.drive.drive[j]}),("studio.held_low.brightness_response".into(),SignalSample::Valid{value:self.held_low[j]})]))}
}
#[cfg(test)]mod tests{
 use super::*;use crate::choreography::Interpolation as LegacyInterpolation;use crate::choreography_chorus2_brightness::{apply_chorus2_brightness_high,Source as LegacySource};use crate::choreography_finale_brightness::Gain;
 #[test]fn authentic_components_default_and_edited_gain_match_legacy(){
  let score=include_bytes!("../../docs/research/lateralus/choreography-snapshot.json");let drive=include_bytes!("../../docs/research/lateralus/chorus2-brightness-high-drive.json");let chorus=include_bytes!("../../docs/research/lateralus/choreography-chorus2-brightness-components.json");let solo=include_bytes!("../../docs/research/lateralus/choreography-solo1-brightness-components.json");
  let f=Chorus2BrightnessFixture::from_pinned_bytes(score,drive,chorus,solo).unwrap();let source:LegacySource=serde_json::from_slice(drive).unwrap();let mut legacy=f.score.frames.clone();let g=Gain{gain:0.09,reference_gain:0.18,interpolation:LegacyInterpolation::Linear,keyframes:vec![]};apply_chorus2_brightness_high(&mut legacy,60.0,&g,&source,SCORE,BANDS).unwrap();
  let mut edited=f.document.clone();edited.routes.iter_mut().find(|r|r.id=="color.brightness.high").unwrap().depth.authored=Authored::Constant{value:0.09};
  for i in 13862..14918 {let (default,p)=f.evaluate_frame(i,&f.document).unwrap();assert_eq!(default.to_bits(),f.score.frames[i][7].to_bits());assert!((p.authored_coordinate+p.routes.iter().map(|r|r.contribution.unwrap()).sum::<f64>()-f.score.frames[i][7]).abs()<2e-12);let (v,_)=f.evaluate_frame(i,&edited).unwrap();assert!((v-legacy[i][7]).abs()<2e-12,"frame {i}");}
  assert!(f.evaluate_frame(14918,&edited).is_err());let mut bad=drive.to_vec();bad.push(0);assert!(Chorus2BrightnessFixture::from_pinned_bytes(score,&bad,chorus,solo).is_err());
 }
}
