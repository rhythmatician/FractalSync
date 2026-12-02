//! Transactional provider-batch migration. Adapter implementations supply
//! authenticated evidence and verified documents; this module never guesses
//! a source mapping from an output trace or a filename.
use serde::Serialize;
use std::collections::{BTreeMap,BTreeSet};
use crate::choreography_routing::Document;
use crate::choreography_routing_partition::{merge,merge_additive_segment};

#[derive(Clone,Debug,Serialize)]pub struct Evidence{pub score_sha256:String,pub source_sha256:Vec<String>,pub fps:u32,pub first_frame:usize,pub end_frame_exclusive:usize,pub frames_verified:usize,pub neutral_bit_exact:bool,pub edited_max_abs_error:f64}
#[derive(Clone)]pub struct VerifiedProvider{pub document:Document,pub evidence:Evidence}
pub trait Adapter{fn id(&self)->&str;fn verify(&self)->Result<VerifiedProvider,String>;}
#[derive(Clone,Debug,Serialize)]pub struct Item{pub id:String,pub status:String,pub reason:Option<String>,pub evidence:Option<Evidence>}
#[derive(Serialize)]pub struct BatchResult{pub committed:bool,pub document:Document,pub items:Vec<Item>}

/// All requested providers commit together or the original graph is returned
/// unchanged. Unknown, duplicate, already-present, invalid and failed parity
/// entries are reported explicitly. No project or audio data is mutated.
pub fn execute(original:&Document,requested:&[String],adapters:&[&dyn Adapter])->Result<BatchResult,String>{
 original.validate()?;let mut registry=BTreeMap::new();for a in adapters{if a.id().is_empty()||registry.insert(a.id(),*a).is_some(){return Err("duplicate batch adapter ID".into())}}
 let mut seen=BTreeSet::new();let mut docs=vec![original.clone()];let mut items=Vec::new();let mut failed=false;
 for id in requested{
  if !seen.insert(id.as_str()){failed=true;items.push(Item{id:id.clone(),status:"rejected".into(),reason:Some("duplicate request".into()),evidence:None});continue}
  let Some(adapter)=registry.get(id.as_str())else{failed=true;items.push(Item{id:id.clone(),status:"unsupported".into(),reason:Some("no verified adapter".into()),evidence:None});continue};
  match adapter.verify(){Err(reason)=>{failed=true;items.push(Item{id:id.clone(),status:"rejected".into(),reason:Some(reason),evidence:None})},Ok(provider)=>{
   let e=&provider.evidence;let hash=|s:&str|s.len()==64&&s.bytes().all(|b|b.is_ascii_hexdigit());
   let scoped=provider.document.evidence_scope.as_ref().is_some_and(|s|s.fps==e.fps&&s.parameters.iter().any(|r|r.first_frame==e.first_frame&&r.end_frame_exclusive==e.end_frame_exclusive)&&s.sources.iter().all(|r|r.first_frame>=e.first_frame&&r.end_frame_exclusive<=e.end_frame_exclusive));
   let pinned=provider.document.sources.iter().all(|s|match &s.provenance{crate::choreography_routing::Provenance::RecordedStudio{score_sha256,input_sha256,additional_input_sha256}=>score_sha256==&e.score_sha256&&e.source_sha256.contains(input_sha256)&&additional_input_sha256.iter().all(|h|e.source_sha256.contains(h)),_=>false});
   if !hash(&e.score_sha256)||e.source_sha256.is_empty()||e.source_sha256.iter().any(|s|!hash(s))||e.fps==0||e.first_frame>=e.end_frame_exclusive||e.frames_verified!=e.end_frame_exclusive-e.first_frame||!e.neutral_bit_exact||!e.edited_max_abs_error.is_finite()||e.edited_max_abs_error>2e-12||!scoped||!pinned {failed=true;items.push(Item{id:id.clone(),status:"rejected".into(),reason:Some("invalid or failed parity evidence".into()),evidence:None});continue}
   if provider.document.sources.iter().any(|s|original.sources.iter().any(|q|s.id==q.id)){failed=true;items.push(Item{id:id.clone(),status:"already_present".into(),reason:Some("provider source already exists; no overwrite".into()),evidence:Some(provider.evidence)});continue}
   docs.push(provider.document);items.push(Item{id:id.clone(),status:"verified".into(),reason:None,evidence:Some(provider.evidence)});
  }}
 }
 if requested.is_empty(){failed=true}
 if !failed{let mut document=docs[0].clone();for provider in &docs[1..]{let shared=provider.parameters.iter().any(|p|document.parameters.iter().any(|q|q.id==p.id));let result=if shared{merge_additive_segment(&document,provider)}else{merge(&[document.clone(),provider.clone()])};match result{Ok(next)=>document=next,Err(reason)=>{failed=true;items.push(Item{id:"batch".into(),status:"rejected".into(),reason:Some(reason),evidence:None});break}}}if !failed{for item in &mut items{item.status="migrated".into()}return Ok(BatchResult{committed:true,document,items})}}
 debug_assert!(failed);for item in &mut items{if item.status=="verified"{item.status="verified_not_applied".into()}}Ok(BatchResult{committed:false,document:original.clone(),items})
}
#[cfg(test)]mod tests{
 use super::*;use crate::choreography_brightness_batch_adapter::{Chorus2HighAdapter,FinaleAdapter,HeldAdapter,Post2Adapter};use crate::choreography_pre2_routing_fixture::Pre2Fixture;
 struct Cached(&'static str,VerifiedProvider);impl Adapter for Cached{fn id(&self)->&str{self.0}fn verify(&self)->Result<VerifiedProvider,String>{Ok(self.1.clone())}}
 #[test]fn authentic_batch_parity_and_atomic_failure(){
  let score=include_bytes!("../../docs/research/lateralus/choreography-snapshot.json");let pre=include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json");let chorus_zoom=include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json");let drive=include_bytes!("../../docs/research/lateralus/chorus2-brightness-high-drive.json");let chorus=include_bytes!("../../docs/research/lateralus/choreography-chorus2-brightness-components.json");let solo=include_bytes!("../../docs/research/lateralus/choreography-solo1-brightness-components.json");
  let original=Pre2Fixture::from_pinned_bytes(score,pre,chorus_zoom).unwrap().document;let adapter=Chorus2HighAdapter{score,drive,chorus,solo};let verified=adapter.verify().unwrap();assert!(verified.evidence.neutral_bit_exact&&verified.evidence.edited_max_abs_error<2e-12);let cached=Cached("chorus2_high_brightness",verified);
  let id="chorus2_high_brightness".to_string();let result=execute(&original,&[id.clone()],&[&cached]).unwrap();assert!(result.committed);assert_eq!(result.items[0].status,"migrated");assert_eq!(result.document.parameters.len(),2);
  let invalid=execute(&original,&[id.clone(),"unknown".into()],&[&cached]).unwrap();assert!(!invalid.committed);assert_eq!(invalid.document,original);assert_eq!(invalid.items[1].status,"unsupported");
  let repeated=execute(&result.document,&[id],&[&cached]).unwrap();assert!(!repeated.committed);assert_eq!(repeated.document,result.document);assert_eq!(repeated.items[0].status,"already_present");
  let mut corrupt=drive.to_vec();corrupt.push(0);assert!(Chorus2HighAdapter{score,drive:&corrupt,chorus,solo}.verify().is_err());
  let finale_drive=include_bytes!("../../docs/research/lateralus/finale-brightness-drives.json");let components:[&[u8];6]=[include_bytes!("../../docs/research/lateralus/choreography-finale-guitar-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-fullband-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-feet-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-wind-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-ride-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-spiral-brightness-components.json")];
  let finale=FinaleAdapter{score,drive:finale_drive,components};let finale_verified=finale.verify().unwrap();let finale_cached=Cached("finale_brightness",finale_verified);let both=execute(&original,&["chorus2_high_brightness".into(),"finale_brightness".into()],&[&cached,&finale_cached]).unwrap();assert!(both.committed);assert_eq!(both.document.parameters.iter().filter(|p|p.id=="color.brightness").count(),1);let scope=both.document.evidence_scope.as_ref().unwrap();assert_eq!(scope.parameters.iter().filter(|r|r.id=="color.brightness").count(),2);
  let saved:Document=serde_json::from_str(&serde_json::to_string(&both.document).unwrap()).unwrap();assert_eq!(saved,both.document);assert!(crate::choreography_additive_routing::evaluate(&saved,"color.brightness",20000.0/60.0,&BTreeMap::new()).is_err());
  let reversed=execute(&original,&["finale_brightness".into(),"chorus2_high_brightness".into()],&[&cached,&finale_cached]).unwrap();assert!(reversed.committed);assert_eq!(reversed.document.parameters.iter().find(|p|p.id=="color.brightness").unwrap(),saved.parameters.iter().find(|p|p.id=="color.brightness").unwrap());
  let mut forged=finale_cached.1.clone();forged.evidence.first_frame-=1;let forged=Cached("forged",forged);let fail=execute(&original,&["forged".into()],&[&forged]).unwrap();assert!(!fail.committed);assert_eq!(fail.document,original);
  let mut overlap=finale_cached.1.document.clone();let scope=overlap.evidence_scope.as_mut().unwrap();scope.parameters[0].first_frame=14000;scope.parameters[0].end_frame_exclusive=15000;assert!(crate::choreography_routing_partition::merge_additive_segment(&cached.1.document,&overlap).is_err());
  let held_drive=include_bytes!("../../docs/research/lateralus/held-brightness-low-drive.json");let held_components=include_bytes!("../../docs/research/lateralus/choreography-held-chords-brightness-components.json");let held=HeldAdapter{score,drive:held_drive,components:held_components};let held_verified=held.verify().unwrap();let held_cached=Cached("held_brightness_low",held_verified);let three=execute(&original,&["chorus2_high_brightness".into(),"finale_brightness".into(),"held_brightness_low".into()],&[&cached,&finale_cached,&held_cached]).unwrap();assert!(three.committed);assert_eq!(three.document.evidence_scope.as_ref().unwrap().parameters.iter().filter(|r|r.id=="color.brightness").count(),3);assert!(crate::choreography_additive_routing::evaluate(&three.document,"color.brightness",31000.0/60.0,&BTreeMap::new()).is_err());
  let post=Post2Adapter{score,drive:include_bytes!("../../docs/research/lateralus/post2-brightness-raw-low-drive.json"),components:include_bytes!("../../docs/research/lateralus/choreography-postchorus2-brightness-components.json")};let post_cached=Cached("post2_brightness_raw_low",post.verify().unwrap());let four=execute(&three.document,&["post2_brightness_raw_low".into()],&[&post_cached]).unwrap();assert!(four.committed);assert_eq!(four.document.evidence_scope.as_ref().unwrap().parameters.iter().filter(|r|r.id=="color.brightness").count(),4);assert!(four.document.routes.iter().find(|r|r.id=="color.brightness.post2_chaos_low").unwrap().edit_policy.as_ref().is_some_and(|p|!p.depth_editable));
  let high=crate::choreography_chorus2_brightness_routing::Chorus2BrightnessFixture::from_pinned_bytes(score,drive,chorus,solo).unwrap();let end=crate::choreography_finale_brightness_routing::FinaleBrightnessFixture::from_pinned_bytes(score,finale_drive,components).unwrap();let score_json:serde_json::Value=serde_json::from_slice(score).unwrap();for i in [13862,14917,26340,30046]{let signals=high.signals(i).or_else(||end.signals(i)).unwrap();let p=crate::choreography_additive_routing::evaluate(&saved,"color.brightness",i as f64/60.0,&signals).unwrap();let recorded=score_json["frames"][i][7].as_f64().unwrap();assert!((p.resolved_physical.unwrap()-recorded).abs()<2e-12,"segment boundary {i}");}
 }
}
