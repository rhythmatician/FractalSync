//! Transactional provider-batch migration. Adapter implementations supply
//! authenticated evidence and verified documents; this module never guesses
//! a source mapping from an output trace or a filename.
use serde::Serialize;
use std::collections::{BTreeMap,BTreeSet};
use crate::choreography_routing::Document;
use crate::choreography_routing_partition::merge;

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
   if !hash(&e.score_sha256)||e.source_sha256.is_empty()||e.source_sha256.iter().any(|s|!hash(s))||e.fps==0||e.first_frame>=e.end_frame_exclusive||e.frames_verified!=e.end_frame_exclusive-e.first_frame||!e.neutral_bit_exact||!e.edited_max_abs_error.is_finite()||e.edited_max_abs_error>2e-12 {failed=true;items.push(Item{id:id.clone(),status:"rejected".into(),reason:Some("invalid or failed parity evidence".into()),evidence:None});continue}
   if provider.document.parameters.iter().any(|p|original.parameters.iter().any(|q|p.id==q.id)){failed=true;items.push(Item{id:id.clone(),status:"already_present".into(),reason:Some("destination already exists; no overwrite".into()),evidence:Some(provider.evidence)});continue}
   docs.push(provider.document);items.push(Item{id:id.clone(),status:"verified".into(),reason:None,evidence:Some(provider.evidence)});
  }}
 }
 if requested.is_empty(){failed=true}
 if !failed{match merge(&docs){Ok(document)=>{for item in &mut items{item.status="migrated".into()}return Ok(BatchResult{committed:true,document,items})},Err(reason)=>{failed=true;items.push(Item{id:"batch".into(),status:"rejected".into(),reason:Some(reason),evidence:None});}}}
 debug_assert!(failed);for item in &mut items{if item.status=="verified"{item.status="verified_not_applied".into()}}Ok(BatchResult{committed:false,document:original.clone(),items})
}
#[cfg(test)]mod tests{
 use super::*;use crate::choreography_brightness_batch_adapter::Chorus2HighAdapter;use crate::choreography_pre2_routing_fixture::Pre2Fixture;
 struct Cached(VerifiedProvider);impl Adapter for Cached{fn id(&self)->&str{"chorus2_high_brightness"}fn verify(&self)->Result<VerifiedProvider,String>{Ok(self.0.clone())}}
 #[test]fn authentic_batch_parity_and_atomic_failure(){
  let score=include_bytes!("../../docs/research/lateralus/choreography-snapshot.json");let pre=include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json");let chorus_zoom=include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json");let drive=include_bytes!("../../docs/research/lateralus/chorus2-brightness-high-drive.json");let chorus=include_bytes!("../../docs/research/lateralus/choreography-chorus2-brightness-components.json");let solo=include_bytes!("../../docs/research/lateralus/choreography-solo1-brightness-components.json");
  let original=Pre2Fixture::from_pinned_bytes(score,pre,chorus_zoom).unwrap().document;let adapter=Chorus2HighAdapter{score,drive,chorus,solo};let verified=adapter.verify().unwrap();assert!(verified.evidence.neutral_bit_exact&&verified.evidence.edited_max_abs_error<2e-12);let cached=Cached(verified);
  let id="chorus2_high_brightness".to_string();let result=execute(&original,&[id.clone()],&[&cached]).unwrap();assert!(result.committed);assert_eq!(result.items[0].status,"migrated");assert_eq!(result.document.parameters.len(),2);
  let invalid=execute(&original,&[id.clone(),"unknown".into()],&[&cached]).unwrap();assert!(!invalid.committed);assert_eq!(invalid.document,original);assert_eq!(invalid.items[1].status,"unsupported");
  let repeated=execute(&result.document,&[id],&[&cached]).unwrap();assert!(!repeated.committed);assert_eq!(repeated.document,result.document);assert_eq!(repeated.items[0].status,"already_present");
  let mut corrupt=drive.to_vec();corrupt.push(0);assert!(Chorus2HighAdapter{score,drive:&corrupt,chorus,solo}.verify().is_err());
 }
}
