//! Safe composition and provider-scoped validation of one persistent graph.
use std::collections::BTreeSet;
use crate::choreography_routing::{Document,EvidenceScope};

#[derive(Clone,Debug)]pub struct ProviderSpec<'a>{pub parameters:&'a [&'a str],pub sources:&'a [&'a str]}

/// Merge bounded providers without losing routes, evidence or identifiers.
pub fn merge(documents:&[Document])->Result<Document,String>{
 if documents.is_empty(){return Err("no routing documents".into())}
 let mut result=Document{version:documents[0].version,evidence_scope:None,parameters:Vec::new(),sources:Vec::new(),routes:Vec::new()};
 let mut scope:Option<EvidenceScope>=None;
 for document in documents{document.validate()?;let current=document.evidence_scope.as_ref().ok_or("provider evidence scope required")?;
  if let Some(existing)=&mut scope{if existing.fps!=current.fps{return Err("provider clock mismatch".into())}existing.parameters.extend(current.parameters.clone());existing.sources.extend(current.sources.clone());}else{scope=Some(current.clone())}
  result.parameters.extend(document.parameters.clone());result.sources.extend(document.sources.clone());result.routes.extend(document.routes.clone());
 }
 result.evidence_scope=scope;result.validate()?;Ok(result)
}
/// Partition every parameter and source into exactly one known provider. A
/// route crossing providers is rejected, not silently removed. Empty or
/// missing IDs, unsupported nodes and unscoped evidence fail closed.
pub fn partition(document:&Document,specs:&[ProviderSpec<'_>])->Result<Vec<Document>,String>{
 document.validate()?;let scope=document.evidence_scope.as_ref().ok_or("provider evidence scope required")?;
 let mut seen_p=BTreeSet::new();let mut seen_s=BTreeSet::new();
 for spec in specs{for id in spec.parameters{if !seen_p.insert(*id){return Err("duplicate provider parameter ID".into())}}for id in spec.sources{if !seen_s.insert(*id){return Err("duplicate provider source ID".into())}}}
 if document.parameters.iter().any(|p|!seen_p.contains(p.id.as_str()))||document.sources.iter().any(|s|!seen_s.contains(s.id.as_str()))||seen_p.len()!=document.parameters.len()||seen_s.len()!=document.sources.len(){return Err("unsupported or missing provider node".into())}
 for r in &document.routes {if !specs.iter().any(|spec|spec.parameters.contains(&r.parameter_id.as_str())&&spec.sources.contains(&r.source_id.as_str())){return Err("cross-provider route unsupported".into())}}
 let mut result=Vec::new();for spec in specs{
  let contains_p=|id:&str|spec.parameters.contains(&id);let contains_s=|id:&str|spec.sources.contains(&id);
  let partial=Document{version:document.version,evidence_scope:Some(EvidenceScope{fps:scope.fps,parameters:scope.parameters.iter().filter(|x|contains_p(&x.id)).cloned().collect(),sources:scope.sources.iter().filter(|x|contains_s(&x.id)).cloned().collect()}),parameters:document.parameters.iter().filter(|x|contains_p(&x.id)).cloned().collect(),sources:document.sources.iter().filter(|x|contains_s(&x.id)).cloned().collect(),routes:document.routes.iter().filter(|x|contains_p(&x.parameter_id)).cloned().collect()};partial.validate()?;result.push(partial);
 }Ok(result)
}
/// Apply one provider transform without losing or silently changing any other
/// provider. The caller validates every partition against its source adapter.
pub fn transform<F>(document:&Document,specs:&[ProviderSpec<'_>],index:usize,operation:F)->Result<Document,String>
where F:FnOnce(&Document)->Result<Document,String>{
 let mut parts=partition(document,specs)?;if index>=parts.len(){return Err("unknown provider index".into())}
 parts[index]=operation(&parts[index])?;let result=merge(&parts)?;partition(&result,specs)?;Ok(result)
}

#[cfg(test)]mod tests{
 use super::*;use crate::choreography_chorus2_brightness_routing::Chorus2BrightnessFixture;use crate::choreography_chorus2_routing_fixture::Chorus2Fixture;
 #[test]fn actual_providers_roundtrip_and_reject_cross_routes(){
  let score=include_bytes!("../../docs/research/lateralus/choreography-snapshot.json");let pre=include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json");let chorus=include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json");let drive=include_bytes!("../../docs/research/lateralus/chorus2-brightness-high-drive.json");let a=include_bytes!("../../docs/research/lateralus/choreography-chorus2-brightness-components.json");let b=include_bytes!("../../docs/research/lateralus/choreography-solo1-brightness-components.json");
  let zoom=Chorus2Fixture::from_pinned_bytes(score,pre,chorus).unwrap();let brightness=Chorus2BrightnessFixture::from_pinned_bytes(score,drive,a,b).unwrap();
  let merged=merge(&[zoom.document.clone(),brightness.document.clone()]).unwrap();let restored:Document=serde_json::from_str(&serde_json::to_string(&merged).unwrap()).unwrap();assert_eq!(merged,restored);
  let specs=[ProviderSpec{parameters:&["camera.zoom"],sources:&["studio.guitar.zoom_response","studio.kick.zoom_response"]},ProviderSpec{parameters:&["color.brightness"],sources:&["studio.high.brightness_response","studio.held_low.brightness_response"]}];
  let parts=partition(&merged,&specs).unwrap();assert_eq!(parts[0],zoom.document);assert_eq!(parts[1],brightness.document);zoom.validate_pinned_document(&parts[0]).unwrap();brightness.validate_pinned_document(&parts[1]).unwrap();
  let mut cross=merged.clone();cross.routes[0].source_id="studio.high.brightness_response".into();assert!(partition(&cross,&specs).is_err());assert!(merge(&[zoom.document.clone(),zoom.document.clone()]).is_err());
 }
}
