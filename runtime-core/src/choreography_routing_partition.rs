//! Safe composition and provider-scoped validation of one persistent graph.
use std::collections::BTreeSet;
use crate::choreography_routing::{Authored,AuthoredSegment,Composition,Document,EvidenceScope};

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
/// Merge a disjoint additive source segment into an existing destination.
/// Baselines and evidence remain explicitly segmented; gaps are not filled.
pub fn merge_additive_segment(original:&Document,provider:&Document)->Result<Document,String>{
 original.validate()?;provider.validate()?;if provider.parameters.len()!=1{return Err("segment provider must have one parameter".into())}
 let src=&provider.parameters[0];if src.composition!=Composition::Add{return Err("segment provider is not additive".into())}
 let existing=original.parameters.iter().position(|p|p.id==src.id).ok_or("missing additive destination")?;
 let mut normalized=src.clone();normalized.authored=original.parameters[existing].authored.clone();if normalized!=original.parameters[existing]{return Err("additive destination descriptor mismatch".into())}
 let a=original.evidence_scope.as_ref().ok_or("missing original evidence scope")?;let b=provider.evidence_scope.as_ref().ok_or("missing provider evidence scope")?;if a.fps!=b.fps{return Err("provider clock mismatch".into())}
 let segment_for=|document:&Document,authored:&Authored|->Result<Vec<AuthoredSegment>,String>{if let Authored::Segmented{segments}=authored{return Ok(segments.clone())}let scope=document.evidence_scope.as_ref().ok_or("missing evidence scope")?;let ranges:Vec<_>=scope.parameters.iter().filter(|r|r.id==src.id).collect();if ranges.len()!=1{return Err("ambiguous additive baseline coverage".into())}let r=ranges[0];Ok(vec![AuthoredSegment{fps:scope.fps,first_frame:r.first_frame,end_frame_exclusive:r.end_frame_exclusive,value:Box::new(authored.clone())}])};
 let mut segments=segment_for(original,&original.parameters[existing].authored)?;segments.extend(segment_for(provider,&src.authored)?);segments.sort_by_key(|x|x.first_frame);
 let mut result=original.clone();result.parameters[existing].authored=Authored::Segmented{segments};result.sources.extend(provider.sources.clone());result.routes.extend(provider.routes.clone());let scope=result.evidence_scope.as_mut().ok_or("missing evidence scope")?;scope.parameters.extend(b.parameters.clone());scope.sources.extend(b.sources.clone());result.validate()?;Ok(result)
}
/// Extract one exact authenticated segment for its provider validator. The
/// caller must first partition and account for every source in the full graph.
pub fn extract_additive_segment(document:&Document,parameter_id:&str,first:usize,end:usize,sources:&[&str])->Result<Document,String>{
 document.validate()?;let scope=document.evidence_scope.as_ref().ok_or("missing evidence scope")?;if document.parameters.len()!=1||document.parameters[0].id!=parameter_id{return Err("expected one additive destination".into())}
 let range=scope.parameters.iter().find(|r|r.id==parameter_id&&r.first_frame==first&&r.end_frame_exclusive==end).ok_or("missing exact segment coverage")?;
 let mut parameter=document.parameters[0].clone();parameter.authored=match &parameter.authored{Authored::Segmented{segments}=>*segments.iter().find(|s|s.fps==scope.fps&&s.first_frame==first&&s.end_frame_exclusive==end).ok_or("missing exact baseline segment")?.value.clone(),other=>{if scope.parameters.len()!=1{return Err("unsegmented multi-range baseline".into())}other.clone()}};
 let contains=|id:&str|sources.contains(&id);let subset=Document{version:document.version,evidence_scope:Some(EvidenceScope{fps:scope.fps,parameters:vec![range.clone()],sources:scope.sources.iter().filter(|r|contains(&r.id)).cloned().collect()}),parameters:vec![parameter],sources:document.sources.iter().filter(|s|contains(&s.id)).cloned().collect(),routes:document.routes.iter().filter(|r|contains(&r.source_id)).cloned().collect()};
 if subset.sources.len()!=sources.len(){return Err("missing provider source".into())}subset.validate()?;Ok(subset)
}
/// Partition every parameter and source into exactly one known provider. A
/// route crossing providers is rejected, not silently removed. Empty or
/// missing IDs, unsupported nodes and unscoped evidence fail closed.
pub fn partition(document:&Document,specs:&[ProviderSpec<'_>])->Result<Vec<Document>,String>{
 document.validate()?;let scope=document.evidence_scope.as_ref().ok_or("provider evidence scope required")?;
 let mut seen_p=BTreeSet::new();let mut seen_s=BTreeSet::new();
 for spec in specs{for id in spec.parameters{if !seen_p.insert(*id){return Err("duplicate provider parameter ID".into())}}for id in spec.sources{if !seen_s.insert(*id){return Err("duplicate provider source ID".into())}}}
 if document.parameters.iter().any(|p|!seen_p.contains(p.id.as_str()))||document.sources.iter().any(|s|!seen_s.contains(s.id.as_str()))||seen_p.len()!=document.parameters.len()||seen_s.len()!=document.sources.len(){return Err("unsupported or missing provider node".into())}
 for r in &document.routes {if !specs.iter().any(|spec|spec.parameters.contains(&r.parameter_id.as_str())&&spec.sources.contains(&r.source_id.as_str())&&r.weight_source_id.as_ref().map_or(true,|id|spec.sources.contains(&id.as_str()))){return Err("cross-provider route unsupported".into())}}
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
