//! Linear additive resolution for typed routing documents. The caller supplies
//! authenticated samples and is responsible for provider-specific provenance.
use std::collections::BTreeMap;
use serde::{Deserialize,Serialize};
use crate::choreography_routing::{self as routing,Composition,Document,RouteStatus,SignalSample,SourceStatus};

#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]
pub struct AdditiveRouteProjection {pub route_id:String,pub source_id:String,pub depth_parameter_id:String,pub depth:f64,pub source_status:SourceStatus,pub route_status:RouteStatus,pub contribution:Option<f64>,pub composition_index:usize,pub stack_before:Option<f64>,pub stack_after:Option<f64>}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]
pub struct AdditiveProjection {pub parameter_id:String,pub time_seconds:f64,pub authored_coordinate:f64,pub routes:Vec<AdditiveRouteProjection>,pub resolved_physical:Option<f64>,pub valid:bool}

/// Evaluate the complete linear stack in stable route-ID order. No missing or
/// invalid active source is interpreted as silence. Evidence ranges, when
/// supplied, are enforced for destination and each active source.
pub fn evaluate(doc:&Document,parameter_id:&str,time:f64,signals:&BTreeMap<String,SignalSample>)->Result<AdditiveProjection,String>{
 doc.validate()?;
 let index=doc.parameters.iter().position(|p|p.id==parameter_id).ok_or("unknown parameter")?;
 let plans=routing::compile_parameter_plans(doc)?;
 evaluate_indexed(doc,&plans[index],time,signals,None)
}
/// Internal seam for immutable, validated compiled projects. Legacy evaluate()
/// and native playback execute this same composition and evidence behavior.
pub(crate) fn evaluate_indexed(doc:&Document,plan:&routing::ParameterPlan,time:f64,signals:&BTreeMap<String,SignalSample>,authored_values:Option<&BTreeMap<String,f64>>)->Result<AdditiveProjection,String>{
 if !time.is_finite()||time<0.0{return Err("invalid song clock".into())}
 let p=&doc.parameters[plan.parameter_index];let parameter_id=p.id.as_str();if p.composition!=Composition::Add{return Err("not an additive parameter".into())}
 let authored=routing::indexed_authored(&p.id,&p.authored,time,authored_values)?;if !routing::within(authored,&p.bounds){return Err("authored value outside bounds".into())}
 let mut routes=Vec::new();let mut valid=true;
 for indexed in &plan.routes{let r=&doc.routes[indexed.route_index];
  let depth=routing::indexed_authored(&r.depth.parameter_id,&r.depth.authored,time,authored_values)?;if !routing::within(depth,&r.depth.bounds){return Err("route depth outside bounds".into())}
  let state=if r.bypassed{RouteStatus::Bypassed}else if r.active_intervals.as_ref().is_some_and(|v|!v.iter().any(|i|time>=i.start_seconds&&time<i.end_seconds)){RouteStatus::Inactive}else if depth==0.0{RouteStatus::ZeroDepth}else{RouteStatus::Active};
  let (status,_)=routing::signal_state(&doc.sources[indexed.source_index],signals);
  let contribution=if state!=RouteStatus::Active{Some(0.0)}else{match status{SourceStatus::Silent=>Some(0.0),SourceStatus::Valid=>{let Some(SignalSample::Valid{value})=signals.get(&r.source_id)else{return Err("invalid sample state".into())};let v=depth*value;if !v.is_finite(){return Err("nonfinite additive contribution".into())}Some(v)},_=>{valid=false;None}}};
  routes.push(AdditiveRouteProjection{route_id:r.id.clone(),source_id:r.source_id.clone(),depth_parameter_id:r.depth.parameter_id.clone(),depth,source_status:status,route_status:state,contribution,composition_index:0,stack_before:None,stack_after:None});
 }
 if let Some(scope)=&doc.evidence_scope {let covered=|r:&routing::EvidenceRange|time>=r.first_frame as f64/scope.fps as f64&&time<r.end_frame_exclusive as f64/scope.fps as f64;if !scope.parameters.iter().any(|r|r.id==parameter_id&&covered(r)){return Err("parameter outside evidence coverage".into())}for r in &routes{if r.route_status==RouteStatus::Active&&!scope.sources.iter().any(|s|s.id==r.source_id&&covered(s)){return Err("source outside evidence coverage".into())}}}
 let mut stack=Some(authored);
 for (i,&j) in plan.composition_order.iter().enumerate(){let r=&mut routes[j];r.composition_index=i;r.stack_before=stack;stack=match(stack,r.contribution){(Some(a),Some(b))=>{let v=a+b;if !v.is_finite(){return Err("nonfinite additive stack".into())}Some(v)},_=>None};r.stack_after=stack;}
 let resolved=if valid{let v=stack.ok_or("invalid additive stack")?;if !routing::within(v,&p.bounds){return Err("resolved parameter outside bounds".into())}Some(v)}else{None};
 Ok(AdditiveProjection{parameter_id:p.id.clone(),time_seconds:time,authored_coordinate:authored,routes,resolved_physical:resolved,valid})
}
/// Apply an authenticated reference/edited delta to a captured output.
/// Equivalent stacks preserve the captured bits, avoiding roundoff drift.
pub fn resolve_pinned(reference:&AdditiveProjection,edited:&AdditiveProjection,recorded:f64,bounds:&routing::Bounds)->Result<f64,String>{
 if reference.parameter_id!=edited.parameter_id||reference.time_seconds!=edited.time_seconds||!reference.valid||!edited.valid||!routing::within(recorded,bounds){return Err("invalid pinned additive resolution".into())}
 let total=|p:&AdditiveProjection|->Result<f64,String>{let mut sum=p.authored_coordinate;let mut routes:Vec<_>=p.routes.iter().collect();routes.sort_by(|a,b|a.route_id.cmp(&b.route_id));for r in routes{sum+=r.contribution.ok_or("invalid additive route")?}if !sum.is_finite(){return Err("nonfinite additive stack".into())}Ok(sum)};
 let a=total(reference)?;let b=total(edited)?;if a.to_bits()==b.to_bits(){return Ok(recorded)}let result=recorded+(b-a);if !routing::within(result,bounds){return Err("edited pinned output outside bounds".into())}Ok(result)
}

#[cfg(test)] mod tests {
 use super::*;
 use routing::{ActiveInterval,Authored,Bounds,Clock,Coordinate,Depth,EvidenceRange,EvidenceScope,Parameter,Port,Provenance,Route,Semantic,Source,Unit};
 fn document()->Document {let bounds=|min,max|Bounds{min,max};Document{version:1,evidence_scope:Some(EvidenceScope{fps:60,parameters:vec![EvidenceRange{id:"brightness".into(),first_frame:60,end_frame_exclusive:120}],sources:vec![EvidenceRange{id:"drive".into(),first_frame:60,end_frame_exclusive:120}]}),parameters:vec![Parameter{id:"brightness".into(),owner:"color".into(),label:"Brightness".into(),timeline_parameter:Some("brightness".into()),authored_editable:None,unit:Unit::Brightness,composition:Composition::Add,edit_coordinate:Coordinate::Linear,bounds:bounds(0.0,1.0),automation_eligible:true,modulation_eligible:true,authored:Authored::Constant{value:0.4}}],sources:vec![Source{id:"drive".into(),label:"Recorded drive".into(),port:Port::Control{semantic:Semantic::SignedScalar,unit:Unit::NormalizedAmplitude,bounds:bounds(-2.0,2.0)},clock:Clock::SongSeconds,provenance:Provenance::Unknown}],routes:vec![Route{id:"brightness.drive".into(),label:"Drive".into(),source_id:"drive".into(),weight_source_id:None,parameter_id:"brightness".into(),depth:Depth{parameter_id:"brightness.drive.depth".into(),label:"Depth".into(),unit:Unit::Unitless,bounds:bounds(-1.0,1.0),authored:Authored::Constant{value:0.25}},bypassed:false,active_intervals:Some(vec![ActiveInterval{start_seconds:1.0,end_seconds:2.0}]),edit_policy:None}]}}
 #[test] fn signed_stack_states_coverage_and_pinned_delta(){
  let d=document();let round:Document=serde_json::from_str(&serde_json::to_string(&d).unwrap()).unwrap();assert_eq!(round,d);
  let sample=BTreeMap::from([("drive".into(),SignalSample::Valid{value:-0.4})]);let p=evaluate(&d,"brightness",1.5,&sample).unwrap();assert!((p.resolved_physical.unwrap()-0.3).abs()<1e-15);assert_eq!(p.routes[0].stack_before,Some(0.4));assert!((p.routes[0].stack_after.unwrap()-0.3).abs()<1e-15);
  assert_eq!(resolve_pinned(&p,&p,0.3456789,&d.parameters[0].bounds).unwrap().to_bits(),0.3456789_f64.to_bits());
  let mut changed=d.clone();changed.routes[0].depth.authored=Authored::Constant{value:-0.25};let q=evaluate(&changed,"brightness",1.5,&sample).unwrap();assert!((resolve_pinned(&p,&q,0.3,&d.parameters[0].bounds).unwrap()-0.5).abs()<1e-15);
  let missing=evaluate(&d,"brightness",1.5,&BTreeMap::new()).unwrap();assert!(!missing.valid&&missing.resolved_physical.is_none()&&missing.routes[0].stack_after.is_none());
  assert!(evaluate(&d,"brightness",2.0,&sample).is_err());assert!(d.evaluate("brightness",1.5,&sample).is_err());
  let mut bypass=d.clone();bypass.routes[0].bypassed=true;let b=evaluate(&bypass,"brightness",1.5,&BTreeMap::new()).unwrap();assert!(b.valid);assert_eq!(b.routes[0].route_status,RouteStatus::Bypassed);
  let mut boundary=d.clone();let scope=boundary.evidence_scope.as_mut().unwrap();scope.parameters[0].first_frame=16303;scope.parameters[0].end_frame_exclusive=16305;scope.sources[0].first_frame=16303;scope.sources[0].end_frame_exclusive=16305;boundary.routes[0].active_intervals=Some(vec![ActiveInterval{start_seconds:16303.0/60.0,end_seconds:16305.0/60.0}]);assert!(evaluate(&boundary,"brightness",16303.0/60.0,&sample).is_ok());assert!(evaluate(&boundary,"brightness",16302.0/60.0,&sample).is_err());assert!(evaluate(&boundary,"brightness",16305.0/60.0,&sample).is_err());
 }
}
