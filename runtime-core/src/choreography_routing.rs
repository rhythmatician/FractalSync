//! Minimal typed choreography parameter/routing document and scalar evaluator.
//!
//! This bounded first slice supports song-clock scalar sources routed to
//! positive multiplicative parameters. Audio/processor graph edges and other
//! composition laws are intentionally not inferred. Samples are supplied by
//! a host after it authenticates the bound source; the document stores no PCM.
use serde::{Deserialize,Serialize};
use std::collections::{BTreeMap,BTreeSet};

#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(deny_unknown_fields)]
pub struct Document{pub version:u32,#[serde(default,skip_serializing_if="Option::is_none")]pub evidence_scope:Option<EvidenceScope>,pub parameters:Vec<Parameter>,pub sources:Vec<Source>,pub routes:Vec<Route>}
/// Optional authenticated evidence coverage, not a scene or parameter region.
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq,Eq)]#[serde(deny_unknown_fields)]pub struct EvidenceScope{pub fps:u32,pub parameters:Vec<EvidenceRange>,pub sources:Vec<EvidenceRange>}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq,Eq)]#[serde(deny_unknown_fields)]pub struct EvidenceRange{pub id:String,pub first_frame:usize,pub end_frame_exclusive:usize}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(deny_unknown_fields)]
pub struct Bounds{pub min:f64,pub max:f64}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(deny_unknown_fields)]
pub struct Parameter{pub id:String,pub owner:String,pub label:String,#[serde(default,skip_serializing_if="Option::is_none")]pub timeline_parameter:Option<String>,#[serde(default,skip_serializing_if="Option::is_none")]pub authored_editable:Option<bool>,pub unit:Unit,pub composition:Composition,pub edit_coordinate:Coordinate,pub bounds:Bounds,pub automation_eligible:bool,pub modulation_eligible:bool,pub authored:Authored}
#[derive(Clone,Copy,Debug,Serialize,Deserialize,PartialEq,Eq)]#[serde(rename_all="snake_case")]pub enum Unit{ZoomFactor,Brightness,NormalizedAmplitude,Unitless,ComplexCoordinate,Radians,Turns,NormalizedScalar,Hertz,Seconds,LinearGain}
#[derive(Clone,Copy,Debug,Serialize,Deserialize,PartialEq,Eq)]#[serde(rename_all="snake_case")]pub enum Composition{MultiplyOnePlus,Add}
#[derive(Clone,Copy,Debug,Serialize,Deserialize,PartialEq,Eq)]#[serde(rename_all="snake_case")]pub enum Coordinate{NaturalLog,Linear}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum Authored{Constant{value:f64},Bezier{bezier:crate::project_bezier::BezierCurve},Spline{spline:crate::project_spline::Spline},Envelope{interpolation:Interpolation,keys:Vec<Key>,#[serde(default,skip_serializing_if="Option::is_none")]fallback:Option<f64>},Analytic{expression:crate::choreography_expression::Expression},BoundAnalytic{expression:crate::choreography_expression::Expression,bindings:Vec<AnalyticBinding>},Segmented{segments:Vec<AuthoredSegment>}}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(deny_unknown_fields)]pub struct AuthoredSegment{pub fps:u32,pub first_frame:usize,pub end_frame_exclusive:usize,pub value:Box<Authored>}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(deny_unknown_fields)]pub struct AnalyticBinding{pub id:String,pub label:String,pub bounds:Bounds,pub value:f64}
#[derive(Clone,Copy,Debug,Serialize,Deserialize,PartialEq,Eq)]#[serde(rename_all="snake_case")]pub enum Interpolation{Linear,Quintic,Septic}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(deny_unknown_fields)]pub struct Key{pub id:String,pub time:f64,pub value:f64}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(deny_unknown_fields)]pub struct Source{pub id:String,pub label:String,pub port:Port,pub clock:Clock,pub provenance:Provenance}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum Port{Audio{channels:u16},Control{semantic:Semantic,unit:Unit,bounds:Bounds}}
#[derive(Clone,Copy,Debug,Serialize,Deserialize,PartialEq,Eq)]#[serde(rename_all="snake_case")]pub enum Semantic{NormalizedLevel,SignedScalar}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]pub enum Clock{SongSeconds,AudioSamples{sample_rate_hz:u32}}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(tag="kind",rename_all="snake_case",deny_unknown_fields)]
pub enum Provenance{RecordedStudio{score_sha256:String,input_sha256:String,#[serde(default)] additional_input_sha256:Vec<String>},Live,Unknown}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(deny_unknown_fields)]pub struct Route{pub id:String,pub label:String,pub source_id:String,#[serde(default,skip_serializing_if="Option::is_none")]pub weight_source_id:Option<String>,pub parameter_id:String,pub depth:Depth,pub bypassed:bool,#[serde(default,skip_serializing_if="Option::is_none")]pub active_intervals:Option<Vec<ActiveInterval>>,#[serde(default,skip_serializing_if="Option::is_none")]pub edit_policy:Option<RouteEditPolicy>}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(deny_unknown_fields)]pub struct RouteEditPolicy{pub depth_editable:bool,pub depth_automatable:bool,pub bypass_editable:bool,pub removable:bool}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(deny_unknown_fields)]pub struct ActiveInterval{pub start_seconds:f64,pub end_seconds:f64}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(deny_unknown_fields)]pub struct Depth{pub parameter_id:String,pub label:String,pub unit:Unit,pub bounds:Bounds,pub authored:Authored}
/// Missing is represented by an absent map key; silent and invalid are explicit.
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]#[serde(tag="status",rename_all="snake_case",deny_unknown_fields)]pub enum SignalSample{Valid{value:f64},Silent,Invalid{reason:String}}
#[derive(Clone,Copy,Debug,Serialize,Deserialize,PartialEq,Eq)]#[serde(rename_all="snake_case")]pub enum SourceStatus{Valid,Silent,Invalid,Missing}
#[derive(Clone,Copy,Debug,Serialize,Deserialize,PartialEq,Eq)]#[serde(rename_all="snake_case")]pub enum RouteStatus{Active,Bypassed,ZeroDepth,Inactive}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]pub struct RouteProjection{pub route_id:String,pub source_id:String,pub depth_parameter_id:String,pub depth:f64,pub source_status:SourceStatus,#[serde(default,skip_serializing_if="Option::is_none")]pub weight_source_id:Option<String>,#[serde(default,skip_serializing_if="Option::is_none")]pub weight_source_status:Option<SourceStatus>,#[serde(default,skip_serializing_if="Option::is_none")]pub weight:Option<f64>,pub route_status:RouteStatus,pub log_contribution:Option<f64>,pub composition_index:usize,pub stack_before_log:Option<f64>,pub stack_after_log:Option<f64>}
#[derive(Clone,Copy,Debug,Serialize,Deserialize,PartialEq,Eq)]#[serde(rename_all="snake_case")]pub enum ResolutionScope{Full,RatioOnly}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]pub struct Projection{pub resolution_scope:ResolutionScope,pub parameter_id:String,pub time_seconds:f64,pub authored_physical:f64,pub authored_log:f64,pub routes:Vec<RouteProjection>,pub resolved_physical:Option<f64>,pub valid:bool}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]pub struct FrameClock{pub fps:u32,pub first_frame:usize,pub end_frame_exclusive:usize}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]pub struct FrameProjection{pub frame:usize,pub value:Projection}
#[derive(Clone,Debug,Serialize,Deserialize,PartialEq)]pub struct Trace{pub clock:FrameClock,pub parameter_id:String,pub frames:Vec<FrameProjection>}
fn valid_bounds(b:&Bounds)->bool{b.min.is_finite()&&b.max.is_finite()&&b.min<=b.max}
pub(crate) fn within(v:f64,b:&Bounds)->bool{v.is_finite()&&v>=b.min&&v<=b.max}
pub(crate) fn validate_authored(a:&Authored,b:&Bounds)->Result<(),String>{match a{Authored::Bezier{bezier}=>{bezier.validate_shape(b)?;},Authored::Spline{spline}=>{spline.validate_shape(b)?;},Authored::Constant{value}=>if !within(*value,b){return Err("constant outside bounds".into())},Authored::Segmented{segments}=>{if segments.is_empty(){return Err("empty authored segments".into())}let mut last=0;let fps=segments[0].fps;for segment in segments{if fps==0||segment.fps!=fps||segment.first_frame<last||segment.first_frame>=segment.end_frame_exclusive||matches!(&*segment.value,Authored::Segmented{..}){return Err("invalid authored segment".into())}validate_authored(&segment.value,b)?;last=segment.end_frame_exclusive;}},Authored::Analytic{expression}=>{expression.validate()?;if !expression.binding_ids().is_empty(){return Err("unbound analytic expression".into())}},Authored::BoundAnalytic{expression,bindings}=>{expression.validate()?;let mut ids=BTreeSet::new();for binding in bindings{if binding.id.is_empty()||binding.label.is_empty()||!ids.insert(binding.id.clone())||!valid_bounds(&binding.bounds)||!within(binding.value,&binding.bounds){return Err("invalid analytic binding".into())}}if ids!=expression.binding_ids(){return Err("analytic binding references do not match".into())}},Authored::Envelope{keys,fallback,..}=>{if fallback.is_some_and(|v|!within(v,b)){return Err("invalid envelope fallback".into())}if keys.is_empty()&&fallback.is_none(){return Err("empty envelope".into())}let mut ids=BTreeSet::new();for k in keys{if k.id.is_empty()||!ids.insert(&k.id)||!k.time.is_finite()||k.time<0.||!within(k.value,b){return Err("invalid envelope key".into())}}if keys.windows(2).any(|w|w[0].time>=w[1].time){return Err("envelope times must increase".into())}}}Ok(())}
pub(crate) fn evaluate_authored(a:&Authored,t:f64)->f64{match a{Authored::Spline{..}|Authored::Bezier{..}=>f64::NAN,Authored::Constant{value}=>*value,Authored::Segmented{segments}=>segments.iter().find(|s|t>=s.first_frame as f64/s.fps as f64&&t<s.end_frame_exclusive as f64/s.fps as f64).map(|s|evaluate_authored(&s.value,t)).unwrap_or(f64::NAN),Authored::Analytic{expression}=>expression.evaluate(t).unwrap_or(f64::NAN),Authored::BoundAnalytic{expression,bindings}=>{let values=bindings.iter().map(|b|(b.id.clone(),b.value)).collect();expression.evaluate_with_bindings(t,&values).unwrap_or(f64::NAN)},Authored::Envelope{interpolation,keys,fallback}=>{if keys.is_empty(){return fallback.unwrap_or(f64::NAN)}let r=keys.partition_point(|k|k.time<=t);if r==0{return keys[0].value}if r==keys.len(){return keys[r-1].value}let a=&keys[r-1];let b=&keys[r];let u=(t-a.time)/(b.time-a.time);let w=match interpolation{Interpolation::Linear=>u,Interpolation::Quintic=>u*u*u*(10.+u*(-15.+6.*u)),Interpolation::Septic=>septic_progress(u)};a.value+(b.value-a.value)*w}}}
/// Coefficients of the native C³ transition in ascending powers. The authored
/// evaluator uses these coefficients without changing the legacy operation order.
pub(crate) const SEPTIC_COEFFICIENTS: [f64; 8] = [0., 0., 0., 0., 35., -84., 70., -20.];
fn septic_progress(u: f64) -> f64 {
    let c = SEPTIC_COEFFICIENTS;
    u.powi(4) * (c[4] + u * (c[5] + u * (c[6] + c[7] * u)))
}

/// A validated document's indices. Keep document order in projections and use
/// the separately compiled stable order for floating-point composition.
#[derive(Clone, Debug)]
pub(crate) struct IndexedRoute {
    pub route_index: usize,
    pub source_index: usize,
    pub weight_source_index: Option<usize>,
}
#[derive(Clone, Debug)]
pub(crate) struct ParameterPlan {
    pub parameter_index: usize,
    pub routes: Vec<IndexedRoute>,
    pub composition_order: Vec<usize>,
}
/// Index once after validation. No samples, media or frame traces are loaded.
pub(crate) fn compile_parameter_plans(doc: &Document) -> Result<Vec<ParameterPlan>, String> {
    let parameters: BTreeMap<&str, usize> = doc.parameters.iter().enumerate()
        .map(|(i, p)| (p.id.as_str(), i)).collect();
    let sources: BTreeMap<&str, usize> = doc.sources.iter().enumerate()
        .map(|(i, s)| (s.id.as_str(), i)).collect();
    let mut plans: Vec<_> = (0..doc.parameters.len()).map(|parameter_index| ParameterPlan {
        parameter_index, routes: Vec::new(), composition_order: Vec::new(),
    }).collect();
    for (route_index, route) in doc.routes.iter().enumerate() {
        let parameter_index = *parameters.get(route.parameter_id.as_str()).ok_or("dangling destination")?;
        let source_index = *sources.get(route.source_id.as_str()).ok_or("dangling source")?;
        let weight_source_index = route.weight_source_id.as_deref()
            .map(|id| sources.get(id).copied().ok_or("dangling weight source"))
            .transpose()?;
        plans[parameter_index].routes.push(IndexedRoute { route_index, source_index, weight_source_index });
    }
    for plan in &mut plans {
        plan.composition_order = (0..plan.routes.len()).collect();
        plan.composition_order.sort_by(|&a, &b| {
            doc.routes[plan.routes[a].route_index].id.cmp(&doc.routes[plan.routes[b].route_index].id)
        });
    }
    Ok(plans)
}
/// A compiler may supply its already evaluated native authored values. Legacy
/// entry points pass None and preserve their original interpolation arithmetic.
pub(crate) fn indexed_authored(id: &str, value: &Authored, time: f64, values: Option<&BTreeMap<String, f64>>) -> Result<f64, String> {
    match values {
        Some(values) => values.get(id).copied().ok_or_else(|| format!("missing compiled authored value: {id}")),
        None => Ok(evaluate_authored(value, time)),
    }
}
pub(crate) fn signal_state(source: &Source, signals: &BTreeMap<String, SignalSample>) -> (SourceStatus, Option<f64>) {
    match signals.get(&source.id) {
        None => (SourceStatus::Missing, None),
        Some(SignalSample::Invalid { .. }) => (SourceStatus::Invalid, None),
        Some(SignalSample::Silent) => (SourceStatus::Silent, Some(0.)),
        Some(SignalSample::Valid { value }) => match &source.port {
            Port::Control { bounds, .. } if within(*value, bounds) => (SourceStatus::Valid, Some(*value)),
            _ => (SourceStatus::Invalid, None),
        },
    }
}
/// Positive unitless controls are new in routing/2. Preserve a neutral
/// physical baseline exactly and remove only log/exp endpoint roundoff.
/// Historical zoom keeps its original arithmetic and refusal behavior.
fn positive_stack_value(parameter: &Parameter, authored: f64, total: f64, neutral: bool) -> f64 {
    if parameter.unit != Unit::Unitless { return total.exp(); }
    if neutral { return authored; }
    let value = total.exp();
    let tolerance = 4.0 * f64::EPSILON * value.abs();
    if value.is_finite() && value >= parameter.bounds.min - tolerance
        && value <= parameter.bounds.max + tolerance {
        value.clamp(parameter.bounds.min, parameter.bounds.max)
    } else { value }
}

impl Document{
 pub fn validate(&self)->Result<(),String>{
  if !matches!(self.version,1|2){return Err("unsupported routing document version".into())}
  fn native_spline(a:&Authored)->bool{match a{Authored::Spline{..}|Authored::Bezier{..}=>true,Authored::Segmented{segments}=>segments.iter().any(|s|native_spline(&s.value)),_=>false}}
  if self.version==1&&self.parameters.iter().map(|p|&p.authored).chain(self.routes.iter().map(|r|&r.depth.authored)).any(native_spline){return Err("Hermite spline authoring requires routing version 2 and a compiled native project".into())}
  let mut ids=BTreeSet::new();
  for p in &self.parameters{if p.id.is_empty()||!ids.insert(&p.id)||p.owner.is_empty()||p.label.is_empty()||!(matches!((p.unit,p.composition,p.edit_coordinate),(Unit::ZoomFactor,Composition::MultiplyOnePlus,Coordinate::NaturalLog)|(Unit::Brightness,Composition::Add,Coordinate::Linear)) || (self.version==2 && matches!((p.unit,p.composition,p.edit_coordinate),(Unit::ComplexCoordinate|Unit::Radians|Unit::Turns|Unit::NormalizedScalar|Unit::Unitless,Composition::Add,Coordinate::Linear)|(Unit::Unitless,Composition::MultiplyOnePlus,Coordinate::NaturalLog))))||!valid_bounds(&p.bounds)||(p.composition==Composition::MultiplyOnePlus&&p.bounds.min<=0.)||p.timeline_parameter.as_ref().is_some_and(|x|x.is_empty()){return Err("invalid or unsupported parameter descriptor".into())}if !p.automation_eligible&&!matches!(p.authored,Authored::Constant{..}){return Err("parameter does not permit automation".into())}validate_authored(&p.authored,&p.bounds)?}
  let mut source_ids=BTreeSet::new();for s in &self.sources{if s.id.is_empty()||s.label.is_empty()||!source_ids.insert(&s.id)||ids.contains(&s.id){return Err("invalid or duplicate source ID".into())}if let Provenance::RecordedStudio{score_sha256,input_sha256,additional_input_sha256}=&s.provenance{let valid_hash=|v:&String|v.len()==64&&v.bytes().all(|b|b.is_ascii_hexdigit());if !valid_hash(score_sha256)||!valid_hash(input_sha256)||additional_input_sha256.iter().any(|v|!valid_hash(v)){return Err("invalid recorded-source identity".into())}}match (&s.port,&s.clock){(Port::Audio{channels},Clock::AudioSamples{sample_rate_hz}) if *channels>0&&*sample_rate_hz>0=>{},(Port::Control{bounds,..},Clock::SongSeconds) if valid_bounds(bounds)=>{},_=>return Err("source port/clock mismatch".into())}}
  if let Some(scope)=&self.evidence_scope{if scope.fps==0{return Err("invalid evidence clock".into())}for (ranges,known) in [(&scope.parameters,&ids),(&scope.sources,&source_ids)]{for (i,r) in ranges.iter().enumerate(){if r.first_frame>=r.end_frame_exclusive||!known.contains(&r.id)||ranges[..i].iter().any(|p|p.id==r.id&&p.first_frame<r.end_frame_exclusive&&r.first_frame<p.end_frame_exclusive){return Err("invalid or overlapping evidence range".into())}}}}
  let mut route_ids=BTreeSet::new();let mut depth_ids=BTreeSet::new();for r in &self.routes{if r.id.is_empty()||r.label.is_empty()||!route_ids.insert(&r.id)||ids.contains(&r.id)||source_ids.contains(&r.id)||depth_ids.contains(&r.id)||r.id==r.depth.parameter_id||r.depth.parameter_id.is_empty()||!depth_ids.insert(&r.depth.parameter_id)||route_ids.contains(&r.depth.parameter_id)||ids.contains(&r.depth.parameter_id)||source_ids.contains(&r.depth.parameter_id)||r.depth.label.is_empty()||!valid_bounds(&r.depth.bounds){return Err("invalid or duplicate route/depth ID".into())}let source=self.sources.iter().find(|s|s.id==r.source_id).ok_or("dangling source")?;let p=self.parameters.iter().find(|p|p.id==r.parameter_id).ok_or("dangling destination")?;if !p.modulation_eligible{return Err("destination disallows modulation".into())}let depth_unit=if p.composition==Composition::MultiplyOnePlus||p.unit==Unit::Brightness{Unit::Unitless}else{p.unit};if r.depth.unit!=depth_unit{return Err("route depth unit does not match destination composition".into())}match (&source.port,&source.clock,p.composition){(Port::Control{semantic:Semantic::NormalizedLevel,unit:Unit::NormalizedAmplitude,bounds},Clock::SongSeconds,Composition::MultiplyOnePlus) if bounds.min>=0.&&bounds.max<=1.=>{},(Port::Control{semantic:Semantic::NormalizedLevel|Semantic::SignedScalar,unit:Unit::NormalizedAmplitude,..},Clock::SongSeconds,Composition::Add)=>{},_=>return Err("incompatible audio/control signal or units".into())}if let Some(weight)=&r.weight_source_id{if p.composition!=Composition::MultiplyOnePlus{return Err("weight source only supported for multiplicative routes".into())}let w=self.sources.iter().find(|s|s.id==*weight).ok_or("dangling weight source")?;match (&w.port,&w.clock){(Port::Control{semantic:Semantic::NormalizedLevel,unit:Unit::NormalizedAmplitude,bounds},Clock::SongSeconds) if bounds.min>=0.0&&bounds.max<=1.0=>{},_=>return Err("incompatible weight source".into())}}validate_authored(&r.depth.authored,&r.depth.bounds)?;if let Some(intervals)=&r.active_intervals{let mut last=0.;for i in intervals{if !i.start_seconds.is_finite()||!i.end_seconds.is_finite()||i.start_seconds<last||i.start_seconds>=i.end_seconds{return Err("invalid route activation intervals".into())}last=i.end_seconds;}}}
  fn binding_sets<'a>(a:&'a Authored,out:&mut Vec<&'a AnalyticBinding>){match a{Authored::BoundAnalytic{bindings,..}=>out.extend(bindings),Authored::Segmented{segments}=>for segment in segments{binding_sets(&segment.value,out)},_=>()}}
  let mut binding_ids=BTreeSet::new();let mut bindings=Vec::new();for authored in self.parameters.iter().map(|p|&p.authored).chain(self.routes.iter().map(|r|&r.depth.authored)){binding_sets(authored,&mut bindings)}
  for b in bindings {if ids.contains(&b.id)||source_ids.contains(&b.id)||route_ids.contains(&b.id)||depth_ids.contains(&b.id)||!binding_ids.insert(&b.id){return Err("duplicate analytic binding ID".into())}}

  Ok(())
 }
 /// Resolve only inside explicitly recorded evidence coverage. This is the
 /// safe full-parameter entry point for a bounded captured provider. The plain
 /// evaluator remains useful for a deliberately ratio-only tail adapter.
 pub fn evaluate_covered(&self,parameter_id:&str,time:f64,signals:&BTreeMap<String,SignalSample>)->Result<Projection,String>{self.evaluate(parameter_id,time,signals)}
 fn check_evidence_coverage(&self,parameter_id:&str,time:f64,projection:&Projection)->Result<(),String>{
  if let Some(scope)=&self.evidence_scope{let covered=|r:&EvidenceRange|time>=r.first_frame as f64/scope.fps as f64&&time<r.end_frame_exclusive as f64/scope.fps as f64;if !scope.parameters.iter().any(|r|r.id==parameter_id&&covered(r)){return Err("parameter outside evidence coverage".into())}for route in &projection.routes{if route.route_status==RouteStatus::Active&&(!scope.sources.iter().any(|r|r.id==route.source_id&&covered(r))||route.weight_source_id.as_ref().is_some_and(|id|!scope.sources.iter().any(|r|r.id==*id&&covered(r)))){return Err("source outside evidence coverage".into())}}}Ok(())
 }
 /// Resolve a full parameter only inside any declared evidence coverage.
 /// Missing/invalid active sources never silently become zero.
 pub fn evaluate(&self,parameter_id:&str,time:f64,signals:&BTreeMap<String,SignalSample>)->Result<Projection,String>{
  self.validate()?;let projection=self.evaluate_validated(parameter_id,time,signals,true)?;self.check_evidence_coverage(parameter_id,time,&projection)?;Ok(projection)
 }
 /// Evaluate factors outside parameter evidence only for a caller that cancels
 /// the identical unresolved baseline in a reference/edited route ratio.
 /// The returned physical value is NOT a valid full-parameter resolution.
 pub fn evaluate_unscoped_ratio_only(&self,parameter_id:&str,time:f64,signals:&BTreeMap<String,SignalSample>)->Result<Projection,String>{
  self.validate()?;self.evaluate_validated(parameter_id,time,signals,false)
 }
 fn evaluate_validated(&self,parameter_id:&str,time:f64,signals:&BTreeMap<String,SignalSample>,resolve_full:bool)->Result<Projection,String>{
  let index=self.parameters.iter().position(|p|p.id==parameter_id).ok_or("unknown parameter")?;
  let plans=compile_parameter_plans(self)?;
  self.evaluate_indexed(&plans[index],time,signals,resolve_full,None)
 }
 /// Internal execution seam: the caller owns an immutable validated document
 /// and the matching indices. Public legacy APIs still validate and check coverage.
 pub(crate) fn evaluate_indexed(&self,plan:&ParameterPlan,time:f64,signals:&BTreeMap<String,SignalSample>,resolve_full:bool,authored_values:Option<&BTreeMap<String,f64>>)->Result<Projection,String>{
  if !time.is_finite()||time<0.{return Err("invalid song clock".into())}let p=&self.parameters[plan.parameter_index];if p.composition!=Composition::MultiplyOnePlus{return Err("use additive evaluator for additive parameters".into())}let authored=indexed_authored(&p.id,&p.authored,time,authored_values)?;if !within(authored,&p.bounds){return Err("authored value outside bounds".into())}let mut valid=true;let mut out=Vec::new();
  for indexed in &plan.routes{let r=&self.routes[indexed.route_index];
   let depth=indexed_authored(&r.depth.parameter_id,&r.depth.authored,time,authored_values)?;if !within(depth,&r.depth.bounds){return Err("route depth outside bounds".into())}
   let state=if r.bypassed{RouteStatus::Bypassed}else if r.active_intervals.as_ref().is_some_and(|v|!v.iter().any(|i|time>=i.start_seconds&&time<i.end_seconds)){RouteStatus::Inactive}else if depth==0.{RouteStatus::ZeroDepth}else{RouteStatus::Active};
   let (status,signal)=signal_state(&self.sources[indexed.source_index],signals);let (weight_status,weight)=if let Some(index)=indexed.weight_source_index{let(s,w)=signal_state(&self.sources[index],signals);(Some(s),w)}else{(None,Some(1.0))};
   let contribution=if state!=RouteStatus::Active{Some(0.)}else if let (Some(value),Some(w))=(signal,weight){let factor=1.+depth*value;if !factor.is_finite()||factor<=0.{return Err("invalid multiplicative factor".into())}Some(w*factor.ln())}else{valid=false;None};
   out.push(RouteProjection{route_id:r.id.clone(),source_id:r.source_id.clone(),depth_parameter_id:r.depth.parameter_id.clone(),depth,source_status:status,weight_source_id:r.weight_source_id.clone(),weight_source_status:weight_status,weight:if r.weight_source_id.is_some(){weight}else{None},route_status:state,log_contribution:contribution,composition_index:0,stack_before_log:None,stack_after_log:None})
  }
  let mut stack=Some(authored.ln());for (order,&index) in plan.composition_order.iter().enumerate(){let route=&mut out[index];route.composition_index=order;route.stack_before_log=stack;stack=match(stack,route.log_contribution){(Some(x),Some(y))=>Some(x+y),_=>None};route.stack_after_log=stack;}
  let value=if valid&&resolve_full{let v=positive_stack_value(p,authored,stack.ok_or("invalid composition stack")?,out.iter().all(|r|r.log_contribution==Some(0.0)));if !within(v,&p.bounds){return Err("resolved parameter outside bounds".into())}Some(v)}else{None};Ok(Projection{resolution_scope:if resolve_full{ResolutionScope::Full}else{ResolutionScope::RatioOnly},parameter_id:p.id.clone(),time_seconds:time,authored_physical:authored,authored_log:authored.ln(),routes:out,resolved_physical:value,valid})
 }
}
/// Apply a changed typed resolution to a pinned historical output. A neutral
/// graph returns the saved value bit-for-bit, avoiding log/exp round-off.
/// The caller must authenticate the recorded frame and both signal sets.
pub fn resolve_pinned(reference:&Projection,edited:&Projection,recorded:f64,bounds:&Bounds)->Result<f64,String>{
 if reference.resolution_scope!=edited.resolution_scope||reference.parameter_id!=edited.parameter_id||reference.time_seconds!=edited.time_seconds||!reference.valid||!edited.valid||!within(recorded,bounds)||recorded<=0.{return Err("invalid pinned resolution".into())}let total=|p:&Projection|->Result<f64,String>{let mut v=p.authored_log;let mut routes:Vec<_>=p.routes.iter().collect();routes.sort_by(|a,b|a.route_id.cmp(&b.route_id));for r in routes{v+=r.log_contribution.ok_or("invalid route")?}Ok(v)};let a=total(reference)?;let b=total(edited)?;if a.to_bits()==b.to_bits(){return Ok(recorded)}let v=recorded*(b-a).exp();if !within(v,bounds){return Err("edited pinned output outside bounds".into())}Ok(v)
}
/// Evaluate exactly the caller-supplied clock range; missing samples never imply coverage.
pub fn evaluate_trace(doc:&Document,parameter_id:&str,clock:FrameClock,signals:&[BTreeMap<String,SignalSample>])->Result<Trace,String>{
 if clock.fps==0||clock.end_frame_exclusive<clock.first_frame||signals.len()!=clock.end_frame_exclusive-clock.first_frame{return Err("trace clock/coverage mismatch".into())}doc.validate()?;let plans=compile_parameter_plans(doc)?;let plan=plans.iter().find(|p|doc.parameters[p.parameter_index].id==parameter_id);let mut frames=Vec::with_capacity(signals.len());for(j,sample)in signals.iter().enumerate(){let frame=clock.first_frame+j;let time=frame as f64/clock.fps as f64;let value=doc.evaluate_indexed(plan.ok_or("unknown parameter")?,time,sample,true,None)?;doc.check_evidence_coverage(parameter_id,time,&value)?;frames.push(FrameProjection{frame,value})}Ok(Trace{clock,parameter_id:parameter_id.into(),frames})
}
#[cfg(test)]mod tests{
 use super::*;
 fn bounds(min:f64,max:f64)->Bounds{Bounds{min,max}}
 fn graph()->Document{Document{version:1,evidence_scope:None,parameters:vec![Parameter{id:"camera.zoom".into(),owner:"camera".into(),label:"Camera zoom".into(),timeline_parameter:None,authored_editable:None,unit:Unit::ZoomFactor,composition:Composition::MultiplyOnePlus,edit_coordinate:Coordinate::NaturalLog,bounds:bounds(0.01,10000.),automation_eligible:true,modulation_eligible:true,authored:Authored::Constant{value:1.35}}],sources:vec![Source{id:"guitar".into(),label:"Guitar envelope".into(),port:Port::Control{semantic:Semantic::NormalizedLevel,unit:Unit::NormalizedAmplitude,bounds:bounds(0.,1.)},clock:Clock::SongSeconds,provenance:Provenance::RecordedStudio{score_sha256:"a".repeat(64),input_sha256:"b".repeat(64),additional_input_sha256:vec![]}},Source{id:"kick".into(),label:"Kick attack".into(),port:Port::Control{semantic:Semantic::NormalizedLevel,unit:Unit::NormalizedAmplitude,bounds:bounds(0.,1.)},clock:Clock::SongSeconds,provenance:Provenance::RecordedStudio{score_sha256:"a".repeat(64),input_sha256:"b".repeat(64),additional_input_sha256:vec![]}}],routes:vec![Route{id:"guitar.zoom".into(),label:"Guitar zoom".into(),source_id:"guitar".into(),weight_source_id:None,parameter_id:"camera.zoom".into(),depth:Depth{parameter_id:"guitar.zoom.depth".into(),label:"Guitar depth".into(),unit:Unit::Unitless,bounds:bounds(0.,1.),authored:Authored::Constant{value:0.21}},bypassed:false,active_intervals:None,edit_policy:None},Route{id:"kick.zoom".into(),label:"Kick zoom".into(),source_id:"kick".into(),weight_source_id:None,parameter_id:"camera.zoom".into(),depth:Depth{parameter_id:"kick.zoom.depth".into(),label:"Kick depth".into(),unit:Unit::Unitless,bounds:bounds(0.,1.),authored:Authored::Constant{value:0.24}},bypassed:false,active_intervals:None,edit_policy:None}]}}
 #[test]fn analytic_baseline_and_route_activation(){
  use crate::choreography_expression::Expression;
  let mut d=graph();d.parameters[0].authored=Authored::Analytic{expression:Expression::Add{left:Box::new(Expression::Constant{value:1.0}),right:Box::new(Expression::Time)}};
  d.routes[0].active_intervals=Some(vec![ActiveInterval{start_seconds:1.0,end_seconds:2.0}]);d.routes[1].bypassed=true;
  let input=BTreeMap::new();let before=d.evaluate("camera.zoom",0.5,&input).unwrap();assert!(before.valid);assert_eq!(before.authored_physical,1.5);assert_eq!(before.routes[0].route_status,RouteStatus::Inactive);
  assert!(!d.evaluate("camera.zoom",1.0,&input).unwrap().valid);assert_eq!(d.evaluate("camera.zoom",2.0,&input).unwrap().routes[0].route_status,RouteStatus::Inactive);
  let restored:Document=serde_json::from_str(&serde_json::to_string(&d).unwrap()).unwrap();assert_eq!(restored,d);
  d.routes[0].active_intervals=Some(vec![ActiveInterval{start_seconds:2.0,end_seconds:1.0}]);assert!(d.validate().is_err());
 }
 #[test]fn bound_analytic_requires_exact_unique_valid_references(){
  use crate::choreography_expression::Expression;
  let mut d=graph();let binding=AnalyticBinding{id:"zoom.base".into(),label:"Base".into(),bounds:bounds(1.0,2.0),value:1.4};
  d.parameters[0].authored=Authored::BoundAnalytic{expression:Expression::Binding{id:"zoom.base".into()},bindings:vec![binding.clone()]};
  let input=BTreeMap::from([("guitar".into(),SignalSample::Silent),("kick".into(),SignalSample::Silent)]);assert_eq!(d.evaluate("camera.zoom",1.0,&input).unwrap().authored_physical,1.4);
  let mut bad=d.clone();let Authored::BoundAnalytic{bindings,..}=&mut bad.parameters[0].authored else{unreachable!()};bindings.push(binding);assert!(bad.validate().is_err());
  let mut bad=d.clone();let Authored::BoundAnalytic{bindings,..}=&mut bad.parameters[0].authored else{unreachable!()};bindings[0].value=f64::NAN;assert!(bad.validate().is_err());
  let mut bad=d.clone();let Authored::BoundAnalytic{bindings,..}=&mut bad.parameters[0].authored else{unreachable!()};bindings[0].id="wrong".into();assert!(bad.validate().is_err());
 }
 #[test]fn weighted_multiplicative_source_is_strict_and_matches_geometric_composition(){
  let mut d=graph();let mut blend=d.sources[0].clone();blend.id="blend".into();d.sources.push(blend);d.routes[0].weight_source_id=Some("blend".into());d.routes[1].bypassed=true;
  let input=BTreeMap::from([("guitar".into(),SignalSample::Valid{value:0.7}),("blend".into(),SignalSample::Valid{value:0.25})]);let p=d.evaluate("camera.zoom",1.0,&input).unwrap();let expected=1.35_f64*(1.0_f64+0.21*0.7).powf(0.25);assert!((p.resolved_physical.unwrap()-expected).abs()<1e-14);assert_eq!(p.routes[0].weight,Some(0.25));
  let missing=BTreeMap::from([("guitar".into(),SignalSample::Valid{value:0.7})]);assert!(!d.evaluate("camera.zoom",1.0,&missing).unwrap().valid);
  let mut bad=d.clone();bad.sources[2].port=Port::Control{semantic:Semantic::SignedScalar,unit:Unit::NormalizedAmplitude,bounds:bounds(-1.0,1.0)};assert!(bad.validate().is_err());let mut bad=d.clone();bad.routes[0].weight_source_id=Some("missing".into());assert!(bad.validate().is_err());
  let mut zero=d.clone();zero.routes[0].depth.authored=Authored::Constant{value:0.0};assert!(zero.evaluate("camera.zoom",1.0,&BTreeMap::new()).unwrap().valid);
  let mut negative=d.clone();negative.routes[0].depth.bounds=bounds(-2.0,1.0);negative.routes[0].depth.authored=Authored::Constant{value:-2.0};assert!(negative.evaluate("camera.zoom",1.0,&input).is_err());
  d.evidence_scope=Some(EvidenceScope{fps:60,parameters:vec![EvidenceRange{id:"camera.zoom".into(),first_frame:60,end_frame_exclusive:120}],sources:vec![EvidenceRange{id:"guitar".into(),first_frame:60,end_frame_exclusive:120},EvidenceRange{id:"blend".into(),first_frame:60,end_frame_exclusive:90}]});assert!(d.evaluate("camera.zoom",1.0,&input).is_ok());assert!(d.evaluate("camera.zoom",1.5,&input).is_err());
 }
 #[test]fn segmented_bound_analytic_preserves_gaps_and_unique_ids(){
  use crate::choreography_expression::Expression;
  let mut d=graph();d.routes.clear();d.sources.clear();let segment=|id:&str,first,end|AuthoredSegment{fps:60,first_frame:first,end_frame_exclusive:end,value:Box::new(Authored::BoundAnalytic{expression:Expression::Binding{id:id.into()},bindings:vec![AnalyticBinding{id:id.into(),label:"Value".into(),bounds:bounds(1.0,2.0),value:1.4}]})};
  d.parameters[0].authored=Authored::Segmented{segments:vec![segment("first",60,120),segment("second",180,240)]};assert!(d.validate().is_ok());assert!((d.evaluate("camera.zoom",1.0,&BTreeMap::new()).unwrap().resolved_physical.unwrap()-1.4).abs()<1e-14);assert!(d.evaluate("camera.zoom",2.0,&BTreeMap::new()).is_err());
  d.parameters[0].authored=Authored::Segmented{segments:vec![segment("same",60,120),segment("same",180,240)]};assert!(d.validate().is_err());
 }
 #[test]fn weighted_outro_recorded_trace_matches_legacy_kick_edit(){
  use crate::choreography::{Interpolation as LegacyInterpolation,Keyframe};use crate::choreography_outro_zoom_kick::{apply_outro_zoom_kick,OutroZoomKick,OutroZoomKickTrace};
  let raw=include_str!("../../docs/research/lateralus/outro-camera-components.json");let source:serde_json::Value=serde_json::from_str(raw).unwrap();let legacy_source:OutroZoomKickTrace=serde_json::from_str(raw).unwrap();let score:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let original:Vec<[f64;10]>=serde_json::from_value(score["frames"].clone()).unwrap();
  let data=source["zoom_frames"].as_array().unwrap();let mut d=graph();d.parameters[0].bounds=bounds(0.001,100000.0);d.parameters[0].authored=Authored::Envelope{interpolation:Interpolation::Linear,keys:data.iter().enumerate().map(|(i,v)|Key{id:format!("base.{i}"),time:(31860+i)as f64/60.0,value:v["authored_zoom"].as_f64().unwrap()}).collect(),fallback:None};d.sources[0].id="attack".into();d.sources[1].id="blend".into();d.routes.truncate(1);d.routes[0].source_id="attack".into();d.routes[0].weight_source_id=Some("blend".into());d.routes[0].depth.authored=Authored::Constant{value:0.32};let mut edit=d.clone();edit.routes[0].depth.authored=Authored::Constant{value:0.24};
  let mut legacy=original.clone();apply_outro_zoom_kick(&mut legacy,60.0,OutroZoomKick{gain:0.24,reference_gain:0.32,interpolation:LegacyInterpolation::Linear,keyframes:Vec::<Keyframe>::new()},&legacy_source).unwrap();
  for (j,v) in data.iter().enumerate(){let i=31860+j;let t=i as f64/60.0;let u=((t-552.25)/12.0).clamp(0.0,1.0);let fade=1.0-u*u*u*(10.0+u*(-15.0+6.0*u));let signals=BTreeMap::from([("attack".into(),SignalSample::Valid{value:v["kick_attack"].as_f64().unwrap()*fade}),("blend".into(),SignalSample::Valid{value:v["transition_blend"].as_f64().unwrap()})]);let a=d.evaluate("camera.zoom",t,&signals).unwrap();let b=edit.evaluate("camera.zoom",t,&signals).unwrap();let out=resolve_pinned(&a,&b,original[i][4],&d.parameters[0].bounds).unwrap();assert!((a.resolved_physical.unwrap()-original[i][4]).abs()<2e-12,"reference {i}");assert!((out-legacy[i][4]).abs()<2e-12,"edited {i}");}
 }
 #[test]fn graph_contract_and_statuses(){let mut d=graph();assert!(d.validate().is_ok());let round:Document=serde_json::from_str(&serde_json::to_string(&d).unwrap()).unwrap();assert_eq!(d,round);let mut input=BTreeMap::new();input.insert("guitar".into(),SignalSample::Valid{value:0.5});let missing=d.evaluate("camera.zoom",1.,&input).unwrap();assert!(!missing.valid&&missing.resolved_physical.is_none());assert_eq!(missing.routes[1].source_status,SourceStatus::Missing);assert!(missing.routes[1].log_contribution.is_none());assert!(missing.routes[1].stack_before_log.is_some());assert!(missing.routes[1].stack_after_log.is_none());input.insert("kick".into(),SignalSample::Silent);let silent=d.evaluate("camera.zoom",1.,&input).unwrap();assert!(silent.valid);assert_eq!(silent.routes[1].source_status,SourceStatus::Silent);input.insert("kick".into(),SignalSample::Invalid{reason:"disconnected".into()});assert!(!d.evaluate("camera.zoom",1.,&input).unwrap().valid);d.routes[1].depth.authored=Authored::Constant{value:0.};let zero=d.evaluate("camera.zoom",1.,&input).unwrap();assert!(zero.valid);assert_eq!(zero.routes[1].route_status,RouteStatus::ZeroDepth);assert_eq!(zero.routes[1].source_status,SourceStatus::Invalid);d.routes[1].bypassed=true;assert_eq!(d.evaluate("camera.zoom",1.,&input).unwrap().routes[1].route_status,RouteStatus::Bypassed);let mut reordered=graph();let valid_input=BTreeMap::from([("guitar".into(),SignalSample::Valid{value:0.37}),("kick".into(),SignalSample::Valid{value:0.61})]);let before=reordered.evaluate("camera.zoom",1.,&valid_input).unwrap();reordered.routes.reverse();let after=reordered.evaluate("camera.zoom",1.,&valid_input).unwrap();assert_eq!(before.resolved_physical.unwrap().to_bits(),after.resolved_physical.unwrap().to_bits());assert_eq!(after.routes[0].route_id,"kick.zoom");for route in &after.routes{let original=before.routes.iter().find(|x|x.route_id==route.route_id).unwrap();assert_eq!(route.composition_index,original.composition_index);assert_eq!(route.stack_before_log,original.stack_before_log);assert_eq!(route.stack_after_log,original.stack_after_log);}assert_eq!(resolve_pinned(&before,&after,1.23456789,&bounds(0.01,10000.)).unwrap().to_bits(),1.23456789_f64.to_bits());let mut narrow=graph();narrow.parameters[0].bounds=bounds(1.3,1.4);let strong=BTreeMap::from([("guitar".into(),SignalSample::Valid{value:1.}),("kick".into(),SignalSample::Valid{value:1.})]);assert!(narrow.evaluate("camera.zoom",1.,&strong).is_err());let ratio=narrow.evaluate_unscoped_ratio_only("camera.zoom",1.,&strong).unwrap();assert!(ratio.valid&&ratio.resolved_physical.is_none());let mut bad=d.clone();bad.sources[0].port=Port::Audio{channels:2};bad.sources[0].clock=Clock::AudioSamples{sample_rate_hz:48000};assert!(bad.validate().is_err());let mut bad=d.clone();bad.sources[0].port=Port::Control{semantic:Semantic::SignedScalar,unit:Unit::NormalizedAmplitude,bounds:bounds(0.,1.)};assert!(bad.validate().is_err());let mut bad=d.clone();bad.routes[0].source_id="camera.zoom".into();assert!(bad.validate().is_err());let mut bad=d.clone();bad.routes[1].depth.parameter_id=bad.routes[0].depth.parameter_id.clone();assert!(bad.validate().is_err());let mut bad=d.clone();bad.routes[0].depth.authored=Authored::Constant{value:2.};assert!(bad.validate().is_err());}
 #[test]fn pre2_original_zoom_and_pinned_noop(){let src:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/pre2-post2-camera.json")).unwrap();let score:serde_json::Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let p=&src["prechorus2"];let first=p["first_frame"].as_u64().unwrap()as usize;let end=p["end_frame_exclusive"].as_u64().unwrap()as usize;let arr=|key:&str|p[key].as_array().unwrap().iter().map(|v|v.as_f64().unwrap()).collect::<Vec<_>>();let guitar=arr("guitar_follow");let kick=arr("kick_attack");let gg=arr("guitar_gain");let kg=arr("kick_gain");let mut doc=graph();for (r,values) in doc.routes.iter_mut().zip([gg,kg]){r.depth.authored=Authored::Envelope{interpolation:Interpolation::Linear,keys:values.into_iter().enumerate().map(|(i,v)|Key{id:format!("k{i}"),time:(first+i)as f64/60.,value:v}).collect(),fallback:None}}let restored:Document=serde_json::from_str(&serde_json::to_string(&doc).unwrap()).unwrap();assert_eq!(doc,restored);let b=doc.parameters[0].bounds.clone();let mut max=0.0_f64;for i in first..end{let j=i-first;let input=BTreeMap::from([("guitar".into(),SignalSample::Valid{value:guitar[j]}),("kick".into(),SignalSample::Valid{value:kick[j]})]);let projection=doc.evaluate("camera.zoom",i as f64/60.,&input).unwrap();let recorded=score["frames"][i][4].as_f64().unwrap();max=max.max((projection.resolved_physical.unwrap()-recorded).abs());assert_eq!(resolve_pinned(&projection,&projection,recorded,&b).unwrap().to_bits(),recorded.to_bits());}assert!(max<2e-12,"{max}");let mut changed=doc.clone();changed.routes[0].depth.authored=Authored::Constant{value:0.1};let i=first+500;let j=i-first;let input=BTreeMap::from([("guitar".into(),SignalSample::Valid{value:guitar[j]}),("kick".into(),SignalSample::Valid{value:kick[j]})]);let a=doc.evaluate("camera.zoom",i as f64/60.,&input).unwrap();let z=changed.evaluate("camera.zoom",i as f64/60.,&input).unwrap();let rec=score["frames"][i][4].as_f64().unwrap();let edited=resolve_pinned(&a,&z,rec,&b).unwrap();let expected=1.35*(1.+0.1*guitar[j])*(1.+evaluate_authored(&doc.routes[1].depth.authored,i as f64/60.)*kick[j]);assert!((edited-expected).abs()<2e-12);assert_eq!(z.routes[0].route_id,"guitar.zoom");assert_eq!(z.routes[1].route_id,"kick.zoom");let clock=FrameClock{fps:60,first_frame:i,end_frame_exclusive:i+1};let trace=evaluate_trace(&changed,"camera.zoom",clock,&[input]).unwrap();assert_eq!(trace.frames[0].frame,i);assert!(evaluate_trace(&changed,"camera.zoom",FrameClock{fps:60,first_frame:0,end_frame_exclusive:2},&[]).is_err());}
}
#[cfg(test)]mod import_tests{use super::*;#[test]fn tagged_payloads_reject_unknown_fields(){assert!(serde_json::from_str::<Authored>(r#"{"kind":"constant","value":1.0,"extra":true}"#).is_err());assert!(serde_json::from_str::<Port>(r#"{"kind":"audio","channels":2,"extra":true}"#).is_err());}}
