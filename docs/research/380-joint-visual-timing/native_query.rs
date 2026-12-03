//! Standalone offline experiment. Copy into an isolated checkout, not production.
//! Project constructor retained from metric_planning_audition.rs at 6d71d619a651976855a564d7e4b7e8fc6319d61f.
use runtime_core::choreography_routing::Authored;
use runtime_core::distance_field::load_builtin_distance_field;
use runtime_core::geometry_provider::{AUTHORING_GEOMETRY_PROVIDER_VERSION, QUARTIC_METRIC_PROVIDER_VERSION};
use runtime_core::project::{CompiledProject, Marker, Project};
use runtime_core::project_map_path::{MapNode, MapPath, PlanningSensitivityMetric, PlanningSensitivityPolicy};
use runtime_core::project_spline::{EndpointContinuation, JetNode, Spline, SplineCoordinate};
use runtime_core::project_transport::AutomationClock;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
const DURATION:f64=10.; const DEPARTURE:f64=1.; const ARRIVAL:f64=9.; const FPS:u32=30;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Candidate {id:String,from:[f64;2],to:[f64;2],zoom:f64,camera_center:[f64;2],queries:BTreeMap<String,BTreeMap<String,Vec<f64>>>}
fn project(candidate:&Candidate,sensitivity:bool)->Result<Project,String>{
    let mut path=MapPath::constant(candidate.from);
    path.geometry.provider_version=AUTHORING_GEOMETRY_PROVIDER_VERSION.into();
    if sensitivity{path.geometry.sensitivity_metric=Some(PlanningSensitivityMetric{provider_version:QUARTIC_METRIC_PROVIDER_VERSION.into(),epsilon:0.5,policy:PlanningSensitivityPolicy::OperationalContinuation});}
    for (id,time,c) in [("departure",DEPARTURE,candidate.from),("arrival",ARRIVAL,candidate.to),("end",DURATION,candidate.to)] {
        path.nodes.push(MapNode{id:id.into(),time,c,jets:None,incoming:None,outgoing:None});
    }
    let mut p=Project::new(&candidate.id,"Controlled metric audition",DURATION)?;
    p.instrument.scale_twist_path=None;p.instrument.c_path=Some(path);
    for (id,value) in [("camera.zoom",candidate.zoom),("camera.center_real",candidate.camera_center[0]),("camera.center_imag",candidate.camera_center[1]),("camera.rotation",0.),("color.palette_phase",0.35),("color.saturation",0.85),("color.brightness",0.65)]{p.set_authored_control(id,Authored::Constant{value},None)?;}
    p.set_authored_control("color.palette_phase",Authored::Spline{spline:Spline{time_coordinate:AutomationClock::SongSeconds,coordinate:SplineCoordinate::Linear,continuation:EndpointContinuation::Taylor,nodes:vec![JetNode{id:"palette-drift-cancel".into(),time:0.,value:0.35,velocity:-0.02,acceleration:0.,jerk:0.}]}},None)?;
    p.markers=vec![Marker{id:"marker-departure".into(),label:"Depart".into(),time_seconds:DEPARTURE},Marker{id:"marker-arrival".into(),label:"Arrive".into(),time_seconds:ARRIVAL}];Ok(p)
}
fn main()->Result<(),Box<dyn std::error::Error>>{
 let mut args=std::env::args().skip(1);let input=args.next().ok_or("missing query manifest")?;let output=args.next().ok_or("missing output")?;
 let candidates:Vec<Candidate>=serde_json::from_slice(&std::fs::read(input)?)?;
 load_builtin_distance_field("mandelbrot_default")?;
 let mut results=BTreeMap::<String,Value>::new();
 for candidate in candidates {
  for (metric,sensitivity) in [("shore",false),("sensitivity",true)] {
   let compiled=CompiledProject::compile(project(&candidate,sensitivity)?)?;
   if compiled.authored_c(DEPARTURE)?!=candidate.from || compiled.authored_c(ARRIVAL)?!=candidate.to {return Err("anchor mismatch".into());}
   let mut tracks=BTreeMap::<String,Vec<[f64;2]>>::new();
   for (key,times) in candidate.queries.get(metric).ok_or("missing query track")? {
    let mut positions=Vec::new();
    for &t in times {
     if !t.is_finite() || t<0. || t>DURATION {return Err("invalid query time".into());}
     let c=compiled.authored_c(t)?;
     let f=compiled.evaluate(t,&BTreeMap::new())?;
     if (f.parameters["julia.seed_real"]-c[0]).abs()>1e-12 || (f.parameters["julia.seed_imag"]-c[1]).abs()>1e-12 {return Err("unexpected modulation".into());}
     positions.push(c);
    }
    tracks.insert(key.clone(),positions);
   }
   results.insert(format!("{}/{}",candidate.id,metric),json!({"tracks":tracks,"diagnostics":compiled.map_path().ok_or("missing compiled map")?.diagnostics()}));
  }
 }
 std::fs::write(output,serde_json::to_vec(&results)?)?;Ok(())
}
