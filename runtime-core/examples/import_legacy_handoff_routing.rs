#[path="support/routing.rs"] mod routing_support;
use std::io::{self,Read};use serde::{Deserialize,Serialize};
use runtime_core::choreography_chorus2_routing_fixture::Chorus2Fixture;
use runtime_core::choreography_chorus2_solo_zoom::Chorus2SoloZoom;
use runtime_core::choreography_routing::Document;
#[derive(Deserialize)]#[serde(deny_unknown_fields)]struct Request{document:Document,controls:Controls}
#[derive(Deserialize)]#[serde(deny_unknown_fields)]struct Controls{chorus2_handoff_zoom:Chorus2SoloZoom}
#[derive(Serialize)]struct Response{document:Document,consumed_fields:Vec<&'static str>}
fn main()->Result<(),Box<dyn std::error::Error>>{
 let mut input=String::new();io::stdin().read_to_string(&mut input)?;let request:Request=serde_json::from_str(&input)?;
 let fixture=Chorus2Fixture::from_pinned_bytes(include_bytes!("../../docs/research/lateralus/choreography-snapshot.json"),include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json"),include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json"))?;
 let document=routing_support::transform_zoom(&request.document,|part|fixture.import_legacy_handoff(part,&request.controls.chorus2_handoff_zoom))?;
 println!("{}",serde_json::to_string(&Response{document,consumed_fields:vec!["chorus2_handoff_zoom"]})?);Ok(())
}
