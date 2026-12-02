#[path="support/routing.rs"] mod routing_support;
use std::io::{self,Read};use serde::Deserialize;
use runtime_core::choreography_brightness_batch_adapter::{Chorus2HighAdapter,FinaleAdapter,HeldAdapter,Post2Adapter};
use runtime_core::choreography_chorus2_routing_fixture::Chorus2Fixture;
use runtime_core::choreography_pre2_routing_fixture::Pre2Fixture;
use runtime_core::choreography_routing::Document;
use runtime_core::choreography_routing_batch::execute;
#[derive(Deserialize)]#[serde(deny_unknown_fields)]struct Request{document:Document,providers:Vec<String>}
fn main()->Result<(),Box<dyn std::error::Error>>{
 let mut input=String::new();io::stdin().read_to_string(&mut input)?;let request:Request=serde_json::from_str(&input)?;
 let score=include_bytes!("../../docs/research/lateralus/choreography-snapshot.json");let pre=include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json");let zoom=include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json");
 routing_support::transform_zoom(&request.document,|part|{let old=Pre2Fixture::from_pinned_bytes(score,pre,zoom)?;if old.validate_pinned_document(part).is_err(){Chorus2Fixture::from_pinned_bytes(score,pre,zoom)?.validate_pinned_document(part)?}Ok(part.clone())})?;
 let high=Chorus2HighAdapter{score,drive:include_bytes!("../../docs/research/lateralus/chorus2-brightness-high-drive.json"),chorus:include_bytes!("../../docs/research/lateralus/choreography-chorus2-brightness-components.json"),solo:include_bytes!("../../docs/research/lateralus/choreography-solo1-brightness-components.json")};
 let finale=FinaleAdapter{score,drive:include_bytes!("../../docs/research/lateralus/finale-brightness-drives.json"),components:[include_bytes!("../../docs/research/lateralus/choreography-finale-guitar-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-fullband-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-feet-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-wind-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-ride-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-finale-spiral-brightness-components.json")]};
 let held=HeldAdapter{score,drive:include_bytes!("../../docs/research/lateralus/held-brightness-low-drive.json"),components:include_bytes!("../../docs/research/lateralus/choreography-held-chords-brightness-components.json")};
 let post2=Post2Adapter{score,drive:include_bytes!("../../docs/research/lateralus/post2-brightness-raw-low-drive.json"),components:include_bytes!("../../docs/research/lateralus/choreography-postchorus2-brightness-components.json")};
 println!("{}",serde_json::to_string(&execute(&request.document,&request.providers,&[&high,&finale,&held,&post2])?)?);Ok(())
}
