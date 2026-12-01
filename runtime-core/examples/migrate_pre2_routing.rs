#[path="support/routing.rs"] mod routing_support;
use std::io::{self, Read};
use runtime_core::choreography_chorus2_routing_fixture::Chorus2Fixture;
use runtime_core::choreography_routing::Document;

fn main()->Result<(),Box<dyn std::error::Error>> {
    let mut input=String::new();io::stdin().read_to_string(&mut input)?;
    let old:Document=serde_json::from_str(&input)?;
    let fixture=Chorus2Fixture::from_pinned_bytes(include_bytes!("../../docs/research/lateralus/choreography-snapshot.json"),include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json"),include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json"))?;
    println!("{}",serde_json::to_string(&routing_support::transform_zoom(&old,|part|fixture.migrate_pre2_document(part))?)?);
    Ok(())
}
