//! Export the authenticated bounded historical route fixture for the editor.
use runtime_core::choreography_pre2_routing_fixture::Pre2Fixture;
fn main()->Result<(),Box<dyn std::error::Error>>{
 let f=Pre2Fixture::from_pinned_bytes(include_bytes!("../../docs/research/lateralus/choreography-snapshot.json"),include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json"),include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json"))?;
 println!("{}",serde_json::json!({"document":f.document,"coverage":f.coverage}));Ok(())
}
