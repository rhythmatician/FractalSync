use std::io::{self,Read};
use runtime_core::choreography_chorus2_brightness_routing::Chorus2BrightnessFixture;
use runtime_core::choreography_chorus2_routing_fixture::Chorus2Fixture;
use runtime_core::choreography_pre2_routing_fixture::Pre2Fixture;
use runtime_core::choreography_routing::Document;
use runtime_core::choreography_routing_partition::merge;
fn main()->Result<(),Box<dyn std::error::Error>>{
 let mut input=String::new();io::stdin().read_to_string(&mut input)?;let old:Document=serde_json::from_str(&input)?;
 let score=include_bytes!("../../docs/research/lateralus/choreography-snapshot.json");let pre=include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json");let zoom=include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json");
 let old_fixture=Pre2Fixture::from_pinned_bytes(score,pre,zoom)?;if old_fixture.validate_pinned_document(&old).is_err(){Chorus2Fixture::from_pinned_bytes(score,pre,zoom)?.validate_pinned_document(&old)?;}
 let brightness=Chorus2BrightnessFixture::from_pinned_bytes(score,include_bytes!("../../docs/research/lateralus/chorus2-brightness-high-drive.json"),include_bytes!("../../docs/research/lateralus/choreography-chorus2-brightness-components.json"),include_bytes!("../../docs/research/lateralus/choreography-solo1-brightness-components.json"))?;
 println!("{}",serde_json::to_string(&merge(&[old,brightness.document])?)?);Ok(())
}
