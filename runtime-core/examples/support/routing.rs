use runtime_core::choreography_chorus2_brightness_routing::Chorus2BrightnessFixture;
use runtime_core::choreography_routing::Document;
use runtime_core::choreography_routing_partition::{partition,transform,ProviderSpec};

pub fn transform_zoom<F>(document:&Document,operation:F)->Result<Document,String>
where F:FnOnce(&Document)->Result<Document,String>{
 if !document.parameters.iter().any(|p|p.id=="color.brightness"){return operation(document)}
 let specs=[ProviderSpec{parameters:&["camera.zoom"],sources:&["studio.guitar.zoom_response","studio.kick.zoom_response"]},ProviderSpec{parameters:&["color.brightness"],sources:&["studio.high.brightness_response","studio.held_low.brightness_response"]}];
 let parts=partition(document,&specs)?;
 let fixture=Chorus2BrightnessFixture::from_pinned_bytes(include_bytes!("../../../docs/research/lateralus/choreography-snapshot.json"),include_bytes!("../../../docs/research/lateralus/chorus2-brightness-high-drive.json"),include_bytes!("../../../docs/research/lateralus/choreography-chorus2-brightness-components.json"),include_bytes!("../../../docs/research/lateralus/choreography-solo1-brightness-components.json"))?;
 fixture.validate_pinned_document(&parts[1])?;
 transform(document,&specs,0,operation)
}
