use runtime_core::choreography_brightness_partition::split;
use runtime_core::choreography_chorus2_brightness_routing::Chorus2BrightnessFixture;
use runtime_core::choreography_finale_brightness_routing::FinaleBrightnessFixture;
use runtime_core::choreography_brightness_batch_adapter::{held_spec,post2_spec};
use runtime_core::choreography_recorded_additive::RecordedAdditiveFixture;
use runtime_core::choreography_routing::Document;
use runtime_core::choreography_routing_partition::{partition,merge,ProviderSpec};

pub fn transform_zoom<F>(document:&Document,operation:F)->Result<Document,String>
where F:FnOnce(&Document)->Result<Document,String>{
 if !document.parameters.iter().any(|p|p.id=="color.brightness"){return operation(document)}
 let (zoom,brightness)=split(document)?;
 if let Some(high)=brightness.high {Chorus2BrightnessFixture::from_pinned_bytes(include_bytes!("../../../docs/research/lateralus/choreography-snapshot.json"),include_bytes!("../../../docs/research/lateralus/chorus2-brightness-high-drive.json"),include_bytes!("../../../docs/research/lateralus/choreography-chorus2-brightness-components.json"),include_bytes!("../../../docs/research/lateralus/choreography-solo1-brightness-components.json"))?.validate_pinned_document(&high)?;}
 if let Some(finale)=brightness.finale {FinaleBrightnessFixture::from_pinned_bytes(include_bytes!("../../../docs/research/lateralus/choreography-snapshot.json"),include_bytes!("../../../docs/research/lateralus/finale-brightness-drives.json"),[include_bytes!("../../../docs/research/lateralus/choreography-finale-guitar-brightness-components.json"),include_bytes!("../../../docs/research/lateralus/choreography-finale-fullband-brightness-components.json"),include_bytes!("../../../docs/research/lateralus/choreography-finale-feet-brightness-components.json"),include_bytes!("../../../docs/research/lateralus/choreography-finale-wind-brightness-components.json"),include_bytes!("../../../docs/research/lateralus/choreography-finale-ride-brightness-components.json"),include_bytes!("../../../docs/research/lateralus/choreography-finale-spiral-brightness-components.json")])?.validate_pinned_document(&finale)?;}
 if let Some(held)=brightness.held {RecordedAdditiveFixture::from_pinned_bytes(include_bytes!("../../../docs/research/lateralus/choreography-snapshot.json"),include_bytes!("../../../docs/research/lateralus/held-brightness-low-drive.json"),include_bytes!("../../../docs/research/lateralus/choreography-held-chords-brightness-components.json"),&held_spec())?.validate_pinned_document(&held)?;}
 if let Some(post2)=brightness.post2 {RecordedAdditiveFixture::from_pinned_bytes(include_bytes!("../../../docs/research/lateralus/choreography-snapshot.json"),include_bytes!("../../../docs/research/lateralus/post2-brightness-raw-low-drive.json"),include_bytes!("../../../docs/research/lateralus/choreography-postchorus2-brightness-components.json"),&post2_spec())?.validate_pinned_document(&post2)?;}
 let source_ids:Vec<&str>=document.sources.iter().filter(|s|s.id.starts_with("studio.")&&s.id.ends_with(".brightness_response")).map(|s|s.id.as_str()).collect();
 let specs=[ProviderSpec{parameters:&["camera.zoom"],sources:&["studio.guitar.zoom_response","studio.kick.zoom_response"]},ProviderSpec{parameters:&["color.brightness"],sources:&source_ids}];
 let parts=partition(document,&specs)?;merge(&[operation(&zoom)?,parts[1].clone()])
}
