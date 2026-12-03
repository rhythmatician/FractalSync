//! Project one persistent graph into independently source-validatable spans.
use crate::choreography_routing::Document;
use crate::choreography_routing_partition::{extract_additive_segment,partition,ProviderSpec};
pub struct BrightnessPartitions{pub high:Option<Document>,pub finale:Option<Document>,pub held:Option<Document>,pub post2:Option<Document>}
pub fn split(document:&Document)->Result<(Document,BrightnessPartitions),String>{
 let has_high=document.sources.iter().any(|s|s.id=="studio.high.brightness_response");let has_finale=document.sources.iter().any(|s|s.id=="studio.finale.low.brightness_response");let has_held=document.sources.iter().any(|s|s.id=="studio.held.low.brightness_response");let has_post2=document.sources.iter().any(|s|s.id=="studio.post2.raw_low.brightness_response");
 if !has_high&&!has_finale&&!has_held&&!has_post2{return Err("no supported brightness source".into())}
 let mut source_ids=Vec::new();if has_high{source_ids.extend(["studio.high.brightness_response","studio.held_low.brightness_response"])}if has_finale{source_ids.extend(["studio.finale.low.brightness_response","studio.finale.kick.brightness_response"])}if has_held{source_ids.push("studio.held.low.brightness_response")}if has_post2{source_ids.extend(["studio.post2.raw_low.brightness_response","studio.post2.chaos_low.brightness_response","studio.post2.chaos_high.brightness_response"])}
 let specs=[ProviderSpec{parameters:&["camera.zoom"],sources:&["studio.guitar.zoom_response","studio.kick.zoom_response"]},ProviderSpec{parameters:&["color.brightness"],sources:&source_ids}];
 let mut parts=partition(document,&specs)?.into_iter();let zoom=parts.next().ok_or("missing zoom provider")?;let brightness=parts.next().ok_or("missing brightness provider")?;
 let high=if has_high{Some(extract_additive_segment(&brightness,"color.brightness",13862,14918,&["studio.high.brightness_response","studio.held_low.brightness_response"])?)}else{None};
 let finale=if has_finale{Some(extract_additive_segment(&brightness,"color.brightness",26340,30047,&["studio.finale.low.brightness_response","studio.finale.kick.brightness_response"])?)}else{None};
 let held=if has_held{Some(extract_additive_segment(&brightness,"color.brightness",31860,33856,&["studio.held.low.brightness_response"])?)}else{None};
 let post2=if has_post2{Some(extract_additive_segment(&brightness,"color.brightness",16303,17160,&["studio.post2.raw_low.brightness_response","studio.post2.chaos_low.brightness_response","studio.post2.chaos_high.brightness_response"])?)}else{None};
 Ok((zoom,BrightnessPartitions{high,finale,held,post2}))
}
