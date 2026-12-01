//! Original visible verse transfer tables; caller selects activation by cue.
use serde::Deserialize;

#[derive(Clone,Debug,Deserialize)]pub struct Source {pub version:u32,pub reference_sha256:String,pub palettes:Palettes,pub timing:Timings,pub output_table_precision:u32}
#[derive(Clone,Debug,Deserialize)]pub struct Palettes {pub black:[[f64;4];3],pub white:[[f64;4];3],pub red:[[f64;4];3],pub yellow:[[f64;4];3]}
#[derive(Clone,Debug,Deserialize)]pub struct Timings {#[serde(rename="Verse 1")]pub verse1:[f64;5],#[serde(rename="Verse 2")]pub verse2:[f64;5]}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]pub enum Verse {One,Two}
#[derive(Clone,Copy,Debug)]pub struct ActiveCue {pub verse:Verse,pub start:f64,pub end:f64}
fn smooth(x:f64)->f64 {let x=x.clamp(0.0,1.0);x*x*(3.0-2.0*x)}
fn mix(a:f64,b:f64,w:f64)->f64 {a+(b-a)*w}

/// The returned 3×4 tables follow sRGB desaturation. A browser adapter must
/// format each value to four decimal places as in the original SVG filter.
/// Activation outside verse cues and authentication of source bytes belong
/// to the caller. Optional timing overrides are in studio seconds.
pub fn verse_palette_tables(source:&Source,verse:Verse,time:f64,timing_override:Option<[f64;5]>)->Result<[[f64;4];3],&'static str>{
 if source.version!=1||source.reference_sha256!="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565"||source.output_table_precision!=4||!time.is_finite(){return Err("Invalid verse palette source or time")}
 let t=timing_override.unwrap_or(match verse{Verse::One=>source.timing.verse1,Verse::Two=>source.timing.verse2});
 if t.iter().any(|x|!x.is_finite())||t[0]>=t[1]||t[2]>=t[3]||t[3]>=t[4]{return Err("Invalid verse palette transition times")}
 let p=&source.palettes;if [&p.black,&p.white,&p.red,&p.yellow].iter().flat_map(|p|p.iter().flatten()).any(|v|!v.is_finite()||*v<0.0||*v>1.0){return Err("Invalid verse palette table")}
 let white=smooth((time-t[0])/(t[1]-t[0]));let red=smooth((time-t[2])/(t[3]-t[2]));let yellow=smooth((time-t[3])/(t[4]-t[3]));
 Ok(std::array::from_fn(|c|std::array::from_fn(|i|mix(mix(mix(p.black[c][i],p.white[c][i],white),p.red[c][i],red),p.yellow[c][i],yellow))))
}

/// Select the original presentation only inside the caller's explicit cue.
pub fn verse_palette_when_active(source:&Source,cue:ActiveCue,time:f64,timing_override:Option<[f64;5]>)->Result<Option<[[f64;4];3]>,&'static str>{
 if !cue.start.is_finite()||!cue.end.is_finite()||cue.start>=cue.end||!time.is_finite(){return Err("Invalid verse palette cue")}
 if time<cue.start||time>=cue.end{return Ok(None)}
 verse_palette_tables(source,cue.verse,time,timing_override).map(Some)
}

#[cfg(test)]mod tests{use super::*;use serde_json::Value;
#[test]fn matches_active_svg_all_frames_and_validates_overrides(){
 let s:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/verse-palette-source.json")).unwrap();let fingerprint:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/verse-palette-fingerprint.json")).unwrap();
 let mut hash:u64=14695981039346656037;let mut count=0;
 for (verse,start,end) in [(Verse::One,5931,7443),(Verse::Two,10721,12213)] {for i in start..end{let table=verse_palette_tables(&s,verse,i as f64/60.0,None).unwrap();for x in table.iter().flatten(){let text=format!("{x:.4}");let value=(text.parse::<f64>().unwrap()*10000.0).round() as u16;for byte in value.to_le_bytes(){hash=(hash^(byte as u64)).wrapping_mul(1099511628211)}}count+=1}}
 assert_eq!(format!("{hash:016x}"),fingerprint["fnv64"].as_str().unwrap());assert_eq!(count,fingerprint["frames"].as_u64().unwrap());
 let expected=verse_palette_tables(&s,Verse::One,100.0,None).unwrap();let mut timing=s.timing.verse1;timing[0]+=0.2;assert_ne!(expected,verse_palette_tables(&s,Verse::One,100.0,Some(timing)).unwrap());timing[1]=timing[0];assert!(verse_palette_tables(&s,Verse::One,100.0,Some(timing)).is_err());
 let cue=ActiveCue{verse:Verse::One,start:98.85,end:124.04};assert_eq!(verse_palette_when_active(&s,cue,100.0,None).unwrap(),Some(expected));assert_eq!(verse_palette_when_active(&s,cue,124.04,None).unwrap(),None);assert_eq!(verse_palette_when_active(&s,cue,98.84,None).unwrap(),None);
}}
