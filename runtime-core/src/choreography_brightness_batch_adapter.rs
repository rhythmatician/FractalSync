//! First source-backed batch adapter. Its runtime gate reruns both the neutral
//! and an independently implemented legacy edited-gain comparison.
use sha2::{Digest,Sha256};
use crate::choreography::{Interpolation,Keyframe};
use crate::choreography_chorus2_brightness::{apply_chorus2_brightness_high,Source};
use crate::choreography_chorus2_brightness_routing::Chorus2BrightnessFixture;
use crate::choreography_finale_brightness::Gain;
use crate::choreography_routing::Authored;
use crate::choreography_routing_batch::{Adapter,Evidence,VerifiedProvider};

pub struct Chorus2HighAdapter<'a>{pub score:&'a [u8],pub drive:&'a [u8],pub chorus:&'a [u8],pub solo:&'a [u8]}
fn hash(bytes:&[u8])->String{format!("{:x}",Sha256::digest(bytes))}
impl Adapter for Chorus2HighAdapter<'_>{
 fn id(&self)->&str{"chorus2_high_brightness"}
 fn verify(&self)->Result<VerifiedProvider,String>{
  let fixture=Chorus2BrightnessFixture::from_pinned_bytes(self.score,self.drive,self.chorus,self.solo)?;
  let source:Source=serde_json::from_slice(self.drive).map_err(|e|e.to_string())?;
  let score:serde_json::Value=serde_json::from_slice(self.score).map_err(|e|e.to_string())?;
  let mut frames:Vec<[f64;10]>=serde_json::from_value(score.get("frames").cloned().ok_or("missing score frames")?).map_err(|e|e.to_string())?;
  let original=frames.clone();let gain=Gain{gain:0.09,reference_gain:0.18,interpolation:Interpolation::Linear,keyframes:Vec::<Keyframe>::new()};
  apply_chorus2_brightness_high(&mut frames,60.0,&gain,&source,&source.reference_sha256,&source.bands_sha256)?;
  let mut edited=fixture.document.clone();edited.routes.iter_mut().find(|r|r.id=="color.brightness.high").ok_or("missing high route")?.depth.authored=Authored::Constant{value:0.09};
  let mut max=0.0_f64;let mut exact=true;for i in 13862..14918 {let (neutral,_)=fixture.evaluate_frame(i,&fixture.document)?;let (v,_)=fixture.evaluate_frame(i,&edited)?;exact&=neutral.to_bits()==original[i][7].to_bits();max=max.max((v-frames[i][7]).abs());}
  Ok(VerifiedProvider{document:fixture.document,evidence:Evidence{score_sha256:hash(self.score),source_sha256:vec![hash(self.drive),hash(self.chorus),hash(self.solo)],fps:60,first_frame:13862,end_frame_exclusive:14918,frames_verified:1056,neutral_bit_exact:exact,edited_max_abs_error:max}})
 }
}
