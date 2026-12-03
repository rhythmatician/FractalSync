//! Original Chorus 2 to Solo 1 log-zoom transition, with editable timing.
use serde::Deserialize;

#[derive(Clone,Copy,Debug,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chorus2SoloZoom {
    pub start_seconds:f64,
    pub end_seconds:f64,
    pub reference_start_seconds:f64,
    pub reference_end_seconds:f64,
    #[serde(default="default_peak")] pub peak_zoom:f64,
    #[serde(default="default_solo")] pub solo_zoom:f64,
    #[serde(default="default_peak")] pub reference_peak_zoom:f64,
    #[serde(default="default_solo")] pub reference_solo_zoom:f64,
    #[serde(default="default_post_start")] pub post2_start_seconds:f64,
    #[serde(default="default_post_end")] pub post2_end_seconds:f64,
    #[serde(default="default_post_start")] pub reference_post2_start_seconds:f64,
    #[serde(default="default_post_end")] pub reference_post2_end_seconds:f64,
}

fn default_peak()->f64 {20.0}
fn default_solo()->f64 {3.4}
fn default_post_start()->f64 {271.71}
fn default_post_end()->f64 {272.41}
#[derive(Debug,Deserialize)]
pub struct Source {pub reference_sha256:String,pub camera_source_sha256:String,pub bands_sha256:String,pub fps:f64,pub first_frame:usize,pub end_frame_exclusive:usize,pub kick_attack:Vec<f64>}
fn ease(x:f64)->f64 {let x=x.clamp(0.0,1.0);x.powi(4)*(35.0+x*(-84.0+x*(70.0-20.0*x)))}
fn smooth(x:f64)->f64 {let x=x.clamp(0.0,1.0);x*x*x*(10.0+x*(-15.0+6.0*x))}
fn log_zoom(time:f64,start:f64,end:f64)->f64 {20.0_f64.ln()+(3.4_f64/20.0).ln()*ease((time-start)/(end-start))}
fn source_zoom(time:f64,attack:f64,c:Chorus2SoloZoom)->f64 {
    if time<c.start_seconds.min(246.98) {
        let age=time-231.02;let bar=9.0*0.705881/2.0;
        let entrance=(1.0+0.19*(1.0-smooth(age/0.36))).powf(smooth(age/0.7));
        let kick=1.0+0.24*attack*(1.0-smooth((age-bar)/0.35));
        let push=smooth(age/bar)*smooth((247.93-time)/0.85);
        return 1.35*entrance*kick*(c.peak_zoom/1.35).powf(push)
    }
    if time<c.start_seconds {return c.peak_zoom}
    if time<c.end_seconds {return c.peak_zoom*(c.solo_zoom/c.peak_zoom).powf(ease((time-c.start_seconds)/(c.end_seconds-c.start_seconds)))}
    if time<c.post2_start_seconds {return c.solo_zoom}
 if time>=c.post2_end_seconds {return 1.35}
    c.solo_zoom*(1.35/c.solo_zoom).powf(smooth((time-c.post2_start_seconds)/(c.post2_end_seconds-c.post2_start_seconds)))
}

/// Timing may move within the score's verified neighboring plateaus. Camera
/// center/rotation are unchanged; the caller binds the score and checks for
/// conflicting zoom replacements. This is not an offline-clip edit.
pub fn apply_chorus2_solo_zoom(frames:&mut [[f64;10]],fps:f64,control:Chorus2SoloZoom)->Result<(), &'static str>{
    apply_chorus2_solo_zoom_full(frames,fps,control,None)
}
/// Source metadata is checked here; caller must also hash-check actual input
/// bytes and guard unrelated zoom/rotation replacements before composition.
pub fn apply_chorus2_solo_zoom_full(frames:&mut [[f64;10]],fps:f64,control:Chorus2SoloZoom,source:Option<&Source>)->Result<(), &'static str>{
    if fps!=60.0 || frames.len()!=33856 || control.reference_start_seconds!=246.98 || control.reference_end_seconds!=249.38 || control.reference_peak_zoom!=20.0 || control.reference_solo_zoom!=3.4 || control.reference_post2_start_seconds!=271.71 || control.reference_post2_end_seconds!=272.41 || !control.start_seconds.is_finite() || !control.end_seconds.is_finite() || control.start_seconds<234.55 || control.end_seconds>271.71 || control.start_seconds>=control.end_seconds || !control.post2_start_seconds.is_finite() || !control.post2_end_seconds.is_finite() || control.post2_start_seconds<249.38 || control.post2_start_seconds<control.end_seconds || control.post2_end_seconds>289.0 || control.post2_start_seconds>=control.post2_end_seconds || !control.peak_zoom.is_finite() || !control.solo_zoom.is_finite() || control.peak_zoom<=0.0 || control.solo_zoom<=0.0 {return Err("Invalid Chorus 2 to Post 2 transition controls")}
    let endpoints_changed=control.peak_zoom!=20.0 || control.solo_zoom!=3.4;
    let post_changed=control.post2_start_seconds!=271.71 || control.post2_end_seconds!=272.41;
    if control.start_seconds==246.98 && control.end_seconds==249.38 && !endpoints_changed && !post_changed {return Ok(())}
    if endpoints_changed || post_changed {
 let source=source.ok_or("Chorus 2 full-chain editing requires bound kick source")?;
        if source.reference_sha256!="adffe194b82d462c536c2dc88b2cb5f1e7c1b3d413265abfdeee2b4687108565" || source.camera_source_sha256!="26150ddd94ec1d8b0f4c33fef91aed769345e256fcba16f44a241413b0fd40c0" || source.bands_sha256!="7a5b3a9c8fd6bbb297d824ef3782f237aa195b028fbd15c02b6f4da80e204884" || source.fps!=fps || source.first_frame!=13862 || source.end_frame_exclusive!=14819 || source.kick_attack.len()!=957 || source.kick_attack.iter().any(|v|!v.is_finite()){return Err("Invalid Chorus 2 kick source")}
        let reference=Chorus2SoloZoom{start_seconds:246.98,end_seconds:249.38,reference_start_seconds:246.98,reference_end_seconds:249.38,peak_zoom:20.0,solo_zoom:3.4,reference_peak_zoom:20.0,reference_solo_zoom:3.4,post2_start_seconds:271.71,post2_end_seconds:272.41,reference_post2_start_seconds:271.71,reference_post2_end_seconds:272.41};
        let first=13862;let end=17340;
        let values:Vec<_>=(first..end).map(|i|{let t=i as f64/fps;let attack=if i<source.end_frame_exclusive {source.kick_attack[i-source.first_frame]} else {0.0};let a=source_zoom(t,attack,control);let b=source_zoom(t,attack,reference);let ratio=a/b;if ratio==1.0 {frames[i][4]} else {frames[i][4]*ratio}}).collect();
        for (j,zoom) in values.iter().enumerate(){let i=first+j;if !zoom.is_finite()||*zoom<=0.0{return Err("Invalid Chorus 2 transition zoom")}if (frames[i][9]-frames[i-1][9]).abs()>1e-9 && *zoom<2.5{return Err("Chorus 2 transition rotates below 2.5x")}}
        for (frame,value) in frames[first..end].iter_mut().zip(values){frame[4]=value}return Ok(())
    }
    let first=14073;let end=16303;
    let values:Vec<_>=(first..end).map(|i|{let t=i as f64/fps;let delta=log_zoom(t,control.start_seconds,control.end_seconds)-log_zoom(t,246.98,249.38);if delta==0.0 {frames[i][4]} else {frames[i][4]*delta.exp()}}).collect();
    for (j,zoom) in values.iter().enumerate(){
        let i=first+j;
        if !zoom.is_finite()||*zoom<=0.0 {return Err("Invalid Chorus 2 transition zoom")}
        let turning=(frames[i][9]-frames[i-1][9]).abs()>1e-9;
        if turning && *zoom<2.5 {return Err("Chorus 2 transition rotates below 2.5x")}
    }
    for (frame,value) in frames[first..end].iter_mut().zip(values){frame[4]=value} Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    use serde_json::Value;
    #[test] fn source_plateaus_and_transition_match_and_edits_are_atomic(){
        let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();
        let raw=score["frames"].as_array().unwrap();let original:Vec<[f64;10]>=raw.iter().map(|row|std::array::from_fn(|j|row[j].as_f64().unwrap())).collect();
        for i in 14073..16303 {let expected=log_zoom(i as f64/60.0,246.98,249.38).exp();assert!((expected-original[i][4]).abs()<1e-11,"frame {i}")}
        let mut control=Chorus2SoloZoom{start_seconds:246.98,end_seconds:249.38,reference_start_seconds:246.98,reference_end_seconds:249.38,peak_zoom:20.0,solo_zoom:3.4,reference_peak_zoom:20.0,reference_solo_zoom:3.4,post2_start_seconds:271.71,post2_end_seconds:272.41,reference_post2_start_seconds:271.71,reference_post2_end_seconds:272.41};let mut frames=original.clone();apply_chorus2_solo_zoom(&mut frames,60.0,control).unwrap();assert_eq!(frames,original);
        control.start_seconds=245.0;control.end_seconds=250.0;apply_chorus2_solo_zoom(&mut frames,60.0,control).unwrap();assert_ne!(frames[246*60][4],original[246*60][4]);assert_eq!(frames[14072],original[14072]);assert_eq!(frames[16303],original[16303]);assert_eq!(frames[248*60][0..4],original[248*60][0..4]);assert_eq!(frames[248*60][5..],original[248*60][5..]);
        let saved=frames.clone();control.start_seconds=234.0;assert!(apply_chorus2_solo_zoom(&mut frames,60.0,control).is_err());assert_eq!(frames,saved);
    }
    #[test] fn rejects_changed_zoom_below_rotation_floor(){
        let mut frames=vec![[1.0;10];33856];for (i,f) in frames.iter_mut().enumerate(){f[4]=1.0;f[9]=i as f64*0.01}
        let saved=frames.clone();let c=Chorus2SoloZoom{start_seconds:245.0,end_seconds:250.0,reference_start_seconds:246.98,reference_end_seconds:249.38,peak_zoom:20.0,solo_zoom:3.4,reference_peak_zoom:20.0,reference_solo_zoom:3.4,post2_start_seconds:271.71,post2_end_seconds:272.41,reference_post2_start_seconds:271.71,reference_post2_end_seconds:272.41};assert!(apply_chorus2_solo_zoom(&mut frames,60.0,c).is_err());assert_eq!(frames,saved);
    }
    #[test] fn endpoint_values_replay_full_source_and_require_bound_kick() {
        let source:Source=serde_json::from_str(include_str!("../../docs/research/lateralus/chorus2-zoom-inputs.json")).unwrap();
        let score:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/choreography-snapshot.json")).unwrap();let raw=score["frames"].as_array().unwrap();let original:Vec<[f64;10]>=raw.iter().map(|row|std::array::from_fn(|j|row[j].as_f64().unwrap())).collect();
        let reference=Chorus2SoloZoom{start_seconds:246.98,end_seconds:249.38,reference_start_seconds:246.98,reference_end_seconds:249.38,peak_zoom:20.0,solo_zoom:3.4,reference_peak_zoom:20.0,reference_solo_zoom:3.4,post2_start_seconds:271.71,post2_end_seconds:272.41,reference_post2_start_seconds:271.71,reference_post2_end_seconds:272.41};
 for i in 13862..17340 {let attack=if i<14819 {source.kick_attack[i-13862]} else {0.0};assert!((source_zoom(i as f64/60.0,attack,reference)-original[i][4]).abs()<1e-11,"frame {i}")}
        let mut edited=reference;edited.peak_zoom=18.0;edited.solo_zoom=4.0;edited.start_seconds=245.0;edited.end_seconds=250.0;let mut frames=original.clone();
        assert!(apply_chorus2_solo_zoom(&mut frames,60.0,edited).is_err());assert_eq!(frames,original);
        apply_chorus2_solo_zoom_full(&mut frames,60.0,edited,Some(&source)).unwrap();assert!((frames[240*60][4]-18.0).abs()<1e-10);assert!((frames[260*60][4]-4.0).abs()<1e-10);assert_eq!(frames[13861],original[13861]);assert_eq!(frames[16345],original[16345]);assert_eq!(frames[240*60][0..4],original[240*60][0..4]);assert_eq!(frames[240*60][5..],original[240*60][5..]);
        let old_json=r#"{"start_seconds":246.98,"end_seconds":249.38,"reference_start_seconds":246.98,"reference_end_seconds":249.38}"#;let old:Chorus2SoloZoom=serde_json::from_str(old_json).unwrap();assert_eq!(old.peak_zoom,20.0);assert_eq!(old.solo_zoom,3.4);
        assert_eq!(old.post2_start_seconds,271.71);assert_eq!(old.post2_end_seconds,272.41);
        edited.post2_start_seconds=272.5;edited.post2_end_seconds=273.2;let mut both=original.clone();apply_chorus2_solo_zoom_full(&mut both,60.0,edited,Some(&source)).unwrap();assert!((both[272*60+18][4]-4.0).abs()<1e-10);assert!((both[274*60][4]-1.35).abs()<1e-10);assert_eq!(both[17340],original[17340]);
 let mut post_only=reference;post_only.post2_start_seconds=272.5;post_only.post2_end_seconds=273.2;let mut post_frames=original.clone();assert!(apply_chorus2_solo_zoom(&mut post_frames,60.0,post_only).is_err());assert_eq!(post_frames,original);apply_chorus2_solo_zoom_full(&mut post_frames,60.0,post_only,Some(&source)).unwrap();assert!((post_frames[272*60+18][4]-3.4).abs()<1e-10);assert_eq!(post_frames[274*60],original[274*60]);
        let saved=both.clone();edited.post2_start_seconds=249.0;assert!(apply_chorus2_solo_zoom_full(&mut both,60.0,edited,Some(&source)).is_err());assert_eq!(both,saved);
    }
}
