//! Source-bound continuation of the typed Pre2 zoom provider through Post2.
use std::collections::BTreeMap;
use serde::Deserialize;
use crate::choreography_expression::{Case, Expression as E};
use crate::choreography_pre2_routing_fixture::{PinnedProjection, Pre2Fixture};
use crate::choreography_routing::{self as routing, ActiveInterval, AnalyticBinding, Authored, Bounds, Document, SignalSample};

#[derive(Deserialize)] struct Score { frames: Vec<[f64; 10]> }
pub struct Chorus2Fixture { pub document: Document, pre: Pre2Fixture, score: Score }
fn c(value:f64)->E { E::Constant{value} }
fn time()->E { E::Time }
fn add(left:E,right:E)->E { E::Add{left:Box::new(left),right:Box::new(right)} }
fn sub(left:E,right:E)->E { E::Subtract{left:Box::new(left),right:Box::new(right)} }
fn mul(left:E,right:E)->E { E::Multiply{left:Box::new(left),right:Box::new(right)} }
fn div(left:E,right:E)->E { E::Divide{left:Box::new(left),right:Box::new(right)} }
fn pow(left:E,right:E)->E { E::Power{left:Box::new(left),right:Box::new(right)} }
fn smooth(input:E)->E { E::Quintic{input:Box::new(input)} }
fn ease(input:E)->E { E::Septic{input:Box::new(input)} }
fn age()->E { sub(time(),c(231.02)) }
fn interval(start_seconds:f64,end_seconds:f64,value:E)->Case { Case{start_seconds,end_seconds,value} }
#[derive(Clone,Copy,Debug)]
struct BaselineControls { start:f64, end:f64, peak:f64, solo:f64, post_start:f64, post_end:f64 }
impl Default for BaselineControls { fn default()->Self { Self{start:246.98,end:249.38,peak:20.0,solo:3.4,post_start:271.71,post_end:272.41} } }
fn baseline_for(control:BaselineControls)->E {
    let bar=9.0*0.705881/2.0;
    let entrance=pow(add(c(1.0),mul(c(0.19),sub(c(1.0),smooth(div(age(),c(0.36)))))),smooth(div(age(),c(0.7))));
    let push=mul(smooth(div(age(),c(bar))),smooth(div(sub(c(247.93),time()),c(0.85))));
    let opening=mul(mul(c(1.35),entrance),pow(c(control.peak/1.35),push));
    let handoff=mul(c(control.peak),pow(c(control.solo/control.peak),ease(div(sub(time(),c(control.start)),c(control.end-control.start)))));
    let fade=mul(c(control.solo),pow(c(1.35/control.solo),smooth(div(sub(time(),c(control.post_start)),c(control.post_end-control.post_start)))));
    let first_end=control.start.min(246.98);
    let mut cases=vec![interval(231.02,first_end,opening)];
    if first_end<control.start {cases.push(interval(first_end,control.start,c(control.peak)));}
    cases.push(interval(control.start,control.end,handoff));
    if control.end<control.post_start {cases.push(interval(control.end,control.post_start,c(control.solo)));}
    cases.push(interval(control.post_start,control.post_end,fade));
    E::Piecewise{cases,otherwise:Box::new(c(1.35))}
}
fn baseline()->E { baseline_for(BaselineControls::default()) }
fn binding(id:&str)->E { E::Binding{id:format!("camera.zoom.chorus2.{id}")} }
fn if_less(left:E,right:E,then_value:E,otherwise:E)->E {E::IfLess{left:Box::new(left),right:Box::new(right),then_value:Box::new(then_value),otherwise:Box::new(otherwise)}}
fn bound_baseline()->Authored {
    let bar=9.0*0.705881/2.0;
    let entrance=pow(add(c(1.0),mul(c(0.19),sub(c(1.0),smooth(div(age(),c(0.36)))))),smooth(div(age(),c(0.7))));
    let push=mul(smooth(div(age(),c(bar))),smooth(div(sub(c(247.93),time()),c(0.85))));
    let opening=mul(mul(c(1.35),entrance),pow(div(binding("peak"),c(1.35)),push));
    let handoff=mul(binding("peak"),pow(div(binding("solo"),binding("peak")),ease(div(sub(time(),binding("start")),sub(binding("end"),binding("start"))))));
    let fade=mul(binding("solo"),pow(div(c(1.35),binding("solo")),smooth(div(sub(time(),binding("post_start")),sub(binding("post_end"),binding("post_start"))))));
    let later=if_less(time(),binding("post_end"),fade,c(1.35));
    let later=if_less(time(),binding("post_start"),binding("solo"),later);
    let later=if_less(time(),binding("end"),handoff,later);
    let before=if_less(time(),c(246.98),opening,binding("peak"));
    let later=if_less(time(),binding("start"),before,later);
    let expression=if_less(time(),c(231.02),c(1.35),later);
    let item=|id:&str,label:&str,value:f64,min:f64,max:f64|AnalyticBinding{id:format!("camera.zoom.chorus2.{id}"),label:label.into(),bounds:Bounds{min,max},value};
    Authored::BoundAnalytic{expression,bindings:vec![item("start","Handoff start",246.98,234.55,271.71),item("end","Handoff end",249.38,234.55,271.71),item("peak","Chorus peak zoom",20.0,0.001,100000.0),item("solo","Solo zoom",3.4,0.001,100000.0),item("post_start","Post 2 fade start",271.71,249.38,289.0),item("post_end","Post 2 fade end",272.41,249.38,289.0)]}
}
impl Chorus2Fixture {
    pub fn from_pinned_bytes(score:&[u8],pre:&[u8],chorus:&[u8])->Result<Self,String>{
        let pre=Pre2Fixture::from_pinned_bytes(score,pre,chorus)?;
        let score:Score=serde_json::from_slice(score).map_err(|e|e.to_string())?;
        let mut document=pre.document.clone();
        document.parameters[0].authored=Authored::Analytic{expression:baseline()};
        let scope=document.evidence_scope.as_mut().ok_or("missing evidence scope")?;
        scope.parameters[0].end_frame_exclusive=17340;
        for route in &mut document.routes {
            let end=match route.id.as_str(){"camera.zoom.guitar"=>13862,"camera.zoom.kick"=>14073,_=>return Err("unexpected reference route".into())};
            route.active_intervals=Some(vec![ActiveInterval{start_seconds:12213.0/60.0,end_seconds:end as f64/60.0}]);
        }
        document.validate()?;
        Ok(Self{document,pre,score})
    }
    /// Explicitly migrate an authenticated Pre2 document. No input document
    /// is mutated; route identity, order, topology, depth and bypass survive.
    /// Newly available source coverage bounds each route's activation.
    pub fn migrate_pre2_document(&self, old:&Document)->Result<Document,String>{
        self.pre.validate_pinned_document(old)?;
        let mut migrated=old.clone();
        migrated.evidence_scope=self.document.evidence_scope.clone();
        migrated.parameters=self.document.parameters.clone();
        for route in &mut migrated.routes {
            let range=self.document.evidence_scope.as_ref().ok_or("missing evidence scope")?.sources.iter().find(|s|s.id==route.source_id).ok_or("unknown migration source")?;
            let start=range.first_frame as f64/60.0;
            let end=range.end_frame_exclusive as f64/60.0;
            route.active_intervals=Some(match route.active_intervals.take(){
                None=>vec![ActiveInterval{start_seconds:start,end_seconds:end}],
                Some(intervals)=>intervals.into_iter().filter_map(|i|{let a=i.start_seconds.max(start);let b=i.end_seconds.min(end);(a<b).then_some(ActiveInterval{start_seconds:a,end_seconds:b})}).collect(),
            });
        }
        self.validate_pinned_document(&migrated)?;
        Ok(migrated)
    }
    /// Explicitly expose stable source control bindings on an authenticated
    /// expanded graph. Existing source graphs are never replaced implicitly.
    pub fn upgrade_baseline_bindings(&self,old:&Document)->Result<Document,String>{
        self.validate_pinned_document(old)?;
        if old.parameters[0].authored!=self.document.parameters[0].authored{return Err("baseline already upgraded".into())}
        let mut upgraded=old.clone();upgraded.parameters[0].authored=bound_baseline();
        self.validate_pinned_document(&upgraded)?;Ok(upgraded)
    }
    /// Import all six coupled legacy zoom controls without replacing existing
    /// baseline edits or any unrelated routes. The old graph is untouched.
    pub fn import_legacy_handoff(&self,old:&Document,control:&crate::choreography_chorus2_solo_zoom::Chorus2SoloZoom)->Result<Document,String>{
        self.validate_pinned_document(old)?;
        if control.reference_start_seconds!=246.98||control.reference_end_seconds!=249.38||control.reference_peak_zoom!=20.0||control.reference_solo_zoom!=3.4||control.reference_post2_start_seconds!=271.71||control.reference_post2_end_seconds!=272.41{return Err("invalid legacy zoom source references".into())}
        let mut result=if old.parameters[0].authored==self.document.parameters[0].authored{self.upgrade_baseline_bindings(old)?}else if old.parameters[0].authored==bound_baseline(){old.clone()}else{return Err("zoom baseline already has edits".into())};
        let Authored::BoundAnalytic{bindings,..}=&mut result.parameters[0].authored else{return Err("missing source bindings".into())};
        for binding in bindings{binding.value=match binding.id.rsplit('.').next(){Some("start")=>control.start_seconds,Some("end")=>control.end_seconds,Some("peak")=>control.peak_zoom,Some("solo")=>control.solo_zoom,Some("post_start")=>control.post2_start_seconds,Some("post_end")=>control.post2_end_seconds,_=>return Err("unknown source binding".into())};}
        self.validate_pinned_document(&result)?;Ok(result)
    }
    /// Explicitly expose the original finite nonnegative source-gain range.
    /// Final physical zoom and renderer constraints still apply.
    pub fn upgrade_route_depth_range(&self,old:&Document)->Result<Document,String>{
        self.validate_pinned_document(old)?;
        if old.routes.iter().all(|r|r.depth.bounds.max==f64::MAX){return Err("route depth range already upgraded".into())}
        let mut upgraded=old.clone();for route in &mut upgraded.routes {route.depth.bounds.max=f64::MAX;}
        self.validate_pinned_document(&upgraded)?;Ok(upgraded)
    }
    /// Explicitly import legacy source gains into their existing typed routes.
    /// A non-reference target is rejected instead of overwriting user edits.
    pub fn import_legacy_gains(&self,old:&Document,guitar:Option<&crate::choreography_pre2_guitar_zoom::GuitarZoom>,kick:Option<&crate::choreography_chorus2_kick_zoom::KickZoom>)->Result<Document,String>{
        use crate::choreography::{Interpolation as L,Keyframe};
        use crate::choreography_routing::{Interpolation as I,Key};
        fn authored(id:&str,gain:f64,mode:L,keys:&[Keyframe])->Result<Authored,String>{
            if !gain.is_finite()||gain<0.0||keys.iter().any(|k|!k.value.is_finite()||k.value<0.0){return Err("legacy gain must be finite and nonnegative".into())}
            crate::choreography_gain_curve::validate(keys).map_err(str::to_string)?;
            let interpolation=match mode{L::Linear=>I::Linear,L::Quintic=>I::Quintic,L::Smooth=>I::Septic};
            Ok(Authored::Envelope{interpolation,keys:keys.iter().enumerate().map(|(i,k)|Key{id:format!("{id}.imported.{i}"),time:k.time,value:k.value}).collect(),fallback:Some(gain)})
        }
        self.validate_pinned_document(old)?;
        if guitar.is_none()&&kick.is_none(){return Err("no legacy source gains supplied".into())}
        let mut result=old.clone();
        let mut apply=|id:&str,reference:f64,gain:f64,mode:L,keys:&[Keyframe]|->Result<(),String>{
            let expected=self.document.routes.iter().find(|r|r.id==id).ok_or("missing reference route")?;
            let route=result.routes.iter_mut().find(|r|r.id==id).ok_or("missing target route")?;
            if route.source_id!=expected.source_id||route.parameter_id!=expected.parameter_id||route.bypassed||route.active_intervals!=expected.active_intervals||route.depth.authored!=(Authored::Constant{value:reference}){return Err("target route has existing edits".into())}
            route.depth.bounds.max=f64::MAX;route.depth.authored=authored(id,gain,mode,keys)?;Ok(())
        };
        if let Some(g)=guitar {if g.reference_gain!=0.21{return Err("invalid guitar reference gain".into())}apply("camera.zoom.guitar",0.21,g.gain,g.interpolation,&g.keyframes)?;}
        if let Some(k)=kick {if k.reference_gain!=0.24{return Err("invalid kick reference gain".into())}apply("camera.zoom.kick",0.24,k.gain,k.interpolation,&k.keyframes)?;}
        self.validate_pinned_document(&result)?;Ok(result)
    }
    pub fn is_reference_document(&self,edited:&Document)->Result<bool,String>{
        self.validate_pinned_document(edited)?;
        let mut canonical=edited.clone();
        if canonical.parameters[0].authored==bound_baseline(){canonical.parameters[0].authored=self.document.parameters[0].authored.clone();}
        for route in &mut canonical.routes {
            if route.depth.bounds.max==f64::MAX{route.depth.bounds.max=1.0;}
            if let (Some(reference),Authored::Envelope{keys,fallback:Some(value),..})=(self.document.routes.iter().find(|r|r.id==route.id),&route.depth.authored) {
                if keys.is_empty()&&reference.depth.authored==(Authored::Constant{value:*value}){route.depth.authored=reference.depth.authored.clone();}
            }
        }
        Ok(canonical==self.document)
    }
    /// The authored expression, evidence and source descriptors remain pinned;
    /// route/depth edits are permitted within the existing provider constraints.
    pub fn validate_pinned_document(&self, edited:&Document)->Result<(),String>{
        edited.validate()?;
        if edited.evidence_scope!=self.document.evidence_scope || edited.parameters.len()!=1 || edited.sources.len()!=self.document.sources.len() || edited.sources.iter().any(|s|!self.document.sources.contains(s)){return Err("Chorus2 fixture baseline or source set changed".into())}
        let mut p=edited.parameters[0].clone();
        if p.authored!=self.document.parameters[0].authored {
            let Authored::BoundAnalytic{expression,bindings}=&p.authored else{return Err("unrecognized source baseline".into())};
            let Authored::BoundAnalytic{expression:expected,bindings:template}=bound_baseline() else{unreachable!()};
            if *expression!=expected||bindings.len()!=template.len(){return Err("source baseline expression changed".into())}
            for b in bindings {let original=template.iter().find(|a|a.id==b.id).ok_or("unknown source binding")?;if b.label!=original.label||b.bounds!=original.bounds{return Err("source binding descriptor changed".into())}}
            let value=|id:&str|bindings.iter().find(|b|b.id==format!("camera.zoom.chorus2.{id}")).map(|b|b.value).ok_or("missing source binding");
            let start=value("start")?;let end=value("end")?;let ps=value("post_start")?;let pe=value("post_end")?;
            if start>=end||ps<end||ps>=pe{return Err("invalid coupled zoom timing".into())}
            p.authored=self.document.parameters[0].authored.clone();
        }
        if p!=self.document.parameters[0]{return Err("Chorus2 fixture parameter descriptor changed".into())}
        if edited.routes.iter().any(|r|r.depth.bounds.min<0.0){return Err("route depth bounds must be nonnegative".into())}
        Ok(())
    }
    pub fn evaluate_frame(&self,frame:usize,edited:&Document)->Result<PinnedProjection,String>{
        self.validate_pinned_document(edited)?;
        if !(12213..17340).contains(&frame){return Err("zoom outside fixture coverage".into())}
        let mut signals=BTreeMap::new();
        if let Some(v)=self.pre.guitar_sample(frame){signals.insert("studio.guitar.zoom_response".into(),SignalSample::Valid{value:v});}
        if let Some(v)=self.pre.kick_sample(frame){signals.insert("studio.kick.zoom_response".into(),SignalSample::Valid{value:v});}
        let t=frame as f64/60.0;
        let reference=self.document.evaluate("camera.zoom",t,&signals)?;
        let mut projection=edited.evaluate("camera.zoom",t,&signals)?;
        let bounds=&edited.parameters[0].bounds; let recorded=self.score.frames[frame][4];
        let resolved=routing::resolve_pinned(&reference,&projection,recorded,bounds)?;
        if frame>0&&(self.score.frames[frame][9]-self.score.frames[frame-1][9]).abs()>1e-9&&resolved<2.5&&resolved+1e-12<recorded.min(2.5){return Err("zoom worsens a rotation constraint".into())}
        projection.resolved_physical=Some(resolved);
        Ok(PinnedProjection{recorded_physical:recorded,resolved_physical:resolved,reference,edited:projection})
    }
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn full_source_and_handoff_match_saved_zoom(){
        let score=include_bytes!("../../docs/research/lateralus/choreography-snapshot.json");
        let pre=include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json");
        let chorus=include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json");
        let f=Chorus2Fixture::from_pinned_bytes(score,pre,chorus).unwrap();
        let mut max=0.0_f64;
        for i in 12213..17340 {let p=f.evaluate_frame(i,&f.document).unwrap();max=max.max((p.reference.resolved_physical.unwrap()-p.recorded_physical).abs());assert_eq!(p.resolved_physical.to_bits(),p.recorded_physical.to_bits());}
        assert!(max<2e-12,"source error {max}");
        let before=f.evaluate_frame(13861,&f.document).unwrap();let after=f.evaluate_frame(13862,&f.document).unwrap();
        assert_eq!(before.edited.routes[0].route_status,routing::RouteStatus::Active);assert_eq!(after.edited.routes[0].route_status,routing::RouteStatus::Inactive);
        assert_eq!(after.edited.routes[1].route_id,"camera.zoom.kick");assert_eq!(after.edited.routes[1].route_status,routing::RouteStatus::Active);
        assert_eq!(f.evaluate_frame(14073,&f.document).unwrap().edited.routes[1].route_status,routing::RouteStatus::Inactive);
        assert!(f.evaluate_frame(17340,&f.document).is_err());
        let mut edited=f.document.clone(); edited.routes[1].depth.authored=Authored::Constant{value:0.48};
        for i in 12213..14073 {let p=f.evaluate_frame(i,&edited).unwrap();let response=f.pre.kick_sample(i).unwrap();let expected=p.recorded_physical*(1.0+0.48*response)/(1.0+0.24*response);assert!((p.resolved_physical-expected).abs()<2e-12,"kick edit frame {i}");}
        assert_eq!(f.evaluate_frame(14073,&edited).unwrap().resolved_physical.to_bits(),f.score.frames[14073][4].to_bits());
        let mut spoof=edited.clone();spoof.parameters[0].authored=Authored::Constant{value:1.35};assert!(f.validate_pinned_document(&spoof).is_err());
    }
    #[test] fn explicit_migration_preserves_authored_routes_and_pre2_outputs(){
        let score=include_bytes!("../../docs/research/lateralus/choreography-snapshot.json");
        let pre=include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json");
        let chorus=include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json");
        let f=Chorus2Fixture::from_pinned_bytes(score,pre,chorus).unwrap();
        let mut old=f.pre.document.clone();
        old.routes[0].depth.authored=Authored::Constant{value:0.1};
        old.routes[1].bypassed=true;
        let mut extra=old.routes[0].clone();extra.id="camera.zoom.extra".into();extra.depth.parameter_id="camera.zoom.extra.depth".into();extra.depth.authored=Authored::Constant{value:0.0};old.routes.push(extra);old.routes.reverse();
        let original=old.clone();let migrated=f.migrate_pre2_document(&old).unwrap();assert_eq!(old,original);
        for (a,b) in old.routes.iter().zip(&migrated.routes){assert_eq!(a.id,b.id);assert_eq!(a.source_id,b.source_id);assert_eq!(a.depth,b.depth);assert_eq!(a.bypassed,b.bypassed);}
        for i in 12213..13862 {let a=f.pre.evaluate_frame(i,&old).unwrap();let b=f.evaluate_frame(i,&migrated).unwrap();assert!((a.resolved_physical-b.resolved_physical).abs()<2e-12,"frame {i}");}
        let mut tampered=old.clone();tampered.sources[0].provenance=routing::Provenance::Live;assert!(f.migrate_pre2_document(&tampered).is_err());
        let mut tampered=old.clone();tampered.evidence_scope.as_mut().unwrap().parameters[0].end_frame_exclusive=17340;assert!(f.migrate_pre2_document(&tampered).is_err());
        let mut tampered=old.clone();tampered.routes[0].source_id="unknown".into();assert!(f.migrate_pre2_document(&tampered).is_err());
        let mut tampered=old.clone();tampered.version=999;assert!(f.migrate_pre2_document(&tampered).is_err());
        let decoded:Document=serde_json::from_slice(&serde_json::to_vec(&old).unwrap()).unwrap();assert_eq!(f.migrate_pre2_document(&decoded).unwrap(),migrated);
        assert!(serde_json::from_str::<Document>("{\"version\":1,\"unknown\":true}").is_err());
        let mut bounded=old.clone();bounded.routes[0].active_intervals=Some(vec![ActiveInterval{start_seconds:230.0,end_seconds:232.0}]);let migrated=f.migrate_pre2_document(&bounded).unwrap();assert_eq!(migrated.routes[0].active_intervals.as_ref().unwrap()[0].start_seconds,230.0);
    }
    #[test] fn original_parameterized_baseline_replays_joint_legacy_controls(){
        use crate::choreography_chorus2_solo_zoom::{apply_chorus2_solo_zoom_full,Chorus2SoloZoom,Source};
        let score=include_bytes!("../../docs/research/lateralus/choreography-snapshot.json");
        let pre=include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json");
        let chorus=include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json");
        let f=Chorus2Fixture::from_pinned_bytes(score,pre,chorus).unwrap();let source:Source=serde_json::from_slice(chorus).unwrap();
        let controls=BaselineControls{start:245.0,end:250.0,peak:18.0,solo:4.0,post_start:272.5,post_end:273.2};
        let legacy=Chorus2SoloZoom{start_seconds:controls.start,end_seconds:controls.end,reference_start_seconds:246.98,reference_end_seconds:249.38,peak_zoom:controls.peak,solo_zoom:controls.solo,reference_peak_zoom:20.0,reference_solo_zoom:3.4,post2_start_seconds:controls.post_start,post2_end_seconds:controls.post_end,reference_post2_start_seconds:271.71,reference_post2_end_seconds:272.41};
        let mut frames=f.score.frames.clone();apply_chorus2_solo_zoom_full(&mut frames,60.0,legacy,Some(&source)).unwrap();
        let original=baseline();let edited=baseline_for(controls);let mut max=0.0_f64;
        for i in 13862..17340 {let t=i as f64/60.0;let ratio=edited.evaluate(t).unwrap()/original.evaluate(t).unwrap();let result=if ratio==1.0{f.score.frames[i][4]}else{f.score.frames[i][4]*ratio};max=max.max((result-frames[i][4]).abs());}
        assert!(max<2e-12,"joint source controls error {max}");
    }
    #[test] fn upgraded_bound_source_is_exact_and_joint_controls_replay(){
        use crate::choreography_chorus2_solo_zoom::{apply_chorus2_solo_zoom_full,Chorus2SoloZoom,Source};
        let score=include_bytes!("../../docs/research/lateralus/choreography-snapshot.json");let pre=include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json");let chorus=include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json");
        let f=Chorus2Fixture::from_pinned_bytes(score,pre,chorus).unwrap();let source:Source=serde_json::from_slice(chorus).unwrap();
        let upgraded=f.upgrade_baseline_bindings(&f.document).unwrap();assert!(f.upgrade_baseline_bindings(&upgraded).is_err());
        let restored:Document=serde_json::from_str(&serde_json::to_string(&upgraded).unwrap()).unwrap();assert_eq!(restored,upgraded);
        for i in 12213..17340{let p=f.evaluate_frame(i,&upgraded).unwrap();assert_eq!(p.recorded_physical.to_bits(),p.resolved_physical.to_bits(),"neutral frame {i}");}
        let mut edit=upgraded.clone();let Authored::BoundAnalytic{bindings,..}=&mut edit.parameters[0].authored else{panic!("expected bindings")};
        for b in bindings {b.value=match b.id.rsplit('.').next().unwrap(){"start"=>245.0,"end"=>250.0,"peak"=>18.0,"solo"=>4.0,"post_start"=>272.5,"post_end"=>273.2,_=>panic!("unknown binding")};}
        let control=Chorus2SoloZoom{start_seconds:245.0,end_seconds:250.0,reference_start_seconds:246.98,reference_end_seconds:249.38,peak_zoom:18.0,solo_zoom:4.0,reference_peak_zoom:20.0,reference_solo_zoom:3.4,post2_start_seconds:272.5,post2_end_seconds:273.2,reference_post2_start_seconds:271.71,reference_post2_end_seconds:272.41};
        let imported=f.import_legacy_handoff(&f.document,&control).unwrap();assert_eq!(imported,edit);assert_eq!(f.document.parameters[0].authored,Authored::Analytic{expression:baseline()});
        let mut legacy=f.score.frames.clone();apply_chorus2_solo_zoom_full(&mut legacy,60.0,control,Some(&source)).unwrap();
        for i in 12213..17340 {let p=f.evaluate_frame(i,&edit).unwrap();assert!((p.resolved_physical-legacy[i][4]).abs()<2e-12,"edited frame {i}");}
        let mut bad=upgraded.clone();let Authored::BoundAnalytic{bindings,..}=&mut bad.parameters[0].authored else{unreachable!()};bindings.iter_mut().find(|b|b.id.ends_with(".start")).unwrap().value=260.0;assert!(f.validate_pinned_document(&bad).is_err());
        let mut bad=upgraded.clone();let Authored::BoundAnalytic{expression,..}=&mut bad.parameters[0].authored else{unreachable!()};*expression=c(1.35);assert!(f.validate_pinned_document(&bad).is_err());
        assert!(f.import_legacy_handoff(&edit,&control).is_err());let mut wrong=control;wrong.reference_peak_zoom=19.0;assert!(f.import_legacy_handoff(&upgraded,&wrong).is_err());
        let mut with_kick=f.document.clone();with_kick.routes[1].depth.authored=Authored::Constant{value:0.48};let merged=f.import_legacy_handoff(&with_kick,&control).unwrap();assert_eq!(merged.routes,with_kick.routes);assert_eq!(merged.evidence_scope,with_kick.evidence_scope);
    }
    #[test] fn upgraded_depth_envelopes_match_legacy_through_kick_tail(){
        use crate::choreography::{Interpolation as LegacyInterpolation,Keyframe};
        use crate::choreography_chorus2_kick_zoom::{apply_chorus2_kick_zoom,KickZoom,PreSource};
        use crate::choreography_chorus2_solo_zoom::Source;
        use crate::choreography_routing::{Interpolation,Key};
        let score=include_bytes!("../../docs/research/lateralus/choreography-snapshot.json");let pre=include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json");let chorus=include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json");
        let f=Chorus2Fixture::from_pinned_bytes(score,pre,chorus).unwrap();let p:PreSource=serde_json::from_slice(pre).unwrap();let c:Source=serde_json::from_slice(chorus).unwrap();
        let upgraded=f.upgrade_route_depth_range(&f.document).unwrap();assert!(f.is_reference_document(&upgraded).unwrap());assert!(f.upgrade_route_depth_range(&upgraded).is_err());
        for (mode,legacy_mode) in [(Interpolation::Linear,LegacyInterpolation::Linear),(Interpolation::Quintic,LegacyInterpolation::Quintic),(Interpolation::Septic,LegacyInterpolation::Smooth)] {
            let keys=vec![Key{id:"a".into(),time:228.0,value:0.5},Key{id:"b".into(),time:232.0,value:1.6},Key{id:"c".into(),time:235.0,value:0.6}];
            let mut edit=upgraded.clone();edit.routes.iter_mut().find(|r|r.id=="camera.zoom.kick").unwrap().depth.authored=Authored::Envelope{interpolation:mode,keys:keys.clone(),fallback:None};
            let control=KickZoom{gain:0.24,reference_gain:0.24,interpolation:legacy_mode,keyframes:keys.iter().map(|k|Keyframe{time:k.time,value:k.value}).collect()};
            let mut legacy=f.score.frames.clone();apply_chorus2_kick_zoom(&mut legacy,60.0,&control,&p,&c).unwrap();
            for i in 12213..17340 {let actual=f.evaluate_frame(i,&edit).unwrap().resolved_physical;assert!((actual-legacy[i][4]).abs()<2e-12,"mode {mode:?} frame {i}");}
        }
        let mut bad=upgraded.clone();bad.routes[0].depth.bounds.min=-1.0;assert!(f.validate_pinned_document(&bad).is_err());
    }
    #[test] fn legacy_gain_import_preserves_keys_fallback_and_combined_output(){
        use crate::choreography::{Interpolation,Keyframe};
        use crate::choreography_pre2_guitar_zoom::{apply_pre2_guitar_zoom,GuitarZoom,Source as GuitarSource};
        use crate::choreography_chorus2_kick_zoom::{apply_chorus2_kick_zoom,KickZoom,PreSource};
        use crate::choreography_chorus2_solo_zoom::Source;
        let score=include_bytes!("../../docs/research/lateralus/choreography-snapshot.json");let pre=include_bytes!("../../docs/research/lateralus/pre2-post2-camera.json");let chorus=include_bytes!("../../docs/research/lateralus/chorus2-zoom-inputs.json");
        let f=Chorus2Fixture::from_pinned_bytes(score,pre,chorus).unwrap();let ps:PreSource=serde_json::from_slice(pre).unwrap();let gs:GuitarSource=serde_json::from_slice(pre).unwrap();let cs:Source=serde_json::from_slice(chorus).unwrap();
        let guitar=GuitarZoom{gain:0.7,reference_gain:0.21,interpolation:Interpolation::Quintic,keyframes:vec![Keyframe{time:204.0,value:0.42},Keyframe{time:232.0,value:1.2}]};
        let kick=KickZoom{gain:0.9,reference_gain:0.24,interpolation:Interpolation::Smooth,keyframes:vec![Keyframe{time:229.0,value:0.5},Keyframe{time:235.0,value:1.6}]};
        let graph=f.import_legacy_gains(&f.document,Some(&guitar),Some(&kick)).unwrap();
        for (id,fallback) in [("camera.zoom.guitar",0.7),("camera.zoom.kick",0.9)]{let route=graph.routes.iter().find(|r|r.id==id).unwrap();let Authored::Envelope{fallback:actual,..}=&route.depth.authored else{panic!("missing keys")};assert_eq!(*actual,Some(fallback));}
        let mut legacy=f.score.frames.clone();apply_pre2_guitar_zoom(&mut legacy,60.0,&guitar,&gs).unwrap();apply_chorus2_kick_zoom(&mut legacy,60.0,&kick,&ps,&cs).unwrap();
        for i in 12213..17340{assert!((f.evaluate_frame(i,&graph).unwrap().resolved_physical-legacy[i][4]).abs()<2e-12,"frame {i}");}
        assert!(f.import_legacy_gains(&graph,Some(&guitar),None).is_err());
        let mut bad=guitar.clone();bad.reference_gain=0.3;assert!(f.import_legacy_gains(&f.document,Some(&bad),None).is_err());
        let neutral=KickZoom{gain:0.24,reference_gain:0.24,interpolation:Interpolation::Smooth,keyframes:vec![]};
        let imported=f.import_legacy_gains(&f.document,None,Some(&neutral)).unwrap();assert!(f.is_reference_document(&imported).unwrap());
        let route=imported.routes.iter().find(|r|r.id=="camera.zoom.kick").unwrap();assert!(matches!(&route.depth.authored,Authored::Envelope{interpolation:routing::Interpolation::Septic,keys,fallback:Some(v)} if keys.is_empty()&&*v==0.24));
        assert_eq!(f.evaluate_frame(13900,&imported).unwrap().resolved_physical.to_bits(),f.score.frames[13900][4].to_bits());
    }
}
