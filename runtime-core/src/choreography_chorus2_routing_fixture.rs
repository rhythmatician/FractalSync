//! Source-bound continuation of the typed Pre2 zoom provider through Post2.
use std::collections::BTreeMap;
use serde::Deserialize;
use crate::choreography_expression::{Case, Expression as E};
use crate::choreography_pre2_routing_fixture::{PinnedProjection, Pre2Fixture};
use crate::choreography_routing::{self as routing, ActiveInterval, Authored, Document, SignalSample};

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
fn baseline()->E {
    let bar=9.0*0.705881/2.0;
    let entrance=pow(add(c(1.0),mul(c(0.19),sub(c(1.0),smooth(div(age(),c(0.36)))))),smooth(div(age(),c(0.7))));
    let push=mul(smooth(div(age(),c(bar))),smooth(div(sub(c(247.93),time()),c(0.85))));
    let opening=mul(mul(c(1.35),entrance),pow(c(20.0/1.35),push));
    let handoff=mul(c(20.0),pow(c(3.4/20.0),ease(div(sub(time(),c(246.98)),c(249.38-246.98)))));
    let fade=mul(c(3.4),pow(c(1.35/3.4),smooth(div(sub(time(),c(271.71)),c(272.41-271.71)))));
    E::Piecewise{cases:vec![interval(231.02,246.98,opening),interval(246.98,249.38,handoff),interval(249.38,271.71,c(3.4)),interval(271.71,272.41,fade)],otherwise:Box::new(c(1.35))}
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
    /// The authored expression, evidence and source descriptors remain pinned;
    /// route/depth edits are permitted within the existing provider constraints.
    pub fn validate_pinned_document(&self, edited:&Document)->Result<(),String>{
        edited.validate()?;
        if edited.evidence_scope!=self.document.evidence_scope || edited.parameters!=self.document.parameters || edited.sources.len()!=self.document.sources.len() || edited.sources.iter().any(|s|!self.document.sources.contains(s)){return Err("Chorus2 fixture baseline or source set changed".into())}
        if edited.routes.iter().any(|r|r.depth.bounds.min<0.0||r.depth.bounds.max>1.0){return Err("route depth bounds outside 0–1".into())}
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
}
