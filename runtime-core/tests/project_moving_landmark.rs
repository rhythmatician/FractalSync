use std::collections::BTreeMap;
use runtime_core::project::{Project,CompiledProject,parse_json};
use runtime_core::project_inverse_landmark::catalog;
use runtime_core::project_landmark_atlas::MovingBranch;
use runtime_core::project_landmark_camera::{LandmarkCamera,Reference,ReferenceEvent,MOVING_VERSION,INVERSE_VERSION};
use runtime_core::project_landmark_path::{PathBounds,NativeAtlasCache};

#[test]
fn moving_reference_is_explicit_and_native_cache_is_order_independent() {
    let mut p=Project::new("moving","Moving",3.0).unwrap();
    let original=CompiledProject::compile(p.clone()).unwrap();
    let start=original.evaluate(0.5,&BTreeMap::new()).unwrap();
    let c=[start.parameters["julia.seed_real"],start.parameters["julia.seed_imag"]];
    let branch=MovingBranch::from_inverse(catalog(c,[0.0,0.0],1.35,0.0,1000,500).unwrap().candidates[0].branch).unwrap();
    let mut camera=LandmarkCamera::default();
    camera.insert(ReferenceEvent{id:"moving".into(),time_seconds:0.5,transition_seconds:0.5,target:Reference::MovingInverse{branch}},3.0).unwrap();
    assert_eq!(camera.version,MOVING_VERSION);
    camera.version=INVERSE_VERSION.into();
    assert!(camera.validate(3.0).is_err());
    camera.version=MOVING_VERSION.into();
    p.landmark_camera=Some(camera);
    let p=parse_json(&p.to_json().unwrap()).unwrap();
    let compiled=CompiledProject::compile(p).unwrap();
    assert!(compiled.evaluate(2.0,&BTreeMap::new()).is_err());
    let mut cache=NativeAtlasCache::default();
    let frame=cache.evaluate(&compiled,2.0,&[]).unwrap();
    assert_eq!(cache.reports().len(),1);
    assert!(cache.reports()[0].charts>=1);
    cache.evaluate(&compiled,2.9,&[]).unwrap();
    cache.evaluate(&compiled,0.0,&[]).unwrap();
    assert_eq!(cache.evaluate(&compiled,2.0,&[]).unwrap(),frame);
    cache.clear();
    assert_eq!(cache.evaluate(&compiled,2.0,&[]).unwrap(),frame);
    let bounds=PathBounds::new(&compiled,&[]).unwrap();
    let a=compiled.evaluate_without_camera(0.5,&BTreeMap::new()).unwrap();
    assert!(bounds.radius(0.5,2.5,&a).unwrap()<1e-8);
}

#[test]
fn native_map_and_both_effect_drives_have_operational_interval_enclosures() {
    let p=parse_json(include_str!("../../examples/native-scale-twist-project.fractalsync")).unwrap();
    let duration=p.duration_seconds;
    let compiled=CompiledProject::compile(p).unwrap();
    let bounds=PathBounds::new(&compiled,&[]).unwrap();
    let eval=|t|compiled.evaluate_without_camera(t,&BTreeMap::new()).unwrap();
    let point=|f:&runtime_core::project::ProjectFrame|
        [f.parameters["julia.seed_real"],f.parameters["julia.seed_imag"]];
    assert_ne!(point(&eval(0.0)),point(&eval(4.0)));
    let mut pending=vec![(0.0,duration,0)];
    let mut accepted=0;
    while let Some((a,b,depth))=pending.pop(){
        let first=eval(a);
        if let Ok(r)=bounds.radius(a,b,&first){
            let c=point(&first);
            for i in 0..=16 {
                let t=if i==16{b}else{a+(b-a)*i as f64/16.0};
                let q=point(&eval(t));
                assert!((q[0]-c[0]).hypot(q[1]-c[1])<=r,"t={t} radius={r}");
            }
            accepted+=1;
        }else{
            assert!(depth<20,"enclosure never becomes conclusive");
            let m=(a+b)*0.5;
            pending.push((m,b,depth+1));pending.push((a,m,depth+1));
        }
    }
    assert!(accepted>1);
}
