use num_complex::Complex64 as C;
use runtime_core::project_landmark_atlas::{BranchWord,MovingBranch,LandmarkAtlas};
use serde_json::Value;

fn z(v:&Value)->C { C::new(v[0].as_f64().unwrap(),v[1].as_f64().unwrap()) }
fn pair(z:C)->[f64;2]{[z.re,z.im]}

fn polygon_at(path:&[C],t:f64)->C {
    let i=(t.floor() as usize).min(path.len()-1);
    if i==path.len()-1 {path[i]} else {path[i]+(path[i+1]-path[i])*(t-i as f64)}
}
fn polygon_radius(path:&[C],a:f64,b:f64,c:[f64;2])->f64 {
    let c=C::new(c[0],c[1]);
    let mut r=(polygon_at(path,b)-c).norm();
    for i in (a.ceil() as usize)..=(b.floor() as usize) {
        r=r.max((path[i]-c).norm());
    }
    r.next_up()
}
fn atlas(path:&[C],word:BranchWord)->LandmarkAtlas {
    LandmarkAtlas::compile(MovingBranch{initial_c:pair(path[0]),word},0.0,(path.len()-1) as f64,
        |t|Ok(pair(polygon_at(path,t))),|a,b,c|Ok(polygon_radius(path,a,b,c))).unwrap()
}

#[test]
fn recorded_and_perturbed_250_level_lateralus_chains() {
    let original:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/spiral-branch-landmark.json")).unwrap();
    let cached:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/seeded-causal-spiral-assessment.json")).unwrap();
    let perturbed:Value=serde_json::from_str(include_str!("../../docs/research/lateralus/seeded-causal-spiral-case.json")).unwrap();
    let levels:Vec<_>=cached["cached_initial_levels"].as_array().unwrap().iter().map(z).collect();
    for (fixture,reference) in [(&original,"landmark"),(&perturbed,"offline_landmark")] {
        let path:Vec<_>=fixture["seeds"].as_array().unwrap().iter().map(z).collect();
        let word=BranchWord::encode(pair(path[0]),&levels).unwrap();
        assert_eq!(word.depth,250);
        assert_eq!(word.used_bytes(),32);
        let atlas=atlas(&path,word);
        assert!(atlas.report().charts>1);
        for (i,c) in path.iter().enumerate().rev() {
            let p=atlas.position(i as f64,pair(*c)).unwrap();
            let expected=z(&fixture[reference][i]);
            assert!((C::new(p[0],p[1])-expected).norm()<1e-10,"frame {i}");
            let w=atlas.word_at(i as f64,pair(*c)).unwrap();
            let saved=serde_json::to_string(&w).unwrap();
            let restored:BranchWord=serde_json::from_str(&saved).unwrap();
            assert_eq!(restored.decode(pair(*c)).unwrap(),w.decode(pair(*c)).unwrap());
        }
        eprintln!("historical atlas: {:?}",atlas.report());
    }
}

#[test]
fn marked_chart_monodromy_and_a_collision() {
    let c_star=-1.5436890126920761;
    let start=C::new(c_star+0.04,0.0);
    let p=(C::new(1.0,0.0)-(C::new(1.0,0.0)-4.0*start).sqrt())*0.5;
    let a=-p; let b=-(a-start).sqrt(); let q=(b-start).sqrt();
    let word=BranchWord::encode(pair(start),&[p,a,b,q]).unwrap();
    let mut path:Vec<_>=(0..12).map(|i|C::new(c_star,0.0)+C::from_polar(0.04,std::f64::consts::TAU*i as f64/12.0)).collect();
    path[0]=start;path.push(start);
    let first=atlas(&path,word);
    let end=first.position(12.0,pair(start)).unwrap();
    assert!((C::new(end[0],end[1])+q).norm()<1e-10);
    let tail=path[1..].to_vec();
    path.extend(tail);
    let twice=atlas(&path,word);
    let end=twice.position(24.0,pair(start)).unwrap();
    assert!((C::new(end[0],end[1])-q).norm()<1e-10);
    assert_ne!(first.word_at(12.0,pair(start)).unwrap(),word);
    assert_eq!(twice.word_at(24.0,pair(start)).unwrap(),word);
    let collision=[start,C::new(c_star,0.0)];
    assert!(LandmarkAtlas::compile(MovingBranch{initial_c:pair(start),word},0.0,1.0,
        |t|Ok(pair(polygon_at(&collision,t))),|a,b,c|Ok(polygon_radius(&collision,a,b,c))).is_err());
}

#[test]
fn bad_words_and_changed_initialization_are_rejected() {
    let mut word=BranchWord::empty(2).unwrap();
    word.bits[31]=1;
    assert!(word.validate().is_err());
    assert!(BranchWord::empty(256).is_err());
    let c=[-1.5,0.0];
    let mut word=BranchWord::empty(2).unwrap();word.bits[0]=1;
    let branch=MovingBranch{initial_c:c,word};
    assert!(LandmarkAtlas::compile(branch,0.0,1.0,|_|Ok([-1.49,0.0]),|_,_,_|Ok(0.0)).is_err());
}
