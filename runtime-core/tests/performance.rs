use runtime_core::performance::{BrightnessDrive, CausalLevel, LevelEvent, decode_performance};

const DEMO: &str = include_str!("../../docs/examples/performance-demo.json");
fn close(a:f64,b:f64) { assert!((a-b).abs() <= 2e-10*b.abs().max(1.0), "{a} vs {b}"); }

#[test]
fn all_channels_share_the_same_clock_and_hold() {
    let score=decode_performance(DEMO).unwrap();
    let a=score.render_values(0.0).unwrap();
    let b=score.render_values(4.0).unwrap();
    close(a[0],-0.5); close(a[4],1.0); close(b[0],-10.0); close(b[4],4.0);
    let mid=score.sample(2.0).unwrap();
    close(mid[0],-5.25);
    close(mid[4],2.0_f64.ln());
    close(mid[5],std::f64::consts::PI/2.0);
    close(mid[6],1.0);
    let r=score.render_values(2.0).unwrap();
    close(r[4],2.0);
    let after=score.sample(9.0).unwrap();
    assert!(after[10..].iter().all(|x| *x==0.0));
}

#[test]
fn bounded_drive_is_causal_through_overlapping_observations() {
    let mut drive=BrightnessDrive{initial:0.2,duration:1.0,mix:1.0,
        events:vec![LevelEvent{time:0.0,value:1.0},LevelEvent{time:0.25,value:0.0}]};
    let short=CausalLevel::new(drive.clone()).unwrap();
    drive.events.push(LevelEvent{time:3.0,value:0.7});
    let long=CausalLevel::new(drive).unwrap();
    for i in -100..300 {
        let t=f64::from(i)/100.0;
        let a=short.sample(t).unwrap();
        assert_eq!(a,long.sample(t).unwrap());
        assert!((-1e-12..=1.0+1e-12).contains(&a[0]));
    }
    assert_eq!(short.sample(0.0).unwrap(),[0.2,0.0,0.0,0.0]);
    assert_eq!(short.sample(1.25).unwrap(),[0.0,0.0,0.0,0.0]);
    let single=CausalLevel::new(BrightnessDrive{initial:0.0,duration:1.0,mix:1.0,
        events:vec![LevelEvent{time:0.0,value:1.0}]}).unwrap();
    let j=single.sample(0.5).unwrap();
    close(j[0],0.5); close(j[1],2.1875); close(j[2],0.0); close(j[3],-52.5);
    for at in [0.0,0.25,1.0,1.25] {
        let l=short.sample(at-1e-8).unwrap();
        let r=short.sample(at+1e-8).unwrap();
        for i in 0..4 { assert!((l[i]-r[i]).abs()<0.0001); }
    }
}

#[test]
fn saturation_is_screened_before_execution_and_invalid_docs_refuse() {
    let mut doc:serde_json::Value=serde_json::from_str(DEMO).unwrap();
    doc["knots"][0]["position"][7]=serde_json::json!(1.1);
    assert!(decode_performance(&doc.to_string()).is_err());
    let mut doc:serde_json::Value=serde_json::from_str(DEMO).unwrap();
    // Make an interior control polygon leave [0,1] while its endpoint is valid.
    let mut knot=doc["knots"][0].clone();
    knot["time"]=serde_json::json!(1.0);
    knot["velocity"][7]=serde_json::json!(50.0);
    doc["knots"].as_array_mut().unwrap().insert(1,knot);
    assert!(decode_performance(&doc.to_string()).is_err());
    let mut doc:serde_json::Value=serde_json::from_str(DEMO).unwrap();
    doc["brightness_drive"]["duration"]=serde_json::json!(0.0);
    assert!(decode_performance(&doc.to_string()).is_err());
}
