use runtime_core::performance::{CausalLevel};
use runtime_core::performance_audio::compile_rms_drive;

#[test]
fn native_pcm_prefix_is_causal_and_eof_releases(){
    let rate=48000usize;
    let a:Vec<f32>=(0..rate*2).map(|i|{
        if i<rate/2 {0.5*(std::f64::consts::TAU*220.0*i as f64/rate as f64).sin() as f32}
        else{0.0}
    }).collect();
    let mut b=a.clone();
    for x in &mut b[rate..]{*x=0.6;}
    let first=compile_rms_drive(&a,rate,1024,0.1,1.0).unwrap();
    let second=compile_rms_drive(&b,rate,1024,0.1,1.0).unwrap();
    assert!(first.events.iter().any(|e|e.value>0.0));
    let fa=CausalLevel::new(first).unwrap();
    let fb=CausalLevel::new(second).unwrap();
    for i in 0..1000{
        let t=f64::from(i)/1000.0;
        assert_eq!(fa.sample(t).unwrap(),fb.sample(t).unwrap());
    }
    assert_eq!(fa.sample(2.2).unwrap(),[0.0;4]);
    assert_eq!(fb.sample(2.2).unwrap(),[0.0;4]);
}
