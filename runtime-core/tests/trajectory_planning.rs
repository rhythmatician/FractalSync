use runtime_core::trajectory::{Jet,TrajectoryKnot,TrajectoryScore};
use runtime_core::trajectory_planning::{pace,screen};

fn path()->TrajectoryScore{
    TrajectoryScore::new(vec![
        TrajectoryKnot{time:0.0,jet:Jet::at_rest([-1.0,0.0])},
        TrajectoryKnot{time:1.0,jet:Jet{position:[-2.0,0.5],velocity:[-0.5,0.1],
            acceleration:[0.2,-0.1],jerk:[-0.2,0.3]}},
        TrajectoryKnot{time:3.0,jet:Jet::at_rest([-10.0,0.0])},
    ]).unwrap()
}
#[test]
fn retiming_preserves_curve_and_scales_all_derivative_orders(){
    let path=path();
    let mut metric=|p:[f64;2]|Ok([[1.0+p[0]*p[0],0.1],[0.1,2.0]]);
    let paced=pace(&path,0.5,128,0.9,&mut metric).unwrap();
    assert!(paced.time_scale>1.0);
    assert!(paced.paced.peak_speed<=0.5);
    let factor=paced.time_scale;
    for i in 0..=300{
        let t=f64::from(i)/100.0;
        let a=path.sample(t).unwrap();
        let b=paced.score.sample(t*factor).unwrap();
        for (order,(x,y)) in [a.position,a.velocity,a.acceleration,a.jerk].into_iter()
            .zip([b.position,b.velocity,b.acceleration,b.jerk]).enumerate(){
            for axis in 0..2{
                assert!((x[axis]-y[axis]*factor.powi(order as i32)).abs()<1e-8);
            }
        }
    }
    assert!((paced.original.length-paced.paced.length).abs()<1e-8);
}

#[test]
fn provider_refusal_is_not_interpolated_away(){
    let score=path();
    assert!(screen(&score,32,&mut |p|if p[0]< -3.0{Err("no coverage".into())}
        else{Ok([[1.0,0.0],[0.0,1.0]])}).is_err());
    assert!(screen(&score,32,&mut |_|Ok([[1.0,2.0],[2.0,1.0]])).is_err());
}

#[test]
fn lower_geometry_gain_reduces_required_travel_time(){
    let score=path();
    let low=pace(&score,1.0,64,0.9,&mut |_|Ok([[1.0,0.0],[0.0,1.0]])).unwrap();
    let high=pace(&score,1.0,64,0.9,&mut |_|Ok([[4.0,0.0],[0.0,4.0]])).unwrap();
    assert!((high.time_scale/low.time_scale-2.0).abs()<1e-10);
}
