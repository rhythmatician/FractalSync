//! Offline metric speed screen and globally retimed trajectory/1 document.
//! Usage: cargo run -p runtime_core --example pace_trajectory -- INPUT OUTPUT BUDGET
use runtime_core::trajectory_io::{decode_score,TrajectoryDocument};
use runtime_core::trajectory::TRAJECTORY_VERSION;
use runtime_core::trajectory_planning::pace_on_map;
use runtime_core::manifold::ManifoldConfig;
fn main()->Result<(),Box<dyn std::error::Error>>{
    let args:Vec<_>=std::env::args().skip(1).collect();
    if args.len()!=3{return Err("expected input score, output score, speed budget".into());}
    let score=decode_score(&std::fs::read_to_string(&args[0])?)?;
    runtime_core::distance_field::load_builtin_distance_field("mandelbrot_default")?;
    let paced=pace_on_map(&score,args[2].parse()?,256,0.9,&ManifoldConfig::manual_flight_bowl())?;
    let doc=TrajectoryDocument{version:TRAJECTORY_VERSION.into(),knots:paced.score.knots().to_vec()};
    // Explicitly separate output; never silently overwrite the source.
    let mut file=std::fs::OpenOptions::new().write(true).create_new(true).open(&args[1])?;
    serde_json::to_writer_pretty(&mut file,&doc)?;
    println!("{}",serde_json::json!({"original":paced.original,"paced":paced.paced,
        "time_scale":paced.time_scale,"scope":"sampled static metric; no continuous certificate"}));
    Ok(())
}
