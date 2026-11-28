use runtime_core::patchbay_tutorial::RelationshipArticulation;
use serde::Deserialize;
use std::{env, fs};

#[derive(Deserialize)]
struct Evidence {
    capture: Vec<Observation>,
}
#[derive(Deserialize)]
struct Observation {
    time: f64,
    phases: [Option<f64>; 2],
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for path in env::args().skip(1) {
        let data: Evidence = serde_json::from_slice(&fs::read(&path)?)?;
        let mut articulation = RelationshipArticulation::new([4, 3], 0.8).unwrap();
        let mut minima = [1.0_f64; 3];
        let mut final_shape = 1.0;
        for row in data.capture {
            let shape = articulation.update(row.phases);
            let interval = if row.time < 33.0 {
                0
            } else if row.time < 35.0 {
                1
            } else {
                2
            };
            minima[interval] = minima[interval].min(shape);
            final_shape = shape;
        }
        println!(
            "{path}: minimum flattening [locked, drift, restored] = {minima:?}; final = {final_shape}"
        );
    }
    Ok(())
}
