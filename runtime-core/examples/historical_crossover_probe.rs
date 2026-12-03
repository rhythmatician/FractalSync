//! Offline diagnostic only: feed 32-bit little-endian mono PCM to the
//! historical filter and emit raw RMS at 60 Hz for comparison with SciPy.
#[allow(dead_code)]
#[path = "../src/historical_crossover.rs"]
mod historical_crossover;
use historical_crossover::{CrossoverTargets, HistoricalCrossover, HistoricalCrossoverConfig};
use std::{
    env, fs,
    io::{self, BufWriter, Write},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let file = args.next().ok_or("expected mono f32le PCM path")?;
    let rate: f64 = args.next().ok_or("expected sample rate")?.parse()?;
    let bytes = fs::read(file)?;
    if bytes.len() % 4 != 0 {
        return Err("invalid PCM byte length".into());
    }
    let mut filter = HistoricalCrossover::new(HistoricalCrossoverConfig {
        sample_rate_hz: rate,
        ..HistoricalCrossoverConfig::default()
    })?;
    let target = CrossoverTargets {
        low_hz: 180.0,
        high_hz: 1600.0,
    };
    let mut next_frame = 0_u64;
    let mut next_index = 0_usize;
    let mut out = BufWriter::new(io::stdout().lock());
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        while i == next_index {
            let y = filter.current_rms();
            writeln!(out, "{:.17} {:.17} {:.17}", y[0], y[1], y[2])?;
            next_frame += 1;
            next_index = (next_frame as f64 * rate / 60.0).round_ties_even() as usize;
        }
        let sample = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        filter.process_sample(sample as f64, target)?;
    }
    Ok(())
}
