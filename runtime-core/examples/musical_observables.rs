//! Headless canonical PCM -> typed musical evidence demonstration.
//! Run: cargo run --release -p runtime_core --example musical_observables
//! The generated AM tone is a diagnostic fixture, not a perceptual benchmark.

use runtime_core::cycle_bank::CycleBankConfig;
use runtime_core::musical_observables::{
    CanonicalAnalysisObservables, SampleStamp, TemporalModeSelector, TemporalSelectorConfig,
    CYCLES_SOURCE,
};
use runtime_core::timebase::{AnalysisTimebase, CANONICAL_HOP_LENGTH, CANONICAL_SAMPLE_RATE};

fn main() -> Result<(), String> {
    let mut timebase = AnalysisTimebase::new();
    let mut provider = CanonicalAnalysisObservables::new(CycleBankConfig::default())?;
    let mut selector = TemporalModeSelector::new(TemporalSelectorConfig {
        source_id: CYCLES_SOURCE.into(),
        min_hz: 2.7,
        max_hz: 3.3,
        min_confidence: 0.2,
    })?;
    println!(
        "{}",
        serde_json::json!({
        "descriptors": provider.descriptors(), "cycle_bank_config": provider.config(),
        "selector": selector.config()
        })
    );
    let rate = CANONICAL_SAMPLE_RATE;
    let total = rate * 8;
    for start in (0..total).step_by(1536) {
        let input: Vec<f32> = (start..(start + 1536).min(total))
            .map(|n| {
                let t = n as f64 / rate as f64;
                ((0.3 + 0.15 * (std::f64::consts::TAU * 3.0 * t).cos())
                    * (std::f64::consts::TAU * 1500.0 * t).cos()) as f32
            })
            .collect();
        let ticks = timebase
            .ingest(&input, rate, start as u64)
            .map_err(|e| e.to_string())?;
        let delivered = timebase.diagnostics().canonical_sample_index;
        for tick in ticks {
            let available = SampleStamp {
                sample_rate_hz: rate as u32,
                stream_epoch: tick.stream_epoch,
                sample_index: delivered,
            };
            let frame = provider.observe(&tick, available)?;
            let selection = selector.select(&frame)?;
            // Consume every tick; only diagnostic printing is decimated.
            if tick.sample_index % (32 * CANONICAL_HOP_LENGTH as u64) == 0 {
                println!(
                    "{}",
                    serde_json::json!({"frame": frame, "selection": selection})
                );
            }
        }
    }
    Ok(())
}
