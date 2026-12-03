//! Compile normalized causal RMS observations from native-rate decoded PCM.
//! This is an offline score compiler with an explicit delivery cadence,
//! not a second feature extractor or a claim about live microphone latency.
use crate::performance::{BrightnessDrive,CausalLevel,LevelEvent};
use crate::features::BaseFeature;
use crate::timebase::{AnalysisTimebase,cycle_observation_from_tick};

pub fn compile_rms_drive(samples:&[f32],source_rate:usize,block_frames:usize,
    duration:f64,mix:f64)->Result<BrightnessDrive,String>{
    if samples.is_empty()||source_rate==0||block_frames==0||block_frames>65536
        ||samples.iter().any(|x|!x.is_finite()||x.abs()>1.0){
        return Err("expected finite normalized mono PCM and a positive native sample rate/block size".into());
    }
    // Validate the smoothing policy before expensive feature extraction.
    CausalLevel::new(BrightnessDrive{initial:0.0,duration,mix,events:vec![]})?;
    let mut timebase=AnalysisTimebase::new();
    let mut events=Vec::new();
    let mut consumed=0usize;
    for block in samples.chunks(block_frames){
        let ticks=timebase.ingest(block,source_rate,consumed as u64).map_err(|e|e.to_string())?;
        consumed+=block.len();
        // Publish at the END of the actual delivered block, not a potentially
        // earlier hop timestamp. Resampling lookahead, multiple completed
        // hops, and the simulated input block cadence are accounted for.
        let time=consumed as f64/source_rate as f64;
        if consumed==samples.len(){
            // Explicit EOF neutral command, no same-time duplicate event.
            events.push(LevelEvent{time,value:0.0});
            break;
        }
        if let Some(tick)=ticks.last(){
            // Empty features during warm-up are not a malformed nonempty window.
            if tick.features.is_empty(){continue;}
            let obs=cycle_observation_from_tick(tick).ok_or("canonical feature window mismatch")?;
            let rms=obs.channels.iter().find(|c|c.name==BaseFeature::RmsEnergy.name())
                .ok_or("canonical RMS observation unavailable")?.value;
            if !rms.is_finite(){return Err("nonfinite RMS observation".into());}
            // Normalize the observed command BEFORE smoothing. Never clamp
            // the executed brightness trajectory after composition.
            events.push(LevelEvent{time,value:rms.clamp(0.0,1.0)});
        }
    }
    let drive=BrightnessDrive{initial:0.0,duration,mix,events};
    CausalLevel::new(drive.clone())?;
    Ok(drive)
}
