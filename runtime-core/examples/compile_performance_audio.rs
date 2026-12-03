//! Compile causal brightness into a separate performance/1 document.
//! Input: native-rate mono little-endian float32 PCM (no resampling).
use runtime_core::performance::{PerformanceDocument,PerformanceScore};
use runtime_core::performance_audio::compile_rms_drive;
fn main()->Result<(),Box<dyn std::error::Error>>{
    let args:Vec<_>=std::env::args().skip(1).collect();
    if args.len()!=7{
        return Err("expected SCORE PCM RATE BLOCK_FRAMES SMOOTH_SECONDS MIX OUTPUT".into());
    }
    let mut doc:PerformanceDocument=serde_json::from_str(&std::fs::read_to_string(&args[0])?)?;
    let bytes=std::fs::read(&args[1])?;
    if bytes.len()%4!=0{return Err("incomplete f32le sample".into());}
    let samples:Vec<f32>=bytes.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();
    let drive=compile_rms_drive(&samples,args[2].parse()?,args[3].parse()?,args[4].parse()?,args[5].parse()?)?;
    let events=drive.events.len();
    doc.brightness_drive=Some(drive);
    PerformanceScore::compile(doc.clone())?;
    let mut file=std::fs::OpenOptions::new().write(true).create_new(true).open(&args[6])?;
    serde_json::to_writer_pretty(&mut file,&doc)?;
    println!("Compiled {events} causal normalized level events");
    Ok(())
}
