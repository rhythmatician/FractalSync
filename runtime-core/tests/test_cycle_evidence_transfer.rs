//! Measure the current causal PCM envelope and resampler transfer functions.
//! Characterization, not approval for 20 kHz phase tracking. No runtime changes.
use runtime_core::timebase::{AnalysisTimebase,StreamingResampler,cycle_observation_from_tick};
use serde_json::{json,Value};
use std::f64::consts::TAU;

#[derive(Default)]
struct Projection { real: f64, imag: f64, count: usize }
impl Projection {
    fn push(&mut self,x:f64,phase:f64) {
        self.real += x*phase.cos();
        self.imag -= x*phase.sin();
        self.count += 1;
    }
    fn amplitude(&self)->f64 { 2.0*self.real.hypot(self.imag)/self.count.max(1) as f64 }
    fn phase(&self)->f64 { self.imag.atan2(self.real) }
}

fn resampler_probe(source_rate:usize, hz:f64) -> Value {
    let target=48_000;
    let mut resampler=StreamingResampler::new(source_rate,target);
    let input: Vec<f32>=(0..source_rate).map(|i|(TAU*hz*i as f64/source_rate as f64).cos() as f32).collect();
    let mut samples=Vec::new();
    for chunk in input.chunks(997) { samples.extend(resampler.process(chunk)); }
    samples.extend(resampler.flush());
    // Integer-Hz fixture and exactly one second of output. Do not silently
    // change the scoring support if the stream duration is inconsistent.
    assert!(samples.len().abs_diff(target)<=1);
    let support=samples.len().min(target);
    let alias=(hz+target as f64/2.0).rem_euclid(target as f64)-target as f64/2.0;
    let mut desired=Projection::default();
    let mut total=0.0;
    for (i,&s) in samples[..support].iter().enumerate() {
        desired.push(s as f64,TAU*alias.abs()*i as f64/target as f64);
        total += (s as f64).powi(2);
    }
    let gain=desired.amplitude();
    let residual_power=(total/support as f64-0.5*gain*gain).max(0.0);
    json!({"source_rate":source_rate,"input_hz":hz,"output_tone_hz":alias.abs(),
        "output_samples":samples.len(),"scored_samples":support,"in_band_gain":gain,
        "phase_rad":desired.phase(),"residual_rms":residual_power.sqrt(),
        "alias_probe":hz>target as f64/2.0})
}

fn envelope_probe(source_rate:usize,carrier:f64,rate:f64)->Value {
    let duration=12;
    let mut tb=AnalysisTimebase::new();
    let mut raw=Projection::default();
    let mut compressed=Projection::default();
    let mut harmonic=Projection::default();
    let mut sum_raw=0.0;
    let mut sum_compressed=0.0;
    let mut count=0;
    let observed_band = match carrier {
        f if f < 180.0 => "band_0_180",
        f if f < 360.0 => "band_180_360",
        f if f < 720.0 => "band_360_720",
        f if f < 1440.0 => "band_720_1440",
        f if f < 2880.0 => "band_1440_2880",
        _ => "band_2880_nyquist",
    };
    for start in (0..source_rate*duration).step_by(4096) {
        let pcm:Vec<f32>=(start..(start+4096).min(source_rate*duration)).map(|i|{
            let t=i as f64/source_rate as f64;
            ((0.2+0.1*(TAU*rate*t).cos())*(TAU*carrier*t).cos()) as f32
        }).collect();
        for tick in tb.ingest(&pcm,source_rate,start as u64).unwrap() {
            if !(4.0..12.0).contains(&tick.time_seconds) { continue; }
            // Aggregate disjoint FFT powers before taking the RMS amplitude.
            // This broadband scalar is a reference for the measurement only;
            // it does not add a seventh timing vote.
            let v=tick.cycle_envelopes.iter().map(|x|x*x).sum::<f64>().sqrt();
            let obs=cycle_observation_from_tick(&tick).unwrap();
            let ch=obs.channels.iter().find(|c|c.name==observed_band).unwrap();
            // Remove means in projection using integer-period support below.
            // 375 hops span exactly eight seconds. The selected half-open
            // window has this many observations at the canonical cadence.
            let phase=TAU*rate*tick.time_seconds;
            raw.push(v,phase);
            compressed.push(ch.value,phase);
            harmonic.push(ch.value,2.0*phase);
            sum_raw+=v;
            sum_compressed+=ch.value;
            count+=1;
        }
    }
    // At integer modulation rates this support has exact integer cycles.
    // A noninteger count indicates transport/windowing changes.
    assert_eq!(count,375);
    let phase=raw.phase();
    let input_amp=0.1/2.0_f64.sqrt();
    json!({"source_rate":source_rate,"carrier_hz":carrier,"modulation_hz":rate,
        "observations":count,"expected_rms_envelope_amplitude":input_amp,
        "measured_raw_broadband_amplitude":raw.amplitude(),
        "raw_gain":raw.amplitude()/input_amp,
        "raw_phase_rad":phase,"raw_apparent_delay_seconds":-phase/(TAU*rate),
        "compressed_band":observed_band,
        "compressed_f_amplitude":compressed.amplitude(),"compressed_phase_rad":compressed.phase(),
        "compressed_2f_amplitude":harmonic.amplitude(),
        "raw_mean":sum_raw/count as f64,"compressed_mean":sum_compressed/count as f64})
}

#[test]
fn characterize_current_transfer() {
    for (sr,hz) in [(48_000,1000.0),(44_100,1000.0),(44_100,5000.0),(44_100,10_000.0),
        (44_100,15_000.0),(44_100,20_000.0),(96_000,1000.0),(96_000,20_000.0),
        (96_000,30_000.0),(96_000,36_000.0),(96_000,47_000.0)] {
        let row=resampler_probe(sr,hz);
        println!("RESAMPLE_TRANSFER {}",row);
    }
    for sr in [48_000,44_100] {
        for carrier in [40.0,220.0,1500.0,9000.0,20_000.0] {
            for rate in [1.0,2.0,5.0,8.0] {
                println!("ENVELOPE_TRANSFER {}",envelope_probe(sr,carrier,rate));
            }
        }
    }
}
