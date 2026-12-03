//! Native evidence-fidelity probe for #348. Truth is used to generate PCM and
//! score observations, never to choose or update the bank's internal state.
use runtime_core::cycle_bank::{CycleBank, CycleBankConfig, CycleEvidenceChannel, CycleMode, CycleObservation};
use runtime_core::features::{BaseFeature, BASE_FEATURES_PER_FRAME};
use runtime_core::timebase::{cycle_observation_from_tick, AnalysisTick, AnalysisTimebase};
use serde_json::{json, Value};
#[path = "../examples/support/cycle_evidence_candidates.rs"]
mod candidates;
use candidates::Candidate;
use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy, Debug)]
enum Fixture {
    Am2, Am5, Pulse, Independent, Bass, Treble, Silence,
}
impl Fixture {
    fn name(self) -> &'static str {
        match self {
            Self::Am2 => "am_2hz", Self::Am5 => "am_5hz",
            Self::Pulse => "pulse_2hz", Self::Independent => "independent_2_3hz",
            Self::Bass => "am_bass_40hz", Self::Treble => "am_treble_9000hz",
            Self::Silence => "silence",
        }
    }
    fn truth(self) -> &'static [f64] {
        match self {
            Self::Am5 => &[5.0],
            Self::Independent => &[2.0, 3.0],
            Self::Silence => &[],
            _ => &[2.0],
        }
    }
    fn sample(self, t: f64) -> f32 {
        let am = |fc: f64, fm: f64| {
            (0.2 + 0.1 * (TAU * fm * t).cos()) * (TAU * fc * t).cos()
        };
        (match self {
            Self::Am2 => am(1500.0, 2.0),
            Self::Am5 => am(1500.0, 5.0),
            Self::Pulse => {
                let u = (2.0*t).fract();
                0.6 * (u/0.008).min(1.0) * (-u/0.09).exp() * (TAU*220.0*t).cos()
            },
            Self::Independent => am(220.0, 2.0) + am(1500.0, 3.0),
            Self::Bass => am(40.0, 2.0),
            Self::Treble => am(9000.0, 2.0),
            Self::Silence => 0.0,
        }) as f32
    }
}

#[derive(Clone, Copy)]
enum Evidence { Legacy, Deduplicated, Broadband, Bands, BroadbandAndBands, EightLog, EightLinear, SixFull, SixFullLinear, ThreeFull, ThreeFullLinear, Canonical }
impl Evidence {
    fn name(self) -> &'static str {
        match self {
            Self::Legacy => "legacy", Self::Deduplicated => "dedup_flux_rms",
            Self::Broadband => "rms", Self::Bands => "six_bands",
            Self::BroadbandAndBands => "rms_plus_six_bands", Self::EightLog => "eight_log", Self::EightLinear => "eight_linear", Self::SixFull => "six_full", Self::SixFullLinear => "six_full_linear", Self::ThreeFull => "three_full", Self::ThreeFullLinear => "three_full_linear", Self::Canonical => "canonical",
        }
    }
    fn observation(self, tick: &AnalysisTick) -> CycleObservation {
        let mut obs = cycle_observation_from_tick(tick).expect("canonical tick");
        if matches!(self, Self::Canonical) { return obs; }
        if matches!(self, Self::EightLog | Self::EightLinear | Self::SixFull | Self::SixFullLinear | Self::ThreeFull | Self::ThreeFullLinear) {
            let a = &tick.cycle_envelopes;
            let l2 = |slice: &[f64]| slice.iter().map(|x|x*x).sum::<f64>().sqrt();
            let amplitudes = match self {
                Self::EightLog | Self::EightLinear => a.to_vec(),
                Self::SixFull | Self::SixFullLinear => vec![l2(&a[..2]),a[2],a[3],a[4],a[5],l2(&a[6..])],
                _ => vec![l2(&a[..3]),l2(&a[3..5]),l2(&a[5..])],
            };
            let linear = matches!(self, Self::EightLinear | Self::SixFullLinear | Self::ThreeFullLinear);
            obs.channels = amplitudes.iter().enumerate().map(|(i,&x)| {
                CycleEvidenceChannel::new(format!("band_{i}"),if linear { x } else { (1.0+100.0*x).ln()/101.0_f64.ln() })
            }).collect();
            return obs;
        }
        let newest = &tick.features[tick.features.len()-BASE_FEATURES_PER_FRAME..];
        let scalar = |bf: BaseFeature| CycleEvidenceChannel::new(bf.name(), newest[bf.index()]);
        let mut channels = Vec::new();
        if matches!(self, Self::Legacy) {
            channels.push(scalar(BaseFeature::OnsetEnvelope));
        }
        if matches!(self, Self::Legacy | Self::Deduplicated) {
            channels.push(scalar(BaseFeature::Flux));
        }
        if !matches!(self, Self::Bands) {
            channels.push(scalar(BaseFeature::RmsEnergy));
        }
        if matches!(self, Self::Bands | Self::BroadbandAndBands) {
            for (i, &a) in tick.band_envelopes.iter().enumerate() {
                // Compare with the legacy log-compressed RMS units. The
                // one-sided spectral-band L2 amplitude uses the Hann RMS norm;
                // sqrt(2) converts ordinary positive-frequency bins to RMS.
                let value = (100.0 * 2.0_f64.sqrt() * a).ln_1p() / 101.0_f64.ln();
                channels.push(CycleEvidenceChannel::new(format!("band_{i}"), value));
            }
        }
        obs.channels = channels;
        obs
    }
}

fn collect(fixture: Fixture, rate: usize, duration: usize, block: usize) -> Vec<AnalysisTick> {
    let mut tb = AnalysisTimebase::new();
    let mut ticks = Vec::new();
    for start in (0..rate*duration).step_by(block) {
        let pcm: Vec<f32> = (start..(start+block).min(rate*duration))
            .map(|i| fixture.sample(i as f64/rate as f64)).collect();
        ticks.extend(tb.ingest(&pcm, rate, start as u64).unwrap());
    }
    ticks.extend(tb.flush());
    ticks
}

fn wrap(phase: f64) -> f64 {
    (phase + PI).rem_euclid(TAU) - PI
}

fn harmonic(ticks: &[AnalysisTick], feature: BaseFeature, hz: f64) -> Value {
    let ticks: Vec<_> = ticks.iter().filter(|t| t.time_seconds > 12.0 && t.time_seconds <= 20.0).collect();
    let value = |t: &AnalysisTick| t.features[t.features.len()-BASE_FEATURES_PER_FRAME+feature.index()];
    let mean = ticks.iter().map(|t| value(t)).sum::<f64>() / ticks.len() as f64;
    let (a,b) = ticks.iter().fold((0.0,0.0), |(a,b),t| {
        let x = value(t)-mean;
        (a+x*(TAU*hz*t.time_seconds).cos(), b-x*(TAU*hz*t.time_seconds).sin())
    });
    let scale = 2.0/ticks.len() as f64;
    json!({"amplitude":scale*a.hypot(b),"phase_rad":b.atan2(a)})
}

fn active(mode: &CycleMode) -> bool { mode.missing_observations == 0 && mode.confidence >= 0.15 }
fn close(mode: &CycleMode, hz: f64) -> bool { (mode.frequency_hz/hz-1.0).abs() <= 0.10 }

#[derive(Default)]
struct Score {
    id: Option<u64>, calibration: [f64; 2], cal_count: usize,
    direct: usize, opportunities: usize, freq_ss: f64, phase_ss: f64,
    forecast_ss: f64, strength: f64, support: f64, confidence: f64,
    double_present: usize, double_stronger: usize,
}
fn measure(ticks: &[AnalysisTick], fixture: Fixture, evidence: Evidence) -> Value {
    measure_with(ticks,fixture,evidence.name(),|tick| evidence.observation(tick))
}

fn measure_with(ticks: &[AnalysisTick], fixture: Fixture, name: &str, mut observation: impl FnMut(&AnalysisTick)->CycleObservation) -> Value {
    let mut bank = CycleBank::new(CycleBankConfig::default());
    let mut scores: Vec<Score> = fixture.truth().iter().map(|_| Score::default()).collect();
    let mut active_count = 0usize;
    let mut observed_ticks = 0usize;
    for tick in ticks {
        bank.observe(&observation(tick)).unwrap();
        let t = tick.time_seconds;
        let modes = bank.modes();
        if t > 12.0 {
            observed_ticks += 1;
            active_count += modes.iter().filter(|m| active(m)).count();
        }
        for (&hz,s) in fixture.truth().iter().zip(&mut scores) {
            if s.id.is_none() && (6.0..8.0).contains(&t) {
                s.id = modes.iter().filter(|m| active(m) && close(m,hz))
                    .min_by(|a,b| (a.frequency_hz-hz).abs().total_cmp(&(b.frequency_hz-hz).abs()))
                    .map(|m| m.id);
            }
            let mode = modes.iter().find(|m| Some(m.id)==s.id && active(m));
            if (8.0..12.0).contains(&t) {
                if let Some(m) = mode {
                    let phase = m.phase-TAU*hz*t;
                    s.calibration[0] += phase.cos();
                    s.calibration[1] += phase.sin();
                    s.cal_count += 1;
                }
            }
            if t <= 12.0 { continue; }
            s.opportunities += 1;
            let doubled = modes.iter().filter(|m| active(m) && close(m,2.0*hz))
                .map(|m| m.strength).fold(0.0,f64::max);
            if doubled > 0.0 { s.double_present += 1; }
            if let Some(m) = mode.filter(|_| s.cal_count > 0) {
                s.direct += 1;
                let reference = s.calibration[1].atan2(s.calibration[0]);
                s.freq_ss += (m.frequency_hz-hz).powi(2);
                s.phase_ss += wrap(m.phase-TAU*hz*t-reference).powi(2);
                s.forecast_ss += wrap(m.phase_at(0.2)-TAU*hz*(t+0.2)-reference).powi(2);
                s.strength += m.strength;
                s.support += m.channel_support;
                s.confidence += m.confidence;
                if doubled > m.strength { s.double_stronger += 1; }
            }
        }
    }
    let rows: Vec<_> = fixture.truth().iter().zip(scores).map(|(&hz,s)| {
        let n = s.direct as f64;
        let avg = |x: f64| (n>0.0).then(|| x/n);
        let rms = |x: f64| avg(x).map(f64::sqrt);
        json!({"truth_hz":hz,"selected_id":s.id,"calibration":s.cal_count,
            "opportunities":s.opportunities,"direct":s.direct,
            "frequency_rmse_hz":rms(s.freq_ss),"phase_rmse_rad":rms(s.phase_ss),
            "forecast_200ms_rmse_rad":rms(s.forecast_ss),"strength":avg(s.strength),
            "channel_support":avg(s.support),"confidence":avg(s.confidence),
            "double_present":s.double_present,"double_stronger_on_direct":s.double_stronger})
    }).collect();
    json!({"fixture":fixture.name(),"evidence":name,
        "mean_active_modes":active_count as f64/observed_ticks as f64,"scores":rows})
}

#[test]
fn native_pcm_evidence_comparison() {
    // Fixed choices; no per-fixture filter or score tuning. Print machine-
    // readable rows so the hosted native job preserves all outcomes.
    let mut failures = Vec::new();
    for fixture in [Fixture::Am2, Fixture::Am5, Fixture::Pulse, Fixture::Independent,
                    Fixture::Bass, Fixture::Treble, Fixture::Silence] {
        let ticks = collect(fixture,48_000,20,4096);
        assert!(ticks.len()>900);
        for tick in &ticks {
            let f = &tick.features[tick.features.len()-BASE_FEATURES_PER_FRAME..];
            assert_eq!(f[BaseFeature::OnsetEnvelope.index()],f[BaseFeature::Flux.index()],
                "legacy feature identity changed; review this control");
        }
        if matches!(fixture, Fixture::Am2 | Fixture::Am5) {
            let hz = fixture.truth()[0];
            let rms = harmonic(&ticks,BaseFeature::RmsEnergy,hz);
            let flux_f = harmonic(&ticks,BaseFeature::Flux,hz);
            let flux_2f = harmonic(&ticks,BaseFeature::Flux,2.0*hz);
            println!("EVIDENCE_TRANSFER {}",json!({"fixture":fixture.name(),"rms_f":rms,
                "flux_f":flux_f,"flux_2f":flux_2f}));
            assert!(flux_2f["amplitude"].as_f64().unwrap() >
                5.0*flux_f["amplitude"].as_f64().unwrap());
        }
        for evidence in [Evidence::Legacy,Evidence::Deduplicated,Evidence::Broadband,
                         Evidence::Bands,Evidence::BroadbandAndBands,Evidence::EightLog,Evidence::EightLinear,Evidence::SixFull,Evidence::SixFullLinear,Evidence::ThreeFull,Evidence::ThreeFullLinear,Evidence::Canonical] {
            let result = measure(&ticks,fixture,evidence);
            println!("EVIDENCE_COMPARE {}",result);
            if matches!(evidence,Evidence::Canonical) {
                if matches!(fixture,Fixture::Silence) {
                    assert_eq!(result["mean_active_modes"].as_f64().unwrap(),0.0);
                }
                for row in result["scores"].as_array().unwrap() {
                    let coverage = row["direct"].as_u64().unwrap() as f64 /
                        row["opportunities"].as_u64().unwrap() as f64;
                    if coverage < 0.95 || row["forecast_200ms_rmse_rad"].as_f64().is_none_or(|e| e >= 0.15) {
                        failures.push(format!("{fixture:?}: {row}"));
                    }
                    if matches!(fixture, Fixture::Am2 | Fixture::Bass | Fixture::Treble) {
                        if row["double_stronger_on_direct"].as_u64().unwrap() != 0 {
                            failures.push(format!("doubled ridge: {fixture:?}: {row}"));
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn native_observations_and_modes_are_chunk_invariant() {
    let left = collect(Fixture::Independent,44_100,3,4096);
    let right = collect(Fixture::Independent,44_100,3,997);
    assert_eq!(left.len(),right.len());
    let mut a = CycleBank::new(CycleBankConfig::default());
    let mut b = CycleBank::new(CycleBankConfig::default());
    for (l,r) in left.iter().zip(right.iter()) {
        let ol = cycle_observation_from_tick(l).unwrap();
        let or = cycle_observation_from_tick(r).unwrap();
        assert_eq!(ol,or);
        a.observe(&ol).unwrap();
        b.observe(&or).unwrap();
        assert_eq!(a.modes(),b.modes());
        assert_eq!(a.latest_relations(),b.latest_relations());
    }
}

#[test]
fn canonical_evidence_is_prefix_and_epoch_safe() {
    use runtime_core::timebase::ResetReason;
    let rate = 48_000;
    let n = 4 * rate;
    let prefix: Vec<f32> = (0..n).map(|i| Fixture::Independent.sample(i as f64/rate as f64)).collect();
    let mut left_pcm = prefix.clone();
    left_pcm.extend(vec![0.0;rate/2]);
    let mut right_pcm = prefix.clone();
    right_pcm.extend(vec![0.8;rate/2]);
    let left = AnalysisTimebase::new().ingest(&left_pcm,rate,0).unwrap();
    let right = AnalysisTimebase::new().ingest(&right_pcm,rate,0).unwrap();
    let mut bank_a = CycleBank::new(CycleBankConfig::default());
    let mut bank_b = CycleBank::new(CycleBankConfig::default());
    for (a,b) in left.iter().zip(&right).take_while(|(a,_)| a.sample_index <= n as u64) {
        let a = cycle_observation_from_tick(a).unwrap();
        let b = cycle_observation_from_tick(b).unwrap();
        assert_eq!(a,b);
        bank_a.observe(&a).unwrap();
        bank_b.observe(&b).unwrap();
        assert_eq!(bank_a.modes(),bank_b.modes());
    }
    let mut tb = AnalysisTimebase::new();
    bank_a.reset();
    for tick in tb.ingest(&prefix,rate,0).unwrap() {
        bank_a.observe(&cycle_observation_from_tick(&tick).unwrap()).unwrap();
    }
    tb.reset(ResetReason::SourceReplacement);
    let quiet = vec![0.0; rate];
    let mut fresh = CycleBank::new(CycleBankConfig::default());
    for tick in tb.ingest(&quiet,rate,0).unwrap() {
        let obs = cycle_observation_from_tick(&tick).unwrap();
        assert!(obs.channels.iter().all(|ch| ch.value == 0.0));
        bank_a.observe(&obs).unwrap();
        fresh.observe(&obs).unwrap();
        assert_eq!(bank_a.modes(),fresh.modes());
        assert!(bank_a.modes().is_empty());
    }
}

#[test]
#[ignore = "offline candidate comparison; run with --ignored --nocapture"]
fn native_attack_and_envelope_ablation() {
    for fixture in [Fixture::Am2,Fixture::Am5,Fixture::Pulse,Fixture::Independent,Fixture::Bass,Fixture::Treble,Fixture::Silence] {
        let ticks = collect(fixture,48_000,20,4096);
        for candidate in Candidate::ALL {
            let mut previous = None;
            let row = measure_with(&ticks,fixture,candidate.name(),|tick| candidate.observe(tick,&mut previous));
            println!("AM_ABLATION {}",row);
        }
    }
}


#[test]
fn slow_weak_am_retains_the_same_near_frequency_identity() {
    // Held-out shallow modulation at the long-period edge of the bank.
    // Freeze the first eligible near-frequency ID in the scoring half;
    // no replacing lost tracks to improve coverage.
    for hz in [0.0625_f64, 0.125, 0.25] {
        let rate = 48_000usize;
        let duration = (10.0 / hz) as usize;
        let mut tb = AnalysisTimebase::new();
        let mut bank = CycleBank::new(CycleBankConfig::default());
        let mut selected = None;
        let mut opportunities = 0;
        let mut near = 0;
        for start in (0..duration*rate).step_by(8192) {
            let pcm: Vec<f32> = (start..(start+8192).min(duration*rate))
                .map(|i| {
                    let t = i as f64 / rate as f64;
                    ((0.2+0.03*(TAU*hz*t).cos())*(TAU*1500.0*t).cos()) as f32
                }).collect();
            for tick in tb.ingest(&pcm,rate,start as u64).unwrap() {
                bank.observe(&cycle_observation_from_tick(&tick).unwrap()).unwrap();
                if tick.time_seconds < duration as f64 / 2.0 { continue; }
                opportunities+=1;
                let modes=bank.modes();
                if selected.is_none() {
                    selected=modes.iter().filter(|m|active(m)&&close(m,hz))
                        .min_by(|a,b|(a.frequency_hz-hz).abs().total_cmp(&(b.frequency_hz-hz).abs()))
                        .map(|m|m.id);
                }
                if modes.iter().any(|m|Some(m.id)==selected&&active(m)&&close(m,hz)) {
                    near+=1;
                }
            }
        }
        println!("SLOW_AM {}",
            json!({"hz":hz,"near_fixed_id":near,"opportunities":opportunities}));
        assert!(opportunities>0&&near as f64/opportunities as f64>=0.95,
            "{hz} Hz: {near}/{opportunities}");
    }
}
