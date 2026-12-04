//! Offline ablations only. No production selector or alternate DSP authority.
//! Keep exactly one observation per disjoint frequency group. Rising-envelope
//! candidates use only the preceding hop and reset on an epoch/gap.
use runtime_core::cycle_bank::{CycleEvidenceChannel, CycleObservation};
use runtime_core::timebase::{AnalysisTick, cycle_observation_from_tick};

#[derive(Clone, Copy, Debug)]
pub enum Candidate {
    Canonical, ThreeEnvelope, BroadEnvelope, SixRise, ThreeRise, BroadRise,
    SixRawRise, ThreeRawRise, SixLead, ThreeLead, SixRoot, ThreeRoot,
}
impl Candidate {
    pub const ALL: [Self; 12] = [
        Self::Canonical, Self::ThreeEnvelope, Self::BroadEnvelope,
        Self::SixRise, Self::ThreeRise, Self::BroadRise,
        Self::SixRawRise, Self::ThreeRawRise, Self::SixLead, Self::ThreeLead,
        Self::SixRoot, Self::ThreeRoot,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Canonical => "canonical",
            Self::ThreeEnvelope => "three_envelope",
            Self::BroadEnvelope => "broad_envelope",
            Self::SixRise => "six_log_rise",
            Self::ThreeRise => "three_log_rise",
            Self::BroadRise => "broad_log_rise",
            Self::SixRawRise => "six_raw_rise",
            Self::ThreeRawRise => "three_raw_rise",
            Self::SixLead => "six_lead",
            Self::ThreeLead => "three_lead",
            Self::SixRoot => "six_root",
            Self::ThreeRoot => "three_root",
        }
    }

    pub fn observe(self, tick: &AnalysisTick, previous: &mut Option<(u64,u64,[f64;8])>) -> CycleObservation {
        let mut obs = cycle_observation_from_tick(tick).expect("valid canonical tick");
        let a = tick.cycle_envelopes;
        let prev = previous.take().filter(|(epoch, sample,_)| {
            *epoch == tick.stream_epoch && sample.checked_add(runtime_core::controller::HOP_LENGTH as u64) == Some(tick.sample_index)
        }).map(|(_,_,values)|values);
        *previous = Some((tick.stream_epoch,tick.sample_index,a));
        if matches!(self,Self::Canonical) { return obs; }
        let group = |a: [f64;8]| -> Vec<f64> {
            let l2 = |s: &[f64]| s.iter().map(|x| x*x).sum::<f64>().sqrt();
            match self {
                Self::BroadEnvelope | Self::BroadRise => vec![l2(&a)],
                Self::ThreeEnvelope | Self::ThreeRise | Self::ThreeRawRise | Self::ThreeLead | Self::ThreeRoot =>
                    vec![l2(&a[..3]),l2(&a[3..5]),l2(&a[5..])],
                _ => vec![l2(&a[..2]),a[2],a[3],a[4],a[5],l2(&a[6..])],
            }
        };
        let now = group(a);
        let old = group(prev.unwrap_or(a));
        let log = |x: f64| (1.0 + 100.0 * x).ln()/101.0_f64.ln();
        obs.channels = now.iter().zip(old.iter()).enumerate().map(|(i,(&x,&y))| {
            let v = match self {
                Self::SixRise | Self::ThreeRise | Self::BroadRise => (6.0*(log(x)-log(y))).max(0.0),
                Self::SixRawRise | Self::ThreeRawRise => log((4.0*(x-y)).max(0.0)),
                Self::SixLead | Self::ThreeLead => (log(x)+4.0*(log(x)-log(y))).max(0.0),
                Self::SixRoot | Self::ThreeRoot => x.sqrt(),
                _ => log(x),
            };
            CycleEvidenceChannel::new(format!("band_{i}"), v)
        }).collect();
        obs
    }
}
