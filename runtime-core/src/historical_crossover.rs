//! Experimental sample-clocked reconstruction of the historical Lateralus
//! analysis. Fixed bandpasses match scipy `butter(3, ..., output="sos")`.
//! Cutoffs are smoothed and coefficients refreshed every 32 samples when
//! automated; this time-varying behavior is new and needs perceptual review.
use num_complex::Complex64;
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct CrossoverTargets {
    pub low_hz: f64,
    pub high_hz: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct HistoricalCrossoverConfig {
    pub sample_rate_hz: f64,
    pub smoothing_seconds: f64,
    pub rms_window_seconds: f64,
}
impl Default for HistoricalCrossoverConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000.0,
            smoothing_seconds: 0.05,
            rms_window_seconds: 0.045,
        }
    }
}
#[derive(Clone, Copy, Debug)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    state: [f64; 2],
}
impl Biquad {
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.state[0];
        self.state[0] = self.b[1] * x - self.a[0] * y + self.state[1];
        self.state[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}
#[derive(Clone, Copy, Debug)]
struct Bandpass {
    sections: [Biquad; 3],
}
impl Bandpass {
    fn coefficients(fs: f64, low: f64, high: f64) -> Result<[Biquad; 3], &'static str> {
        let w1 = 2.0 * fs * (PI * low / fs).tan();
        let w2 = 2.0 * fs * (PI * high / fs).tan();
        let bw = w2 - w1;
        let w0 = (w1 * w2).sqrt();
        let imag = (3.0_f64).sqrt() / 2.0;
        let poles = [
            Complex64::new(-1.0, 0.0),
            Complex64::new(-0.5, imag),
            Complex64::new(-0.5, -imag),
        ];
        let mut analog = Vec::with_capacity(6);
        for p in poles {
            let b = p * bw;
            let d = (b * b - Complex64::new(4.0 * w0 * w0, 0.0)).sqrt();
            analog.push((b + d) / 2.0);
            analog.push((b - d) / 2.0);
        }
        let numerator = bw.powi(3) * (2.0 * fs).powi(3);
        let mut denominator = Complex64::new(1.0, 0.0);
        let mut digital = Vec::with_capacity(6);
        for p in analog {
            denominator *= Complex64::new(2.0 * fs, 0.0) - p;
            digital.push((Complex64::new(2.0 * fs, 0.0) + p) / (Complex64::new(2.0 * fs, 0.0) - p));
        }
        let gain = (Complex64::new(numerator, 0.0) / denominator).re;
        let mut pairs: Vec<[f64; 2]> = digital
            .iter()
            .filter(|p| p.im > 1e-10)
            .map(|p| [-2.0 * p.re, p.norm_sqr()])
            .collect();
        let real: Vec<f64> = digital
            .iter()
            .filter(|p| p.im.abs() <= 1e-10)
            .map(|p| p.re)
            .collect();
        if real.len() == 2 {
            pairs.push([-(real[0] + real[1]), real[0] * real[1]]);
        }
        if pairs.len() != 3
            || !gain.is_finite()
            || gain <= 0.0
            || pairs.iter().flatten().any(|x| !x.is_finite())
        {
            return Err("invalid Butterworth coefficients");
        }
        let zeros = [[gain, -2.0 * gain, gain], [1.0, 2.0, 1.0], [1.0, 0.0, -1.0]];
        Ok(std::array::from_fn(|i| Biquad {
            b: zeros[i],
            a: pairs[i],
            state: [0.0; 2],
        }))
    }
    fn new(fs: f64, low: f64, high: f64) -> Result<Self, &'static str> {
        Ok(Self {
            sections: Self::coefficients(fs, low, high)?,
        })
    }
    fn set_coefficients(&mut self, fs: f64, low: f64, high: f64) -> Result<(), &'static str> {
        let coeff = Self::coefficients(fs, low, high)?;
        // When two real poles become a conjugate pair, their enumeration can
        // change. Match new pole pairs to the existing section states instead
        // of silently swapping two live filters. Zeros and gain stay assigned
        // to their original stages.
        let choices = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let mut best = choices[0];
        let mut smallest = f64::INFINITY;
        for choice in choices {
            let cost: f64 = (0..3)
                .map(|i| {
                    (self.sections[i].a[0] - coeff[choice[i]].a[0]).powi(2)
                        + (self.sections[i].a[1] - coeff[choice[i]].a[1]).powi(2)
                })
                .sum();
            if cost < smallest {
                smallest = cost;
                best = choice;
            }
        }
        for i in 0..3 {
            self.sections[i].a = coeff[best[i]].a;
            self.sections[i].b = coeff[i].b;
        }
        Ok(())
    }
    fn process(&mut self, mut x: f64) -> f64 {
        for section in &mut self.sections {
            x = section.process(x);
        }
        x
    }
}
#[derive(Clone, Copy, Debug)]
pub struct HistoricalSample {
    pub samples: [f64; 3],
    pub rms: [f64; 3],
    pub effective: CrossoverTargets,
}
#[derive(Clone, Debug)]
pub struct HistoricalCrossover {
    config: HistoricalCrossoverConfig,
    bands: [Bandpass; 3],
    low_log: f64,
    high_log: f64,
    smoothing: f64,
    ring: Vec<[f64; 3]>,
    sums: [f64; 3],
    cursor: usize,
    samples_processed: u64,
}
impl HistoricalCrossover {
    pub fn new(config: HistoricalCrossoverConfig) -> Result<Self, &'static str> {
        let fs = config.sample_rate_hz;
        if !fs.is_finite()
            || !(12_000.0..=384_000.0).contains(&fs)
            || !config.smoothing_seconds.is_finite()
            || !(0.001..=10.0).contains(&config.smoothing_seconds)
            || !config.rms_window_seconds.is_finite()
            || !(0.001..=1.0).contains(&config.rms_window_seconds)
        {
            return Err("invalid analysis settings");
        }
        let high_edge = 5700.0_f64.min(fs * 0.48);
        if high_edge <= 1600.0 {
            return Err("sample rate too low");
        }
        let bands = [
            Bandpass::new(fs, 28.0, 180.0)?,
            Bandpass::new(fs, 180.0, 1600.0)?,
            Bandpass::new(fs, 1600.0, high_edge)?,
        ];
        Ok(Self {
            config,
            bands,
            low_log: 180.0_f64.ln(),
            high_log: 1600.0_f64.ln(),
            smoothing: -(-1.0 / (config.smoothing_seconds * fs)).exp_m1(),
            ring: vec![[0.0; 3]; (config.rms_window_seconds * fs).round() as usize],
            sums: [0.0; 3],
            cursor: 0,
            samples_processed: 0,
        })
    }
    /// RMS of samples already processed, before consuming the next sample.
    /// Sampling this at rounded 60 Hz indices matches historical window timing.
    pub fn current_rms(&self) -> [f64; 3] {
        std::array::from_fn(|i| (self.sums[i] / self.ring.len() as f64).max(0.0).sqrt())
    }
    pub fn process_sample(
        &mut self,
        sample: f64,
        target: CrossoverTargets,
    ) -> Result<HistoricalSample, &'static str> {
        let fs = self.config.sample_rate_hz;
        let edge = 5700.0_f64.min(fs * 0.48);
        if !sample.is_finite()
            || !target.low_hz.is_finite()
            || !target.high_hz.is_finite()
            || target.low_hz <= 28.0
            || target.low_hz >= target.high_hz
            || target.high_hz >= edge
        {
            return Err("invalid audio sample or crossover targets");
        }
        let low_log = self.low_log + self.smoothing * (target.low_hz.ln() - self.low_log);
        let high_log = self.high_log + self.smoothing * (target.high_hz.ln() - self.high_log);
        let low = low_log.exp();
        let high = high_log.exp();
        let mut next = self.bands;
        if self.samples_processed % 32 == 0
            && ((low - self.low_log.exp()).abs() > 1e-10
                || (high - self.high_log.exp()).abs() > 1e-10)
        {
            next[0].set_coefficients(fs, 28.0, low)?;
            next[1].set_coefficients(fs, low, high)?;
            next[2].set_coefficients(fs, high, edge)?;
        }
        let values = std::array::from_fn(|i| next[i].process(sample));
        let mut sums = [0.0; 3];
        let mut power = [0.0; 3];
        for i in 0..3 {
            power[i] = values[i] * values[i];
            sums[i] = (self.sums[i] - self.ring[self.cursor][i]).max(0.0) + power[i];
            if !values[i].is_finite() || !sums[i].is_finite() {
                return Err("audio exceeds numeric range");
            }
        }
        self.bands = next;
        self.sums = sums;
        self.ring[self.cursor] = power;
        self.cursor = (self.cursor + 1) % self.ring.len();
        self.low_log = low_log;
        self.high_log = high_log;
        self.samples_processed += 1;
        Ok(HistoricalSample {
            samples: values,
            rms: self.current_rms(),
            effective: CrossoverTargets {
                low_hz: low,
                high_hz: high,
            },
        })
    }
}

/// Match numpy percentile(..., 96) using linear interpolation. Apply this once
/// to default-cutoff analysis, then retain these constants when changing bands.
pub fn historical_normalizers(data: &[[f64; 3]]) -> Result<[f64; 3], &'static str> {
    if data.is_empty() || data.iter().flatten().any(|v| !v.is_finite() || *v < 0.0) {
        return Err("invalid RMS calibration data");
    }
    Ok(std::array::from_fn(|channel| {
        let mut xs: Vec<f64> = data.iter().map(|r| r[channel]).collect();
        xs.sort_by(f64::total_cmp);
        let index = 0.96 * (xs.len() - 1) as f64;
        let lo = index.floor() as usize;
        let hi = index.ceil() as usize;
        (xs[lo] + (xs[hi] - xs[lo]) * (index - lo as f64)).max(1e-8)
    }))
}
pub fn normalize_historical(rms: [f64; 3], reference: [f64; 3]) -> Result<[f64; 3], &'static str> {
    if rms.iter().any(|x| !x.is_finite() || *x < 0.0)
        || reference.iter().any(|x| !x.is_finite() || *x < 1e-8)
    {
        return Err("invalid normalization");
    }
    Ok(std::array::from_fn(|i| {
        (rms[i] / reference[i]).clamp(0.0, 1.5)
    }))
}

/// Sample causal RMS at the score clock, optionally with time-varying targets.
/// PCM is the original decoded mono stream, with no hidden lookahead or seek.
pub fn analyze_pcm(
    samples: &[f32],
    sample_rate: f64,
    fps: f64,
    frame_count: usize,
    targets: Option<&[[f64; 2]]>,
) -> Result<Vec<[f64; 3]>, &'static str> {
    if samples.is_empty()
        || !fps.is_finite()
        || fps <= 0.0
        || frame_count == 0
        || targets.is_some_and(|t| t.len() != frame_count)
    {
        return Err("audio and score clocks are not aligned");
    }
    let expected = (samples.len() as f64 * fps / sample_rate).ceil() as usize;
    if expected != frame_count {
        return Err("decoded audio length does not match the score clock");
    }
    let mut filter = HistoricalCrossover::new(HistoricalCrossoverConfig {
        sample_rate_hz: sample_rate,
        ..HistoricalCrossoverConfig::default()
    })?;
    let mut output = Vec::with_capacity(frame_count);
    let mut next_frame = 0usize;
    let mut next_index = 0usize;
    for (index, &sample) in samples.iter().enumerate() {
        while next_frame < frame_count && index == next_index {
            output.push(filter.current_rms());
            next_frame += 1;
            next_index = (next_frame as f64 * sample_rate / fps).round_ties_even() as usize;
        }
        let target = if let Some(curve) = targets {
            let frame_time = index as f64 * fps / sample_rate;
            let lo = (frame_time.floor() as usize).min(frame_count - 1);
            let hi = (lo + 1).min(frame_count - 1);
            let f = frame_time - lo as f64;
            CrossoverTargets {
                low_hz: curve[lo][0] + (curve[hi][0] - curve[lo][0]) * f,
                high_hz: curve[lo][1] + (curve[hi][1] - curve[lo][1]) * f,
            }
        } else {
            CrossoverTargets {
                low_hz: 180.0,
                high_hz: 1600.0,
            }
        };
        filter.process_sample(f64::from(sample), target)?;
    }
    if output.len() != frame_count {
        return Err("audio ended before the score");
    }
    Ok(output)
}
