//! Audio feature extraction
//!
//! This module provides a Rust implementation of the low‑level
//! perceptual features used by the audio→visual control model.  The
//! implementation intentionally follows the structure of
//! `backend/src/audio_features.py` but runs at a unified sample rate
//! (48 kHz) and uses Rust’s `rustfft` crate for fast Fourier
//! transforms.  If you wish to adjust the hop length or FFT size
//! please do so consistently across both training and inference.

use rustfft::{FftPlanner, num_complex::Complex as FFTComplex};

/// Contract version of the feature-extraction pipeline.
///
/// Every exported model records this in its ONNX metadata
/// (`feature_version`); the browser refuses to load an orbit_control model
/// whose feature_version differs from its own. Bump whenever ANY of these
/// change — in the SAME commit as regenerating shared/golden_vectors.json:
///   - feature definitions or their formulas (centroid/flux/rms/zcr/onset/
///     rolloff)
///   - fixed transforms applied to raw features (log/clamp/scaling)
///   - window flattening layout (frame-major vs feature-major)
///   - STFT parameters (n_fft, hop_length) defaults
///
/// Version history:
///   1 - Causal baseline: fixed transforms (no data-dependent min-max),
///       frame-major window layout [f0(t0..T), f1(t0..T), ...].
///   2 - Flux fix: spectral flux is now the MEAN squared diff (divided by
///       bin count) so it shares RMS's scale. Raw-sum flux reached ~10 for
///       music and saturated the model's control heads (alpha pinned at 1.0,
///       c frozen at origin). Also: h/onset consumers can rely on features
///       being bounded near [0, 1] again.
pub const FEATURE_VERSION: &str = "features/2";

/// Epsilon added to std before dividing during dataset normalization.
/// Pinned here so trainer mirror and browser cannot drift apart.
pub const NORM_EPS: f64 = 1e-8;

/// Canonical identity of the six low-level features emitted per STFT frame
/// by `FeatureExtractor::extract_features`, in the order they are flattened
/// into the frame-major `features` vector of every `AnalysisTick`.
///
/// This enum is the **single Rust-owned source of truth** for the
/// per-frame slot layout. Cycle-bank consumers (notably the
/// `cycle_observation_from_tick` canonical seam in `timebase.rs`) MUST
/// reference these constants — never raw integer literals — so that a
/// future reorder or addition of base features that still totals six (or
/// however many) cannot silently mis-feed the cycle bank.
///
/// Ordering matches the `Vec<Vec<f64>>` returned by
/// `extract_features` (line ~290):
///   `[spectral_centroid, spectral_flux, rms_energy,
///     zero_crossing_rate, onset_env, spectral_rolloff]`
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BaseFeature {
    Centroid = 0,
    Flux = 1,
    RmsEnergy = 2,
    ZeroCrossingRate = 3,
    OnsetEnvelope = 4,
    SpectralRolloff = 5,
}

impl BaseFeature {
    /// Index into one feature frame.
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Canonical string name used by the cycle-bank observation channels
    /// (also used by the Python / wasm binding layers, so it must match
    /// exactly).
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            BaseFeature::Centroid => "centroid",
            BaseFeature::Flux => "flux",
            BaseFeature::RmsEnergy => "energy",
            BaseFeature::ZeroCrossingRate => "zcr",
            BaseFeature::OnsetEnvelope => "onset",
            BaseFeature::SpectralRolloff => "rolloff",
        }
    }
}

/// Total base features per frame for the default (no-delta) configuration.
/// `FeatureExtractor::num_features_per_frame` doubles this when delta /
/// delta-delta are enabled; cycle-bank consumers rely on the base count.
pub const BASE_FEATURES_PER_FRAME: usize = 6;

/// Disjoint FFT-bin timing envelope bands, including both frequency tails.
/// These are not the six legacy patch-bay bands or features/2 slots.
pub const CYCLE_ENVELOPE_COUNT: usize = 8;
const CYCLE_ENVELOPE_EDGES_HZ: [f64; CYCLE_ENVELOPE_COUNT - 1] =
    [60.0, 180.0, 360.0, 720.0, 1440.0, 2880.0, 5760.0];

/// Extractor configuration.  Mirrors the Python `AudioFeatureExtractor`
/// parameters and defaults to a 48 kHz sample rate with an FFT size
/// of 4096 and a hop length of 1024 samples (≈46.9 Hz frame rate).
#[derive(Clone, Debug)]
pub struct FeatureExtractor {
    pub sr: usize,
    pub hop_length: usize,
    pub n_fft: usize,
    pub window_size: usize,
    pub include_delta: bool,
    pub include_delta_delta: bool,
    pub feature_mean: Option<Vec<f64>>,
    pub feature_std: Option<Vec<f64>>,
}

impl Default for FeatureExtractor {
    fn default() -> Self {
        Self {
            sr: 48_000,
            hop_length: 1_024,
            n_fft: 4_096,
            window_size: 4_096,
            include_delta: false,
            include_delta_delta: false,
            feature_mean: None,
            feature_std: None,
        }
    }
}

impl FeatureExtractor {
    /// Create a new extractor with custom parameters.  Note that
    /// `n_fft` must be a power of two for optimal FFT performance.
    pub fn new(
        sr: usize,
        hop_length: usize,
        n_fft: usize,
        include_delta: bool,
        include_delta_delta: bool,
    ) -> Self {
        Self {
            sr,
            hop_length,
            n_fft,
            window_size: n_fft,
            include_delta,
            include_delta_delta,
            feature_mean: None,
            feature_std: None,
        }
    }

    /// Compute normalization statistics from a collection of feature windows.
    /// This mutates the internal state of the extractor to store mean and std.
    pub fn compute_normalization_stats(&mut self, all_features: &[Vec<f64>]) {
        if all_features.is_empty() {
            return;
        }
        
        let n_features = all_features[0].len();
        let n_samples = all_features.len();
        
        // Compute mean
        let mut mean = vec![0.0; n_features];
        for features in all_features {
            for (i, &val) in features.iter().enumerate() {
                mean[i] += val;
            }
        }
        for m in mean.iter_mut() {
            *m /= n_samples as f64;
        }
        
        // Compute std
        let mut std = vec![0.0; n_features];
        for features in all_features {
            for (i, &val) in features.iter().enumerate() {
                let diff = val - mean[i];
                std[i] += diff * diff;
            }
        }
        for s in std.iter_mut() {
            *s = (*s / n_samples as f64).sqrt() + 1e-8;
        }
        
        self.feature_mean = Some(mean);
        self.feature_std = Some(std);
    }

    /// Normalize features using stored mean and std.
    /// Returns the input unchanged if normalization stats are not available.
    pub fn normalize_features(&self, features: &[f64]) -> Vec<f64> {
        match (&self.feature_mean, &self.feature_std) {
            (Some(mean), Some(std)) => {
                features
                    .iter()
                    .zip(mean.iter().zip(std.iter()))
                    .map(|(&f, (&m, &s))| (f - m) / s)
                    .collect()
            }
            _ => features.to_vec(),
        }
    }

    /// Return the number of features per frame.
    ///
    /// Base features are 6. If `include_delta` and/or
    /// `include_delta_delta` are enabled, another 6 features are
    /// appended for each.
    pub fn num_features_per_frame(&self) -> usize {
        let mut base = 6;
        if self.include_delta {
            base += 6;
        }
        if self.include_delta_delta {
            base += 6;
        }
        base
    }

    /// Compute a matrix of features with shape (n_features, n_frames).
    /// The input audio slice should be monophonic.  If stereo audio
    /// needs to be processed please downmix to mono before calling this
    /// function.
    pub fn extract_features(&self, audio: &[f32]) -> Vec<Vec<f64>> {
        let frames = self.stft_magnitude(audio);
        self.features_from_spectra(audio, frames)
    }

    fn features_from_spectra(&self, audio: &[f32], frames: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
        log::debug!("[DEBUG] extract_features: audio.len()={}", audio.len());
        log::debug!("[DEBUG] stft_magnitude returned {} frames", frames.len());
        let mut spectral_centroid: Vec<f64> = Vec::new();
        let mut spectral_flux: Vec<f64> = Vec::new();
        let mut rms_energy: Vec<f64> = Vec::new();
        let mut zero_crossing_rate: Vec<f64> = Vec::new();
        let mut spectral_rolloff: Vec<f64> = Vec::new();

        // Precompute frequency bins
        let num_bins = self.n_fft / 2 + 1;
        let sr_half = (self.sr as f64) / 2.0;
        let freq_bins: Vec<f64> = (0..num_bins)
            .map(|i| (i as f64) * sr_half / (num_bins as f64))
            .collect();

        // For spectral flux we need the previous magnitude
        let mut prev_mag: Option<Vec<f64>> = None;

        // RMS and zero crossing operate on time domain windows
        let hop = self.hop_length;
        let window_size = self.n_fft;

        let mut onset_env: Vec<f64> = Vec::new();

        for (frame_idx, mag) in frames.iter().enumerate() {
            log::debug!("[DEBUG] Processing frame {}/{}", frame_idx + 1, frames.len());
            // Spectral centroid: centre of mass of magnitude spectrum
            let sum_mag: f64 = mag.iter().sum();
            if sum_mag > 0.0 {
                let weighted_sum: f64 = mag
                    .iter()
                    .zip(freq_bins.iter())
                    .map(|(m, f)| (*m) * (*f))
                    .sum();
                spectral_centroid.push(weighted_sum / sum_mag / sr_half);
            } else {
                spectral_centroid.push(0.0);
            }

            // Spectral flux: mean squared change between consecutive spectra.
            // Dividing by the bin count keeps flux on a scale comparable to
            // RMS (~[0, 1]) instead of growing with FFT size — without this,
            // music-range flux (raw Σ ≈ 2.5–10) swamps the other features and
            // saturates the model's sigmoid heads (observed live: alpha pinned
            // at 1.0, c frozen at origin).
            if let Some(ref prev) = prev_mag {
                let flux: f64 = prev
                    .iter()
                    .zip(mag.iter())
                    .map(|(p, c)| (c - p).powi(2))
                    .sum::<f64>()
                    / mag.len() as f64;
                spectral_flux.push(flux);
            } else {
                spectral_flux.push(0.0);
            }
            prev_mag = Some(mag.clone());

            // Spectral rolloff: frequency below which 85% of energy is contained
            let total_energy: f64 = mag.iter().copied().sum();
            let threshold = 0.85 * total_energy;
            let mut cumulative = 0.0;
            let mut rolloff_freq = 0.0;
            for (m, f) in mag.iter().zip(freq_bins.iter()) {
                cumulative += *m;
                if cumulative >= threshold {
                    rolloff_freq = *f;
                    break;
                }
            }
            spectral_rolloff.push(rolloff_freq / sr_half);

            // Compute RMS and zero crossing on corresponding time domain window
            let start = frame_idx * hop;
            let end = start + window_size;
            
            // Create a padded buffer if needed
            let padded;
            let window = if end <= audio.len() {
                &audio[start..end]
            } else {
                // If the window extends beyond the audio length, pad with zeros
                padded = {
                    let mut v = Vec::with_capacity(window_size);
                    v.extend_from_slice(&audio[start..]);
                    v.resize(window_size, 0.0);
                    v
                };
                &padded[..]
            };

            // RMS energy
            let energy: f64 = window
                .iter()
                .map(|v| (*v as f64) * (*v as f64))
                .sum();
            rms_energy.push((energy / (window_size as f64)).sqrt());

            // Zero crossing rate
            let mut zc = 0;
            let mut prev_sample = window[0];
            for &sample in &window[1..] {
                if (sample >= 0.0 && prev_sample < 0.0)
                    || (sample < 0.0 && prev_sample >= 0.0)
                {
                    zc += 1;
                }
                prev_sample = sample;
            }
            zero_crossing_rate.push(zc as f64 / (window_size as f64));

            // Onset envelope: use spectral flux (already computed) as a proxy
            let onset_value = *spectral_flux.last().unwrap_or(&0.0);
            onset_env.push(onset_value);
        }

        // Causal fixed transforms (FEATURE_VERSION 1). These replace the
        // old per-file min-max normalization, which was impossible to
        // reproduce at runtime (the browser cannot see the whole file
        // before playing) and made training inputs depend on dataset
        // composition. Fixed transforms are identical for any input and
        // require no lookahead.
        Self::causal_transform_in_place(&mut spectral_flux);
        Self::causal_transform_in_place(&mut rms_energy);
        Self::causal_transform_in_place(&mut onset_env);
        let mut base = vec![
            spectral_centroid,
            spectral_flux,
            rms_energy,
            zero_crossing_rate,
            onset_env,
            spectral_rolloff,
        ];

        // Optional delta features
        if self.include_delta {
            let mut deltas: Vec<Vec<f64>> = base.iter().map(|s| Self::delta(s)).collect();
            for d in deltas.iter_mut() {
                Self::normalise_in_place(d);
            }
            base.extend(deltas);
        }

        // Optional delta-delta features
        if self.include_delta_delta {
            // If include_delta is false, we compute deltas from the base features.
            let source: Vec<Vec<f64>> = if self.include_delta {
                // base currently contains [base..., deltas...]
                // Delta-delta should be computed from the delta series.
                base[6..12].to_vec()
            } else {
                base[0..6].iter().map(|s| Self::delta(s)).collect()
            };

            let mut dd: Vec<Vec<f64>> = source.iter().map(|s| Self::delta(s)).collect();
            for d in dd.iter_mut() {
                Self::normalise_in_place(d);
            }
            base.extend(dd);
        }

        base
    }

    /// Compute a sliding window of flattened features.  The result has
    /// shape `(n_windows, n_features_per_frame × window_frames)`.  If
    /// there are fewer frames than `window_frames` the last frame is
    /// repeated.
    ///
    /// Layout is FRAME-MAJOR (FEATURE_VERSION 1):
    ///   [f0(t0), f1(t0), ..., f5(t0), f0(t1), f1(t1), ..., f5(t_{T-1})]
    /// i.e. all six features of frame t0, then all six of frame t1, etc.
    /// This matches the browser's natural per-frame push order and the
    /// Python mirror's `window.T.flatten()`.
    pub fn extract_windowed_features(
        &self,
        audio: &[f32],
        window_frames: usize,
    ) -> Vec<Vec<f64>> {
        log::debug!("[DEBUG] extract_windowed_features: audio.len()={}, window_frames={}", audio.len(), window_frames);
        self.feature_windows(self.extract_features(audio), window_frames)
    }

    /// Pitch-class magnitudes for the reprise lesson, one vector per FFT frame.
    pub fn extract_reprise_chroma(&self, audio: &[f32]) -> Vec<[f64; 12]> {
        let hz_per_bin = self.sr as f64 / self.n_fft as f64;
        self.stft_magnitude(audio)
            .iter()
            .map(|spectrum| reprise_chroma(spectrum, hz_per_bin))
            .collect()
    }

    /// Reuse the same transform for the newest causal band envelope and the
    /// existing model feature window. Band edges are in Hz, low-inclusive.
    pub(crate) fn extract_windows_and_spectrum_cues(
        &self,
        audio: &[f32],
        window_frames: usize,
    ) -> (Vec<Vec<f64>>, [f64; 6], [f64; 12], [f64; CYCLE_ENVELOPE_COUNT]) {
        let frames = self.stft_magnitude(audio);
        let (band_envelopes, cycle_envelopes) = frames.last().map_or(
            ([0.0; 6], [0.0; CYCLE_ENVELOPE_COUNT]),
            |spectrum| spectrum_envelopes(spectrum, self.sr, self.n_fft),
        );
        let chroma = frames.last().map_or([0.0; 12], |spectrum| {
            reprise_chroma(spectrum, self.sr as f64 / self.n_fft as f64)
        });
        let features = self.features_from_spectra(audio, frames);
        (
            self.feature_windows(features, window_frames),
            band_envelopes,
            chroma,
            cycle_envelopes,
        )
    }

    fn feature_windows(&self, features: Vec<Vec<f64>>, window_frames: usize) -> Vec<Vec<f64>> {
        log::debug!("[DEBUG] extract_features returned: n_features={}, n_frames={}", features.len(), if features.is_empty() { 0 } else { features[0].len() });
        let n_features = features.len();
        let n_frames = if features.is_empty() { 0 } else { features[0].len() };

        let mut windows: Vec<Vec<f64>> = Vec::new();
        if n_frames == 0 {
            return windows;
        }

        // If the audio is shorter than one full window, pad by repeating the last frame.
        if n_frames < window_frames {
            let mut padded: Vec<f64> = Vec::with_capacity(n_features * window_frames);
            for i in 0..window_frames {
                let idx = if i < n_frames { i } else { n_frames - 1 };
                for f in 0..n_features {
                    padded.push(features[f][idx]);
                }
            }
            windows.push(padded);
            return windows;
        }

        for start in 0..=(n_frames - window_frames) {
            let mut window: Vec<f64> = Vec::with_capacity(n_features * window_frames);
            for i in 0..window_frames {
                for f in 0..n_features {
                    window.push(features[f][start + i]);
                }
            }
            windows.push(window);
        }

        windows
    }

    /// First-difference delta.
    fn delta(series: &[f64]) -> Vec<f64> {
        if series.is_empty() {
            return vec![];
        }
        let mut d = vec![0.0; series.len()];
        for i in 1..series.len() {
            d[i] = series[i] - series[i - 1];
        }
        d
    }

    /// Compute the magnitude spectrum for each frame.  Returns a
    /// vector of length equal to the number of frames, where each
    /// inner vector contains `n_fft/2 + 1` magnitude values.  A
    /// Hann window is applied to each frame prior to the FFT.
    fn stft_magnitude(&self, audio: &[f32]) -> Vec<Vec<f64>> {
        let fft_size = self.n_fft;
        let hop = self.hop_length;
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(fft_size);
        let mut window: Vec<f64> = (0..fft_size)
            .map(|n| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / (fft_size as f64)).cos())
            .collect();
        // Normalise the Hann window so that its RMS is 1.  This makes
        // the magnitude comparable to the Python implementation.
        let rms: f64 = window.iter().map(|v| v * v).sum::<f64>() / (fft_size as f64);
        let norm_factor = (1.0 / rms.sqrt()) as f64;
        for w in window.iter_mut() {
            *w *= norm_factor;
        }

        let mut frames: Vec<Vec<f64>> = Vec::new();
        let n_frames = if audio.len() > fft_size {
            (audio.len() - fft_size) / hop + 1
        } else {
            1
        };
        // Temporary buffers for FFT input and output
        let mut input: Vec<FFTComplex<f64>> = vec![FFTComplex::new(0.0, 0.0); fft_size];
        let mut output = input.clone();
        for frame_idx in 0..n_frames {
            let start = frame_idx * hop;
            // Prepare input buffer with windowed samples
            for i in 0..fft_size {
                let sample = if start + i < audio.len() {
                    audio[start + i] as f64
                } else {
                    0.0
                };
                input[i] = FFTComplex::new(sample * window[i], 0.0);
            }
            // Perform FFT in place
            output.copy_from_slice(&input);
            fft.process(&mut output);
            // Compute magnitude spectrum (up to Nyquist)
            let mut mag: Vec<f64> = Vec::with_capacity(fft_size / 2 + 1);
            for c in &output[..fft_size / 2 + 1] {
                mag.push((c.re * c.re + c.im * c.im).sqrt());
            }
            frames.push(mag);
        }
        frames
    }

    /// Normalise a vector of values to the range [0, 1].  The minimum
    /// and maximum values are computed from the data.  If all
    /// elements are equal, the vector is left unchanged.
    fn normalise_in_place(vec: &mut Vec<f64>) {
        if vec.is_empty() {
            return;
        }
        let min = vec.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = vec.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let range = max - min;
        if range > 0.0 {
            for v in vec.iter_mut() {
                *v = (*v - min) / range;
            }
        }
    }

    /// Causal fixed transform applied to non-negative energy-like
    /// features (flux, rms, onset). Replaces per-file min-max
    /// normalization: this needs no lookahead and no dataset statistics,
    /// so training-time and runtime-time values agree by construction.
    ///
    /// x' = log1p(k·x) / log1p(k) with k = 100 — compresses the wide
    /// dynamic range of raw energies into roughly [0, 1] while keeping
    /// zero mapped to zero.
    fn causal_transform_in_place(vec: &mut Vec<f64>) {
        for v in vec.iter_mut() {
            *v = compress_energy(*v);
        }
    }
}

/// Existing features/2 compression; keep its arithmetic and legacy output.
pub(crate) fn compress_energy(value: f64) -> f64 {
    const K: f64 = 100.0;
    if value > 0.0 {
        (1.0 + K * value).ln() / (1.0 + K).ln()
    } else {
        0.0
    }
}

/// Allocate each one-sided FFT bin exactly once. With an RMS-normalized Hann
/// window, the squared timing amplitudes sum to the windowed mean square by
/// Parseval. DC and (for even FFT length) Nyquist have no conjugate partner.
/// The interior six values retain the previous patch-bay normalization.
fn spectrum_envelopes(
    spectrum: &[f64],
    sample_rate: usize,
    n_fft: usize,
) -> ([f64; 6], [f64; CYCLE_ENVELOPE_COUNT]) {
    let mut power = [0.0; CYCLE_ENVELOPE_COUNT];
    for (bin, &magnitude) in spectrum.iter().enumerate() {
        let hz = bin as f64 * sample_rate as f64 / n_fft as f64;
        let band = CYCLE_ENVELOPE_EDGES_HZ.partition_point(|edge| hz >= *edge);
        let endpoint = bin == 0 || (n_fft % 2 == 0 && bin == n_fft / 2);
        let magnitude_squared = magnitude * magnitude;
        power[band] += if endpoint { 0.5 * magnitude_squared } else { magnitude_squared };
    }
    let legacy = std::array::from_fn(|i| power[i + 1].sqrt() / n_fft as f64);
    let timing = power.map(|p| (2.0 * p).sqrt() / n_fft as f64);
    (legacy, timing)
}

/// The offline and live reprise paths use the same spectrum-to-chroma transform.
fn reprise_chroma(spectrum: &[f64], hz_per_bin: f64) -> [f64; 12] {
    let mut chroma = [0.0; 12];
    for (bin, &magnitude) in spectrum.iter().enumerate() {
        let hz = bin as f64 * hz_per_bin;
        if (110.0..=1800.0).contains(&hz) {
            let midi = (69.0 + 12.0 * (hz / 440.0).log2()).round() as i32;
            chroma[midi.rem_euclid(12) as usize] += magnitude;
        }
    }
    let norm = chroma.iter().map(|value| value * value).sum::<f64>().sqrt();
    if norm > 0.0 {
        chroma.iter_mut().for_each(|value| *value /= norm);
    }
    chroma
}

#[cfg(test)]
mod reprise_chroma_tests {
    use super::reprise_chroma;

    #[test]
    fn chroma_combines_octaves_and_normalizes() {
        let mut spectrum = [0.0; 100];
        spectrum[44] = 2.0;
        spectrum[88] = 1.0;
        spectrum[66] = 4.0;
        let chroma = reprise_chroma(&spectrum, 10.0);
        assert_eq!(chroma[9], 0.6);
        assert_eq!(chroma[4], 0.8);
        assert_eq!(reprise_chroma(&[0.0; 100], 10.0), [0.0; 12]);
    }
}

#[cfg(test)]
mod cycle_envelope_tests {
    use super::*;

    #[test]
    fn timing_envelopes_partition_full_one_sided_power_and_preserve_legacy_bands() {
        let n_fft = 4096;
        let sr = 48_000;
        let spectrum: Vec<f64> = (0..=n_fft/2).map(|k| (k % 13) as f64 + 1.0).collect();
        let (legacy, timing) = spectrum_envelopes(&spectrum, sr, n_fft);
        let expected = spectrum.iter().enumerate().map(|(k, a)| {
            let weight = if k == 0 || k == n_fft/2 { 1.0 } else { 2.0 };
            weight * a * a / (n_fft as f64).powi(2)
        }).sum::<f64>();
        let got = timing.iter().map(|a| a*a).sum::<f64>();
        assert!((got-expected).abs() < 1e-12);
        assert!(timing[0] > 0.0 && timing[7] > 0.0);
        let edges = CYCLE_ENVELOPE_EDGES_HZ;
        let mut old_power = [0.0_f64; 6];
        for (bin, &magnitude) in spectrum.iter().enumerate() {
            let hz = bin as f64 * sr as f64 / n_fft as f64;
            if let Some(band) = edges.windows(2).position(|e| hz >= e[0] && hz < e[1]) {
                old_power[band] += magnitude*magnitude;
            }
        }
        assert_eq!(legacy,old_power.map(|p| p.sqrt()/n_fft as f64));
    }

    #[test]
    fn dc_and_nyquist_are_not_doubled() {
        let mut spectrum = vec![0.0; 2049];
        spectrum[0] = 4096.0;
        spectrum[2048] = 8192.0;
        let (_, timing) = spectrum_envelopes(&spectrum, 48_000, 4096);
        assert_eq!(timing,[1.0,0.0,0.0,0.0,0.0,0.0,0.0,2.0]);
    }
}
