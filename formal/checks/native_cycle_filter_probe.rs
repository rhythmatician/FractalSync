// Offline research harness, appended to an unchanged copy of cycle_bank.rs.
// Build/run through run_native_cycle_filter_probe.py. No runtime import path.
// The wrapper also generates native_filter_prefix and native_cached_lowpass
// from exact canonical source blocks, so this harness owns no IIR recurrence.

use std::hint::black_box;
use std::io::{self, Read};
use std::time::Instant;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeProbeCase {
    name: String,
    fs: f64,
    fc: f64,
    q: f64,
    samples: Vec<f64>,
    #[serde(default)]
    sos: Vec<[f64; 6]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeBenchmark {
    name: String,
    fs: f64,
    fc: f64,
    q: f64,
    samples: Vec<f64>,
    fir_taps: Vec<f64>,
    decimation: usize,
    repeats: usize,
    passes: usize,
    #[serde(default)]
    sos: Vec<[f64; 6]>,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct NativeProbeRequest {
    #[serde(default)]
    cases: Vec<NativeProbeCase>,
    #[serde(default)]
    benchmarks: Vec<NativeBenchmark>,
}

fn native_setup(fs: f64, fc: f64, q: f64) -> Result<(CycleBankConfig, Vec<ScaleState>), String> {
    if !fs.is_finite() || !fc.is_finite() || !q.is_finite()
        || fs <= 0.0 || fc <= 0.0 || fc >= 0.5 * fs || q <= 0.0
    {
        return Err("fs/fc/q must be finite and positive, with fc < fs/2".to_owned());
    }
    let mut cfg = CycleBankConfig::default();
    cfg.f_min_hz = fc;
    cfg.f_max_hz = fc;
    cfg.q_cycles = q;
    let grid = build_grid(&cfg, 1.0 / fs);
    if grid.len() != 1 {
        return Err("single-scale research setup did not produce one scale".to_owned());
    }
    // The wider validity interval allows IF calibration around this one scale.
    // No ridge/tracker API is involved; this is private primitive instrumentation.
    cfg.f_min_hz = 1.0e-9;
    cfg.f_max_hz = 0.5 * fs;
    Ok((cfg, grid))
}

fn native_case(case: NativeProbeCase) -> Result<serde_json::Value, String> {
    if case.samples.iter().any(|x| !x.is_finite()) {
        return Err("samples must be finite".to_owned());
    }
    let (cfg, mut grid) = native_setup(case.fs, case.fc, case.q)?;
    let mut prefix_grid = grid.clone();
    let mut cached = [Complex64::new(0.0, 0.0); ANALYTIC_STAGES];
    let mut raw_output = Vec::with_capacity(case.samples.len());
    let mut prefix_difference: f64 = 0.0;
    let mut cached_difference: f64 = 0.0;
    native_validate_sos(&case.sos)?;
    let mut sos_state = vec![[Complex64::new(0.0, 0.0); 2]; case.sos.len()];
    let mut sos_output = Vec::new();
    for x in case.samples {
        step_grid(&mut grid, x, 1.0 / case.fs, &cfg);
        native_filter_prefix(&mut prefix_grid, x, 1.0 / case.fs, &cfg);
        let mixed = Complex64::from_polar(1.0, -grid[0].demod_phase) * x;
        let cached_output = native_cached_lowpass(&mut cached, grid[0].rho, mixed);
        let output = grid[0].output();
        prefix_difference = prefix_difference.max((output - prefix_grid[0].output()).norm());
        cached_difference = cached_difference.max((output - cached_output).norm());
        raw_output.push([output.re, output.im]);
        if !case.sos.is_empty() {
            let y = native_sos_step(&mut sos_state, &case.sos, mixed);
            sos_output.push([y.re, y.im]);
        }
    }
    Ok(serde_json::json!({
        "name": case.name,
        "fs": case.fs,
        "fc": case.fc,
        "q": case.q,
        "rho": grid[0].rho,
        "raw_output": raw_output,
        "experimental_sos_output": sos_output,
        "max_filter_prefix_difference": prefix_difference,
        "max_cached_lowpass_difference": cached_difference,
        "last_calibration_frequency_hz": grid[0].calibration_frequency_hz,
        "first_tick_demodulator_phase_rad": TAU * case.fc / case.fs,
        "normalization": "raw actual step_grid coefficients; multiply by 2 exp(+i 2 pi fc/fs) for input samples at n/fs"
    }))
}

fn native_validate_sos(sos: &[[f64; 6]]) -> Result<(), String> {
    if sos.iter().any(|s| s[3] != 1.0 || s.iter().any(|x| !x.is_finite())) {
        return Err("experimental SOS requires finite coefficients and a0 exactly one".to_owned());
    }
    Ok(())
}

// Experimental comparison kernel only. This is not CycleBank's implementation.
// It implements ordinary complex direct-form-II-transposed SOS with real taps.
fn native_sos_step(state: &mut [[Complex64; 2]], sos: &[[f64; 6]], mut x: Complex64) -> Complex64 {
    for (z, s) in state.iter_mut().zip(sos) {
        let y = s[0] * x + z[0];
        z[0] = s[1] * x - s[4] * y + z[1];
        z[1] = s[2] * x - s[5] * y;
        x = y;
    }
    x
}

fn native_timings(mut samples: Vec<f64>) -> serde_json::Value {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    serde_json::json!({
        "min_ns_per_input_sample": samples[0],
        "p10_ns_per_input_sample": samples[(n - 1) / 10],
        "median_ns_per_input_sample": samples[n / 2],
        "sorted_ns_per_input_sample": samples,
    })
}

// Output-only direct FIR dot products. x is precomputed complex baseband.
// Only full-support outputs are timed, normalized by outputs * decimation.
fn native_fir_sum(x: &[Complex64], h: &[f64], stride: usize, symmetric: bool) -> Complex64 {
    let mut sum = Complex64::new(0.0, 0.0);
    let first = (h.len() - 1).div_ceil(stride) * stride;
    for n in (first..x.len()).step_by(stride) {
        let mut y = Complex64::new(0.0, 0.0);
        if symmetric {
            let half = h.len() / 2;
            for k in 0..half {
                y += (x[n - k] + x[n - (h.len() - 1 - k)]) * h[k];
            }
            if h.len() % 2 == 1 {
                y += x[n - half] * h[half];
            }
        } else {
            for (k, &coefficient) in h.iter().enumerate() {
                y += x[n - k] * coefficient;
            }
        }
        sum += y;
    }
    sum
}

fn native_benchmark(bench: NativeBenchmark) -> Result<serde_json::Value, String> {
    if bench.repeats < 3 || bench.passes == 0 || bench.decimation == 0
        || bench.fir_taps.is_empty() || bench.samples.len() <= bench.fir_taps.len()
        || bench.samples.iter().chain(&bench.fir_taps).any(|x| !x.is_finite())
    {
        return Err("benchmark requires >=3 repeats, positive passes/stride, finite samples/taps and samples longer than taps".to_owned());
    }
    let symmetry_error = bench.fir_taps.iter().zip(bench.fir_taps.iter().rev())
        .map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    if symmetry_error > 1.0e-14 {
        return Err("symmetric benchmark requires symmetric FIR taps".to_owned());
    }
    let (cfg, initial_grid) = native_setup(bench.fs, bench.fc, bench.q)?;
    let rho = black_box(initial_grid[0].rho);
    native_validate_sos(&bench.sos)?;
    let complex_input: Vec<Complex64> = bench.samples.iter().enumerate()
        .map(|(n, &x)| Complex64::from_polar(x, -TAU * bench.fc * (n + 1) as f64 / bench.fs))
        .collect();
    let n_input = bench.samples.len();
    let first = (bench.fir_taps.len() - 1).div_ceil(bench.decimation) * bench.decimation;
    let fir_outputs = (n_input - 1 - first) / bench.decimation + 1;
    let direct_checksum = native_fir_sum(&complex_input, &bench.fir_taps, bench.decimation, false);
    let symmetric_checksum = native_fir_sum(&complex_input, &bench.fir_taps, bench.decimation, true);
    let mut full = Vec::new();
    let mut prefix = Vec::new();
    let mut cached = Vec::new();
    let mut direct_fir = Vec::new();
    let mut symmetric_fir = Vec::new();
    let mut experimental_sos = Vec::new();
    // One untimed result per algorithm warms code/data before collecting repeats.
    for repetition in 0..=bench.repeats {
        let mut grid = initial_grid.clone();
        let start = Instant::now();
        for _ in 0..bench.passes {
            for &x in black_box(&bench.samples) {
                step_grid(&mut grid, x, 1.0 / bench.fs, &cfg);
            }
        }
        black_box(grid[0].output());
        let full_ns = start.elapsed().as_secs_f64() * 1.0e9 / (n_input * bench.passes) as f64;

        let mut grid = initial_grid.clone();
        let start = Instant::now();
        for _ in 0..bench.passes {
            for &x in black_box(&bench.samples) {
                native_filter_prefix(&mut grid, x, 1.0 / bench.fs, &cfg);
            }
        }
        black_box(grid[0].output());
        let prefix_ns = start.elapsed().as_secs_f64() * 1.0e9 / (n_input * bench.passes) as f64;

        let mut state = [Complex64::new(0.0, 0.0); ANALYTIC_STAGES];
        let start = Instant::now();
        for _ in 0..bench.passes {
            for &x in black_box(&complex_input) {
                native_cached_lowpass(&mut state, rho, x);
            }
        }
        black_box(state);
        let cached_ns = start.elapsed().as_secs_f64() * 1.0e9 / (n_input * bench.passes) as f64;

        let start = Instant::now();
        for _ in 0..bench.passes {
            black_box(native_fir_sum(black_box(&complex_input), black_box(&bench.fir_taps), bench.decimation, false));
        }
        let direct_ns = start.elapsed().as_secs_f64() * 1.0e9 / (fir_outputs * bench.decimation * bench.passes) as f64;
        let start = Instant::now();
        for _ in 0..bench.passes {
            black_box(native_fir_sum(black_box(&complex_input), black_box(&bench.fir_taps), bench.decimation, true));
        }
        let symmetric_ns = start.elapsed().as_secs_f64() * 1.0e9 / (fir_outputs * bench.decimation * bench.passes) as f64;

        let mut sos_state = vec![[Complex64::new(0.0, 0.0); 2]; bench.sos.len()];
        let sos = black_box(&bench.sos);
        let start = Instant::now();
        if !bench.sos.is_empty() {
            for _ in 0..bench.passes {
                for &x in black_box(&complex_input) {
                    native_sos_step(&mut sos_state, sos, x);
                }
            }
            black_box(sos_state);
        }
        let sos_ns = start.elapsed().as_secs_f64() * 1.0e9 / (n_input * bench.passes) as f64;

        if repetition > 0 {
            full.push(full_ns);
            prefix.push(prefix_ns);
            cached.push(cached_ns);
            direct_fir.push(direct_ns);
            symmetric_fir.push(symmetric_ns);
            if !bench.sos.is_empty() {
                experimental_sos.push(sos_ns);
            }
        }
    }
    Ok(serde_json::json!({
        "name": bench.name,
        "fs": bench.fs,
        "fc": bench.fc,
        "q": bench.q,
        "input_samples": n_input,
        "fir_taps": bench.fir_taps.len(),
        "decimation": bench.decimation,
        "fir_steady_outputs_per_pass": fir_outputs,
        "repeats": bench.repeats,
        "passes": bench.passes,
        "fir_coefficient_symmetry_error": symmetry_error,
        "fir_direct_checksum": [direct_checksum.re, direct_checksum.im],
        "fir_symmetric_checksum": [symmetric_checksum.re, symmetric_checksum.im],
        "fir_direct_symmetric_checksum_difference": (direct_checksum - symmetric_checksum).norm(),
        "experimental_sos_sections": bench.sos.len(),
        "full_step_grid": native_timings(full),
        "canonical_filter_prefix": native_timings(prefix),
        "cached_iir_lowpass": native_timings(cached),
        "output_only_fir_lowpass": native_timings(direct_fir),
        "symmetric_output_only_fir_lowpass": native_timings(symmetric_fir),
        "experimental_sos_lowpass": if experimental_sos.is_empty() { serde_json::Value::Null } else { native_timings(experimental_sos) },
        "scope": "one scale on native host; lowpass kernels share precomputed complex inputs and exclude mixing; full step_grid includes IF/calibration but excludes ridge/tracker and scale_measurement; no browser/full-bank throughput claim"
    }))
}

pub fn research_probe_main() -> Result<(), Box<dyn std::error::Error>> {
    let mut text = String::new();
    io::stdin().read_to_string(&mut text)?;
    let request: NativeProbeRequest = serde_json::from_str(&text)?;
    let cases = request.cases.into_iter().map(native_case).collect::<Result<Vec<_>, _>>()?;
    let benchmarks = request.benchmarks.into_iter().map(native_benchmark).collect::<Result<Vec<_>, _>>()?;
    println!("{}", serde_json::json!({
        "metadata": {
            "cycle_bank_version": CYCLE_BANK_VERSION,
            "analytic_stages": ANALYTIC_STAGES,
            "canonical_source_sha256": env!("PROBE_CANONICAL_SHA256"),
            "cargo_lock_sha256": env!("PROBE_CARGO_LOCK_SHA256"),
            "canonical_filter_prefix_sha256": env!("PROBE_PREFIX_SHA256"),
            "cached_lowpass_source_block_sha256": env!("PROBE_LOWPASS_SHA256"),
            "rustc": env!("PROBE_RUSTC_VERSION"),
            "compile_profile": "release; opt-level=3; no target-cpu/native or fast-math override",
            "num_complex": "0.4.6",
            "serde": "1.0.228",
            "serde_json": "1.0.149 with float_roundtrip",
            "provenance": "temporary crate contains byte-preserved canonical source with appended instrumentation; prefix/lowpass extracted from source; production files unchanged"
        },
        "cases": cases,
        "benchmarks": benchmarks
    }));
    Ok(())
}
