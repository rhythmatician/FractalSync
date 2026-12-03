// Binding/parity check against a compiled Node-target WASM package.
// All inputs and expected DSP results come from the native Rust replay.
// This script owns transport, comparisons and timing, never a DSP mirror.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const { createHash } = require("node:crypto");
const { performance } = require("node:perf_hooks");

const packagePath = process.argv[2];
const replayPath = process.argv[3];
if (!packagePath || !replayPath) {
  throw new Error("Usage: node scripts/check_analytic_band_wasm.cjs <node-wasm-package.js> <native-replay.json> [--timings]");
}
const { AnalyticBand } = require(path.resolve(packagePath));
assert.equal(typeof AnalyticBand, "function", "build with experimental-analytic-band");
const replay = JSON.parse(fs.readFileSync(replayPath, "utf8"));
assert.equal(replay.schema, "analytic-band-replay/1");
assert.ok(replay.cases.length > 0, "native replay must contain cases");

let maxNumericDifference = 0;
let maxComplexDifference = 0;
let comparedSamples = 0;
let operationCount = 0;
let bigintSamplesAboveSafeInteger = 0;
const maxSafeInteger = BigInt(Number.MAX_SAFE_INTEGER);
const absoluteTolerance = 2e-10;
const relativeTolerance = 2e-10;

function sha256(file) {
  return createHash("sha256").update(fs.readFileSync(file)).digest("hex");
}

function normalize(value) {
  if (typeof value === "bigint") return value.toString();
  if (Array.isArray(value)) return value.map(normalize);
  if (value !== null && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, normalize(item)]));
  }
  return value;
}

function compare(actual, expected, label) {
  if (typeof expected === "number") {
    assert.equal(typeof actual, "number", label);
    assert.ok(Number.isFinite(actual), `${label}: finite output required`);
    const difference = Math.abs(actual - expected);
    maxNumericDifference = Math.max(maxNumericDifference, difference);
    const tolerance = absoluteTolerance + relativeTolerance * Math.abs(expected);
    assert.ok(difference <= tolerance, `${label}: ${actual} != ${expected}; difference ${difference}`);
  } else if (Array.isArray(expected)) {
    assert.ok(Array.isArray(actual), label);
    assert.equal(actual.length, expected.length, `${label}.length`);
    expected.forEach((item, index) => compare(actual[index], item, `${label}[${index}]`));
  } else if (expected !== null && typeof expected === "object") {
    assert.ok(actual !== null && typeof actual === "object", label);
    assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort(), `${label} keys`);
    for (const key of Object.keys(expected)) compare(actual[key], expected[key], `${label}.${key}`);
  } else {
    assert.equal(actual, expected, label);
  }
}

function checkDiagnosticsTypes(diagnostics) {
  for (const key of ["stream_epoch", "samples_since_reset", "startup_samples"]) {
    assert.equal(typeof diagnostics[key], "bigint", `${key} must retain its u64 identity`);
  }
  for (const key of ["phase_origin_source_frame", "next_source_frame"]) {
    assert.ok(diagnostics[key] === null || typeof diagnostics[key] === "bigint", key);
  }
}

function execute(band, operation) {
  try {
    let samples;
    if (operation.op === "ingest") {
      samples = band.ingest(
        Float64Array.from(operation.samples),
        operation.source_sample_rate,
        BigInt(operation.source_start_frame),
      );
      for (const sample of samples) {
        for (const key of ["source_sample_index", "stream_epoch", "phase_origin_source_frame"]) {
          assert.equal(typeof sample[key], "bigint", key);
        }
        if (sample.source_sample_index > maxSafeInteger) bigintSamplesAboveSafeInteger += 1;
      }
    } else if (operation.op === "reset") {
      band.reset();
    } else if (operation.op === "reconfigure") {
      band.reconfigure(JSON.stringify(operation.config));
    } else {
      throw new Error(`Unknown replay operation ${operation.op}`);
    }
    const diagnostics = band.diagnostics();
    checkDiagnosticsTypes(diagnostics);
    return { ok: true, ...(samples === undefined ? {} : { samples }), diagnostics };
  } catch (error) {
    // Assertion failures in this checker are not domain failures to compare.
    if (error instanceof assert.AssertionError) throw error;
    const diagnostics = band.diagnostics();
    checkDiagnosticsTypes(diagnostics);
    return { ok: false, error: String(error), diagnostics };
  }
}

for (const testCase of replay.cases) {
  const band = new AnalyticBand(JSON.stringify(testCase.config));
  try {
    assert.equal(band.version, replay.version);
    assert.deepEqual(band.config(), testCase.config, `${testCase.name} config round trip`);
    const initialDiagnostics = band.diagnostics();
    checkDiagnosticsTypes(initialDiagnostics);
    compare(normalize(initialDiagnostics), testCase.initial_diagnostics, `${testCase.name}.initial_diagnostics`);
    for (const [index, operation] of testCase.operations.entries()) {
      const actual = execute(band, operation);
      const expected = operation.expected;
      compare(normalize(actual), expected, `${testCase.name}.operations[${index}]`);
      if (actual.ok && actual.samples) {
        comparedSamples += actual.samples.length;
        actual.samples.forEach((sample, sampleIndex) => {
          const reference = expected.samples[sampleIndex];
          maxComplexDifference = Math.max(
            maxComplexDifference,
            Math.hypot(sample.re - reference.re, sample.im - reference.im),
          );
        });
      }
      operationCount += 1;
    }
  } finally {
    band.free();
  }
}
assert.ok(bigintSamplesAboveSafeInteger > 0, "fixture must exercise source indices above 2^53");

// JavaScript may provide values that a native u64/u32 API cannot express.
// Verify that binding conversion rejects them instead of wrapping/truncating.
const transport = new AnalyticBand(JSON.stringify(replay.cases[0].config));
let checkedTransportRejections = 0;
try {
  const sourceRate = replay.cases[0].config.source_sample_rate;
  transport.ingest(Float64Array.of(0), sourceRate, 0n);
  const before = normalize(transport.diagnostics());
  for (const badStart of [0, "0", -1n, 1n << 64n]) {
    assert.throws(() => transport.ingest(Float64Array.of(0), sourceRate, badStart), /source_start/);
    assert.deepEqual(normalize(transport.diagnostics()), before);
    checkedTransportRejections += 1;
  }
  for (const badRate of [-1, sourceRate + 0.5, NaN, Infinity, 2 ** 32]) {
    assert.throws(() => transport.ingest(Float64Array.of(0), badRate, 1n), /source_rate/);
    assert.deepEqual(normalize(transport.diagnostics()), before);
    checkedTransportRejections += 1;
  }
  // Zero is representable by u32; delegate its domain meaning to Rust.
  assert.throws(() => transport.ingest(Float64Array.of(0), 0, 1n), /source rate/);
  assert.deepEqual(normalize(transport.diagnostics()), before);
  checkedTransportRejections += 1;
  assert.deepEqual(transport.ingest(new Float64Array(), 0, 999n), []);
  assert.deepEqual(normalize(transport.diagnostics()), before);
  assert.throws(() => transport.reconfigure("{"));
  assert.deepEqual(normalize(transport.diagnostics()), before);
  checkedTransportRejections += 1;
} finally {
  transport.free();
}

const timings = [];
if (process.argv.includes("--timings")) {
  assert.ok(replay.benchmarks?.length > 0, "native replay must include benchmark input records");
  for (const benchmark of replay.benchmarks) {
    const input = Float64Array.from(benchmark.samples);
    const blocks = [];
    for (let offset = 0, block = 0; offset < input.length; block += 1) {
      const length = benchmark.chunk_sizes[block % benchmark.chunk_sizes.length];
      assert.ok(Number.isInteger(length) && length > 0);
      const end = Math.min(input.length, offset + length);
      blocks.push({ values: input.subarray(offset, end), start: BigInt(offset) });
      offset = end;
    }
    const repetitions = [];
    let outputCount = 0;
    let checksum = 0;
    for (let repeat = -1; repeat < 7; repeat += 1) {
      const band = new AnalyticBand(JSON.stringify(benchmark.config));
      try {
        let count = 0;
        let sum = 0;
        const started = performance.now();
        for (const block of blocks) {
          const output = band.ingest(block.values, benchmark.config.source_sample_rate, block.start);
          count += output.length;
          for (const sample of output) sum += sample.re + sample.im;
        }
        const elapsedMs = performance.now() - started;
        if (repeat >= 0) repetitions.push(elapsedMs * 1e6 / input.length);
        if (repeat === -1) {
          outputCount = count;
          checksum = sum;
        } else {
          assert.equal(count, outputCount);
          assert.equal(sum, checksum);
        }
      } finally {
        band.free();
      }
    }
    const sorted = [...repetitions].sort((a, b) => a - b);
    const nativeRows = replay.native_benchmarks.filter(row => row.name === benchmark.name);
    assert.equal(nativeRows.length, 2, `${benchmark.name}: both native allocation paths required`);
    let nativeChecksumDifference = 0;
    for (const native of nativeRows) {
      assert.equal(input.length, native.input_samples, `${benchmark.name}: native input count`);
      assert.equal(outputCount, native.output_samples, `${benchmark.name}: native output count`);
      const difference = Math.abs(checksum - native.checksum);
      const tolerance = 2 * outputCount * absoluteTolerance + relativeTolerance * Math.abs(native.checksum);
      assert.ok(difference <= tolerance, `${benchmark.name}: native/WASM checksum difference ${difference}`);
      nativeChecksumDifference = Math.max(nativeChecksumDifference, difference);
    }
    timings.push({
      name: benchmark.name,
      input_samples: input.length,
      output_samples: outputCount,
      checksum,
      native_checksum_difference: nativeChecksumDifference,
      ns_per_input_sample: repetitions,
      median_ns_per_input_sample: sorted[Math.floor(sorted.length / 2)],
    });
  }
}

console.log(JSON.stringify({
  schema: "analytic-band-wasm-check/1",
  version: replay.version,
  node: process.version,
  platform: process.platform,
  architecture: process.arch,
  cpu: os.cpus()[0]?.model ?? "unknown",
  wasm_sha256: sha256(path.resolve(packagePath).replace(/\.js$/, "_bg.wasm")),
  native_replay_sha256: sha256(path.resolve(replayPath)),
  source_sha256: Object.fromEntries([
    "Cargo.lock",
    "runtime-core/src/analytic_band.rs",
    "runtime-core/examples/analytic_band_replay.rs",
    "wasm-orbit/src/analytic_band.rs",
    "scripts/check_analytic_band_wasm.cjs",
  ].map(file => [file, sha256(path.resolve(__dirname, "..", file))])),
  cases: replay.cases.length,
  operations: operationCount,
  compared_samples: comparedSamples,
  samples_above_js_safe_integer: bigintSamplesAboveSafeInteger,
  transport_rejections: checkedTransportRejections,
  max_numeric_difference: maxNumericDifference,
  max_complex_difference: maxComplexDifference,
  numeric_tolerance: { absolute: absoluteTolerance, relative: relativeTolerance },
  timing_scope: "Node compiled-WASM ingest: PCM copy, Rust DSP, result serialization and checksum; excludes construction and source decoding",
  timings,
}, null, 2));
