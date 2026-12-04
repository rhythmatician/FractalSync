// Shared Node/browser transport check. Rust supplies PCM, configurations,
// operations and expected records. No signal generation or DSP lives here.

const sampleTolerance = 2e-9;
const identityFields = new Set([
  'source_sample_index', 'stream_epoch', 'phase_origin_source_frame',
  'next_source_frame', 'samples_since_reset', 'startup_samples',
]);

class CheckFailure extends Error {}
function check(condition, message) {
  if (!condition) throw new CheckFailure(message);
}

export function normalizeAnalyticBankRecord(value) {
  if (typeof value === 'bigint') return value.toString();
  if (Array.isArray(value)) return value.map(normalizeAnalyticBankRecord);
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, normalizeAnalyticBankRecord(item)]));
  }
  return value;
}

/** Diagnostic byte encoding for verifying the transported PCM, not DSP. */
export function analyticBankInputBytes(samples) {
  const bytes = new Uint8Array(samples.length * 8);
  const view = new DataView(bytes.buffer);
  samples.forEach((value, index) => view.setFloat64(index * 8, value, true));
  return bytes;
}

function exact(actual, expected, label) {
  if (Array.isArray(expected)) {
    check(Array.isArray(actual) && actual.length === expected.length, `${label}: array shape`);
    expected.forEach((item, index) => exact(actual[index], item, `${label}[${index}]`));
  } else if (expected !== null && typeof expected === 'object') {
    check(actual !== null && typeof actual === 'object', `${label}: object required`);
    const left = Object.keys(actual).sort();
    const right = Object.keys(expected).sort();
    check(JSON.stringify(left) === JSON.stringify(right), `${label}: record keys differ`);
    right.forEach(key => exact(actual[key], expected[key], `${label}.${key}`));
  } else {
    check(actual === expected, `${label}: ${String(actual)} != ${String(expected)}`);
  }
}

function mapStages(channel, map) {
  return {
    acoustic: map(channel.acoustic),
    modulation: channel.modulation.map(map),
  };
}

function stagePairs(left, right) {
  check(Array.isArray(left.modulation) && Array.isArray(right.modulation)
    && left.modulation.length === right.modulation.length, 'Modulation child count differs');
  return [
    ['acoustic', left.acoustic, right.acoustic],
    ...left.modulation.map((child, index) => [`modulation[${index}]`, child, right.modulation[index]]),
  ];
}

function checkIdentityTypes(value, label) {
  if (Array.isArray(value)) {
    value.forEach((item, index) => checkIdentityTypes(item, `${label}[${index}]`));
  } else if (value !== null && typeof value === 'object') {
    for (const [key, item] of Object.entries(value)) {
      if (identityFields.has(key)) {
        check(item === null || typeof item === 'bigint', `${label}.${key}: exact bigint required`);
        if (item !== null) check(item >= 0n, `${label}.${key}: nonnegative identity required`);
      } else {
        checkIdentityTypes(item, `${label}.${key}`);
      }
    }
  }
}

function inputBlocks(record, inputs) {
  const input = inputs.get(record.input);
  check(input !== undefined, `Unknown input ${record.input}`);
  const offset = record.offset ?? 0;
  const length = record.length ?? input.length - offset;
  check(Number.isSafeInteger(offset) && Number.isSafeInteger(length) && offset >= 0 && length >= 0 && offset + length <= input.length, 'Input slice bounds');
  const sizes = record.chunk_sizes;
  check(Array.isArray(sizes) && sizes.length > 0 && sizes.every(size => Number.isSafeInteger(size) && size > 0), 'Positive chunk sizes required');
  const origin = BigInt(record.source_start_frame ?? '0');
  const blocks = [];
  for (let consumed = 0, block = 0; consumed < length; block += 1) {
    const end = Math.min(length, consumed + sizes[block % sizes.length]);
    blocks.push({ samples: input.subarray(offset + consumed, offset + end), start: origin + BigInt(consumed) });
    consumed = end;
  }
  if (length === 0) blocks.push({ samples: new Float64Array(), start: origin });
  return { blocks, length };
}

function newStage(expected) {
  return {
    count: 0, history_ready_count: 0, phase_valid_count: 0,
    sum_re: 0, sum_im: 0, weighted_re: 0, weighted_im: 0,
    first: null, last: null, checkpoints: [],
    requested: new Set((expected?.checkpoints ?? []).map(point => point.ordinal)),
  };
}

function newSummary(expected, channels, epoch) {
  return {
    stream_epoch: epoch,
    channels: channels.map((channel, index) => ({
      acoustic: newStage(expected?.channels[index]?.acoustic),
      modulation: channel.modulation.map((_, child) => newStage(expected?.channels[index]?.modulation[child])),
    })),
  };
}

function consume(summary, output, counters) {
  checkIdentityTypes(output, 'output');
  check(output.channels.length === summary.channels.length, 'Channel count changed during replay');
  summary.stream_epoch = output.stream_epoch;
  output.channels.forEach((channel, index) => {
    for (const [name, samples, stage] of stagePairs(channel, summary.channels[index])) {
      for (const sample of samples) {
        check(Number.isFinite(sample.re) && Number.isFinite(sample.im), 'Finite complex coefficient required');
        check(typeof sample.history_ready === 'boolean' && typeof sample.phase_valid === 'boolean', 'Boolean validity required');
        check(!sample.phase_valid || sample.history_ready, 'Phase validity requires history readiness');
        check(sample.stream_epoch === output.stream_epoch, 'Sample epoch differs from bank epoch');
        check(sample.source_sample_index >= sample.phase_origin_source_frame, 'Source index precedes phase origin');
        if (stage.last) check(sample.source_sample_index > stage.last.source_sample_index, 'Output indices must increase within a stream operation');
        const ordinal = stage.count;
        stage.count += 1;
        stage.history_ready_count += Number(sample.history_ready);
        stage.phase_valid_count += Number(sample.phase_valid);
        stage.sum_re += sample.re;
        stage.sum_im += sample.im;
        const weight = 1 + ordinal % 17;
        stage.weighted_re += weight * sample.re;
        stage.weighted_im += weight * sample.im;
        stage.first ??= sample;
        stage.last = sample;
        if (stage.requested.has(ordinal)) stage.checkpoints.push({ ordinal, sample });
        counters[name === 'acoustic' ? 'acoustic' : 'modulation'] += 1;
        if (sample.source_sample_index > BigInt(Number.MAX_SAFE_INTEGER)) counters.above_safe_integer += 1;
      }
    }
  });
}

function finishSummary(summary) {
  return {
    stream_epoch: summary.stream_epoch,
    channels: summary.channels.map(channel => mapStages(channel, stage => {
      const { requested, ...values } = stage;
      return values;
    })),
  };
}

function compareSummary(actual, expected, label, errors) {
  exact(actual.stream_epoch.toString(), expected.stream_epoch, `${label}.stream_epoch`);
  check(actual.channels.length === expected.channels.length, `${label}: channel count`);
  const compareSample = (sample, reference, where) => {
    if (reference === null) { exact(sample, null, where); return; }
    const normalized = normalizeAnalyticBankRecord(sample);
    for (const key of ['re', 'im']) {
      const difference = Math.abs(normalized[key] - reference[key]);
      check(Number.isFinite(difference) && difference <= sampleTolerance, `${where}.${key}: difference ${difference}`);
      errors.selected = Math.max(errors.selected, difference);
      normalized[key] = reference[key];
    }
    exact(normalized, reference, where);
  };
  actual.channels.forEach((channel, index) => {
    for (const [name, left, right] of stagePairs(channel, expected.channels[index])) {
      const where = `${label}.channels[${index}].${name}`;
      for (const key of ['count', 'history_ready_count', 'phase_valid_count']) exact(left[key], right[key], `${where}.${key}`);
      for (const key of ['sum_re', 'sum_im', 'weighted_re', 'weighted_im']) {
        const difference = Math.abs(left[key] - right[key]);
        const weight = key.startsWith('weighted_') ? 17 : 1;
        const tolerance = weight * sampleTolerance * Math.max(right.count, 1);
        check(Number.isFinite(difference) && difference <= tolerance, `${where}.${key}: difference ${difference}, tolerance ${tolerance}`);
        errors.aggregate = Math.max(errors.aggregate, difference);
      }
      compareSample(left.first, right.first, `${where}.first`);
      compareSample(left.last, right.last, `${where}.last`);
      check(left.checkpoints.length === right.checkpoints.length, `${where}: checkpoint count`);
      left.checkpoints.forEach((point, checkpoint) => {
        exact(point.ordinal, right.checkpoints[checkpoint].ordinal, `${where}: checkpoint ordinal`);
        compareSample(point.sample, right.checkpoints[checkpoint].sample, `${where}.checkpoints[${checkpoint}]`);
      });
    }
  });
}

function execute(bank, operation, inputs, counters) {
  try {
    let summary;
    if (operation.op === 'stream' || operation.op === 'ingest') {
      const blocks = operation.op === 'stream'
        ? inputBlocks(operation, inputs).blocks
        : [{ samples: Float64Array.from(operation.samples), start: BigInt(operation.source_start_frame) }];
      const collector = newSummary(operation.expected.summary, bank.config().channels, bank.diagnostics().stream_epoch);
      for (const block of blocks) {
        const output = bank.ingest(block.samples, operation.source_sample_rate, block.start);
        counters.ingest_calls += 1;
        consume(collector, output, counters);
      }
      summary = finishSummary(collector);
    } else if (operation.op === 'reset') {
      bank.reset();
    } else if (operation.op === 'reconfigure') {
      bank.reconfigure(JSON.stringify(operation.config));
    } else {
      throw new CheckFailure(`Unknown operation ${operation.op}`);
    }
    const diagnostics = bank.diagnostics();
    checkIdentityTypes(diagnostics, 'diagnostics');
    return { ok: true, ...(summary === undefined ? {} : { summary }), diagnostics };
  } catch (error) {
    if (error instanceof CheckFailure) throw error;
    const diagnostics = bank.diagnostics();
    checkIdentityTypes(diagnostics, 'diagnostics');
    return { ok: false, error: String(error), diagnostics };
  }
}

function checkTransport(AnalyticBank, config) {
  const bank = new AnalyticBank(JSON.stringify(config));
  let rejected = 0;
  try {
    bank.ingest(Float64Array.of(0), config.source_sample_rate, 0n);
    const before = normalizeAnalyticBankRecord(bank.diagnostics());
    const expectRejected = (action, pattern) => {
      let caught = false;
      try { action(); } catch (error) {
        caught = true;
        check(pattern.test(String(error)), `Unexpected transport error: ${String(error)}`);
      }
      check(caught, 'Expected rejection');
      exact(normalizeAnalyticBankRecord(bank.diagnostics()), before, 'Rejected call state');
      rejected += 1;
    };
    for (const start of [0, '0', -1n, 1n << 64n]) {
      expectRejected(() => bank.ingest(Float64Array.of(0), config.source_sample_rate, start), /source_start/);
    }
    for (const rate of [-1, config.source_sample_rate + 0.5, NaN, Infinity, 2 ** 32]) {
      expectRejected(() => bank.ingest(Float64Array.of(0), rate, 1n), /source_rate/);
    }
    expectRejected(() => bank.ingest(Float64Array.of(0), 0, 1n), /rate/);
    expectRejected(() => bank.reconfigure('{'), /./);
    const empty = bank.ingest(new Float64Array(), 0, 999n);
    check(empty.channels.every((channel, index) => channel.acoustic.length === 0
      && channel.modulation.length === bank.config().channels[index].modulation.length
      && channel.modulation.every(child => child.length === 0)), 'Empty block shape or samples');
    exact(normalizeAnalyticBankRecord(bank.diagnostics()), before, 'Empty zero-rate block state');
  } finally {
    bank.free();
  }
  return rejected;
}

function runTimings(AnalyticBank, replay, inputs) {
  check(replay.benchmarks?.length > 0, 'Timing requests required');
  return replay.benchmarks.map(benchmark => {
    const { blocks, length } = inputBlocks(benchmark, inputs);
    check(length > 0, 'Nonempty benchmark required');
    const reference = benchmark.expected.summary;
    check(reference !== undefined, 'Native benchmark summary required');
    const repetitions = [];
    let last;
    let maxChecksumDifference = 0;
    for (let repetition = -1; repetition < 7; repetition += 1) {
      const bank = new AnalyticBank(JSON.stringify(benchmark.config));
      try {
        const consumed = bank.config().channels.map(channel => mapStages(channel,
          () => ({ count: 0, sum_re: 0, sum_im: 0 })));
        const started = performance.now();
        for (const block of blocks) {
          const output = bank.ingest(block.samples, benchmark.config.source_sample_rate, block.start);
          output.channels.forEach((channel, index) => {
            for (const [, samples, values] of stagePairs(channel, consumed[index])) {
              values.count += samples.length;
              for (const sample of samples) {
                values.sum_re += sample.re;
                values.sum_im += sample.im;
              }
            }
          });
        }
        const elapsed = performance.now() - started;
        if (repetition >= 0) repetitions.push(elapsed * 1e6 / length);
        consumed.forEach((channel, index) => {
          for (const [name, values, expected] of stagePairs(channel, reference.channels[index])) {
            exact(values.count, expected.count, `${benchmark.name}: ${index}/${name} native count`);
            for (const key of ['sum_re', 'sum_im']) {
              const difference = Math.abs(values[key] - expected[key]);
              check(difference <= sampleTolerance * Math.max(expected.count, 1), `${benchmark.name}: native checksum difference ${difference}`);
              maxChecksumDifference = Math.max(maxChecksumDifference, difference);
            }
          }
        });
        if (last) exact(consumed, last, `${benchmark.name}: repeated bank results`);
        last = consumed;
      } finally {
        bank.free();
      }
    }
    const sorted = [...repetitions].sort((left, right) => left - right);
    return {
      name: benchmark.name,
      input_samples: length,
      chunk_sizes: benchmark.chunk_sizes,
      ns_per_input_sample: repetitions,
      median_ns_per_input_sample: sorted[3],
      native_checksum_max_difference: maxChecksumDifference,
      channels: last,
    };
  });
}

export function runAnalyticBankReplay(AnalyticBank, replay, { timings = false } = {}) {
  check(typeof AnalyticBank === 'function', 'Build with experimental-analytic-band');
  exact(replay.schema, 'analytic-bank-replay/2', 'Replay schema');
  check(replay.cases.length > 0, 'Replay cases required');
  const inputs = new Map(Object.entries(replay.inputs).map(([name, input]) => [name, Float64Array.from(input.samples)]));
  const counters = { operations: 0, ingest_calls: 0, acoustic: 0, modulation: 0, above_safe_integer: 0 };
  const errors = { selected: 0, aggregate: 0 };
  for (const testCase of replay.cases) {
    const bank = new AnalyticBank(JSON.stringify(testCase.config));
    try {
      exact(bank.version, replay.version, `${testCase.name}: version`);
      exact(bank.config(), testCase.expected_config ?? testCase.config, `${testCase.name}: config round trip`);
      const initial = bank.diagnostics();
      checkIdentityTypes(initial, 'Initial diagnostics');
      exact(normalizeAnalyticBankRecord(initial), testCase.initial_diagnostics, `${testCase.name}: initial diagnostics`);
      testCase.operations.forEach((operation, index) => {
        const actual = execute(bank, operation, inputs, counters);
        const expected = operation.expected;
        const label = `${testCase.name}.operations[${index}]`;
        exact(actual.ok, expected.ok, `${label}.ok`);
        exact(normalizeAnalyticBankRecord(actual.diagnostics), expected.diagnostics, `${label}.diagnostics`);
        if (!actual.ok) exact(actual.error, expected.error, `${label}.error`);
        else if (expected.summary) compareSummary(actual.summary, expected.summary, `${label}.summary`, errors);
        else check(actual.summary === undefined, `${label}: unexpected output summary`);
        counters.operations += 1;
      });
    } finally {
      bank.free();
    }
  }
  check(counters.above_safe_integer > 0, 'Replay must exercise root indices above 2^53');
  return {
    version: replay.version,
    cases: replay.cases.length,
    case_names: replay.cases.map(testCase => testCase.name),
    inputs: Object.fromEntries(Object.entries(replay.inputs).map(([name, input]) => [name, {
      source_sample_rate: input.source_sample_rate,
      samples: input.samples.length,
    }])),
    ...counters,
    transport_rejections: checkTransport(AnalyticBank, replay.cases[0].config),
    max_selected_sample_difference: errors.selected,
    max_aggregate_difference: errors.aggregate,
    sample_absolute_tolerance: sampleTolerance,
    aggregate_tolerance: '2e-9 * max(count, 1); weighted sums multiply by 17',
    timing_scope: 'Public bank ingest, PCM transfer, result serialization, per-channel counts and complex sums; excludes construction, input preparation and detailed replay comparisons',
    timings: timings ? runTimings(AnalyticBank, replay, inputs) : [],
    reference_fixture_sha256: replay.reference_fixture_sha256,
    input_f64_little_endian_sha256: replay.input_f64_little_endian_sha256,
    evaluation: replay.evaluation,
    evaluation_scope: replay.evaluation_scope,
    native_benchmarks: replay.native_benchmarks ?? [],
    native_benchmark_scope: replay.native_benchmark_scope ?? null,
  };
}
