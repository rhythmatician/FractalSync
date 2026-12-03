import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import type { CycleMode, CycleRelation } from '../../wasm/orbit_synth_wasm';

interface Snapshot {
  observation_count: number;
  modes: CycleMode[];
  relations: CycleRelation[];
}

interface ReplayCase {
  name: string;
  dt_seconds: number;
  hop_samples: number;
  stream_epoch: number;
  channels: string[];
  inputs: number[][];
  snapshots: Snapshot[];
}

let runtime: typeof import('../../wasm/orbit_synth_wasm');
interface TickSnapshot {
  observation: { sample_index: number; dt_seconds: number; stream_epoch: number; channels: { name: string; value: number }[] };
  envelopes: number[];
  previous_envelopes: number[];
  legacy_envelopes: number[];
  modes: CycleMode[];
  relations: CycleRelation[];
}

interface TickCase {
  sample_rate: number;
  sample_count: number;
  carrier_periods: number[];
  modulation_periods: number[];
  high_amplitudes: number[];
  low_amplitudes: number[];
  snapshots: TickSnapshot[];
}

let golden: { cycle_bank_version: string; cycle_bank_cases: ReplayCase[]; cycle_tick_case: TickCase };

beforeAll(async () => {
  runtime = await import('../../wasm/orbit_synth_wasm.js');
  runtime.initSync({ module: readFileSync(resolve(__dirname, '../../wasm/orbit_synth_wasm_bg.wasm')) });
  golden = JSON.parse(readFileSync(resolve(__dirname, '../../../../shared/golden_vectors.json'), 'utf-8'));
});

function expectNumericRecords(actual: object[], expected: object[]): void {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < actual.length; i += 1) {
    const left = Object.entries(actual[i]);
    const right = Object.entries(expected[i]);
    expect(left.map(([key]) => key).sort()).toEqual(right.map(([key]) => key).sort());
    const values = new Map(left);
    for (const [key, value] of right) {
      expect(values.get(key), key).toBeCloseTo(value, 8);
    }
  }
}

describe('compiled CycleBank WASM parity', () => {
  it('replays native Rust inputs, modes and relations using canonical defaults', () => {
    expect(golden.cycle_bank_cases.length).toBeGreaterThanOrEqual(2);
    for (const replay of golden.cycle_bank_cases) {
      const bank = new runtime.CycleBank();
      expect(bank.version).toBe(golden.cycle_bank_version);
      const snapshots = new Map(replay.snapshots.map(snapshot => [snapshot.observation_count, snapshot]));
      try {
        for (let j = 0; j < replay.inputs.length; j += 1) {
          const modes: CycleMode[] = bank.observe(
            BigInt((j + 1) * replay.hop_samples), replay.dt_seconds, BigInt(replay.stream_epoch),
            replay.channels.map((name, index) => ({ name, value: replay.inputs[j][index] })),
          );
          const expected = snapshots.get(j + 1);
          if (expected) {
            expectNumericRecords(modes, expected.modes);
            expectNumericRecords(bank.latest_relations(), expected.relations);
          }
        }
      } finally {
        bank.free();
      }
    }
  });
});

describe('compiled CycleBank PCM tick parity', () => {
  it('replays the native PCM recipe with different chunk boundaries', () => {
    const fixture = golden.cycle_tick_case;
    const snapshots = new Map(fixture.snapshots.map(s => [s.observation.sample_index, s]));
    expect(snapshots.size).toBeGreaterThanOrEqual(5);
    const matched = new Set<number>();
    const tb = new runtime.AnalysisTimebase();
    const bank = new runtime.CycleBank();
    try {
      for (let start = 0; start < fixture.sample_count; start += 1537) {
        const samples = new Float32Array(Math.min(1537, fixture.sample_count - start));
        for (let offset = 0; offset < samples.length; offset++) {
          const i = start + offset;
          for (let j = 0; j < 2; j++) {
            const amp = i % fixture.modulation_periods[j] < fixture.modulation_periods[j] / 2
              ? fixture.high_amplitudes[j] : fixture.low_amplitudes[j];
            samples[offset] += i % fixture.carrier_periods[j] < fixture.carrier_periods[j] / 2 ? amp : -amp;
          }
        }
        for (const tick of tb.ingest(samples, fixture.sample_rate, BigInt(start))) {
          const modes: CycleMode[] = bank.observe_tick(tick);
          const idx = Number(tick.sampleIndex);
          const expected = snapshots.get(idx);
          if (!expected) continue;
          matched.add(idx);
          expect(tick.cycleEnvelopes).toBeDefined();
          expectNumericRecords([tick.cycleEnvelopes], [expected.envelopes]);
          expectNumericRecords([tick.previousCycleEnvelopes], [expected.previous_envelopes]);
          expectNumericRecords([tick.bandEnvelopes], [expected.legacy_envelopes]);
          expectNumericRecords(modes, expected.modes);
          expectNumericRecords(bank.latest_relations(), expected.relations);
        }
      }
      expect(matched.size).toBe(snapshots.size);
    } finally {
      bank.free();
      tb.free();
    }
  });

  it('rejects a legacy tick rather than silently inventing timing envelopes', () => {
    const tb = new runtime.AnalysisTimebase();
    const bank = new runtime.CycleBank();
    try {
      const ticks = tb.ingest(new Float32Array(48000), 48000, 0n);
      expect(ticks.length).toBeGreaterThan(0);
      const tick = ticks[ticks.length - 1];
      expect(() => bank.observe_tick({ ...tick, cycleEnvelopes: undefined })).toThrow();
      expect(() => bank.observe_tick({ ...tick, previousCycleEnvelopes: undefined })).toThrow();
    } finally {
      bank.free();
      tb.free();
    }
  });
});
