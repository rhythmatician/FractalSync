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
let golden: { cycle_bank_version: string; cycle_bank_cases: ReplayCase[] };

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
