/**
 * Browser lifetime adapter for the Rust continuous-time seed evaluator.
 * JSON validation, interpolation, derivative evaluation and endpoint holds
 * belong to runtime-core. Recorded rehearsal frames never enter this adapter.
 */
import { getWasmModule, initOrbitSynth } from './orbitSynthesizer';

export interface WasmTrajectoryScore {
  sample(time: number): Float64Array;
  version(): string;
  free(): void;
}

export class ContinuousSeedPath {
  private binding: WasmTrajectoryScore | null;

  private constructor(binding: WasmTrajectoryScore, readonly version: string) {
    this.binding = binding;
  }

  /** Compile and check a candidate before a browser consumer replaces its path. */
  static async load(json: string, time: number): Promise<ContinuousSeedPath> {
    await initOrbitSynth();
    const constructor = getWasmModule().C3TrajectoryScore;
    if (!constructor) {
      throw new Error('This runtime does not support continuous seed paths. Rebuild the WASM bundle.');
    }
    const binding = new constructor(json);
    let candidate: ContinuousSeedPath | undefined;
    try {
      candidate = new ContinuousSeedPath(binding, binding.version());
      candidate.sample(time);
      return candidate;
    } catch (error) {
      if (candidate) candidate.free();
      else binding.free();
      throw error;
    }
  }

  /** [px, py, vx, vy, ax, ay, jx, jy], evaluated at unrounded transport seconds. */
  sample(time: number): Float64Array {
    if (!this.binding) throw new Error('Continuous seed path has been released.');
    const jet = this.binding.sample(time);
    if (jet.length !== 8 || !jet.every(Number.isFinite)) {
      throw new Error('The trajectory runtime returned an invalid motion state.');
    }
    return jet;
  }

  free(): void {
    this.binding?.free();
    this.binding = null;
  }
}
