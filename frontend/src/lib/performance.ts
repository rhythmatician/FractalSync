import { getWasmModule, initOrbitSynth } from './orbitSynthesizer';
import type { VisualParameters } from './juliaRenderer';

interface PerformanceHandle {
  sample(time: number): Float64Array;
  renderValues(time: number): Float64Array;
  version(): string;
  free(): void;
}

/** Browser transport only: all motion and log-zoom conversion are Rust-owned. */
export class ContinuousPerformancePath {
  private constructor(private handle: PerformanceHandle | null, readonly version: string) {}

  static async load(json: string, time: number): Promise<ContinuousPerformancePath> {
    await initOrbitSynth();
    const Constructor = getWasmModule().C3PerformanceScore;
    if (!Constructor) throw new Error('Rebuild WASM for performance/1');
    const handle = new Constructor(json);
    try {
      const path = new ContinuousPerformancePath(handle, handle.version());
      path.render(time);
      return path;
    } catch (error) {
      handle.free();
      throw error;
    }
  }

  render(time: number): VisualParameters {
    if (!this.handle) throw new Error('Performance path released');
    const v = this.handle.renderValues(time);
    if (v.length !== 10 || !v.every(Number.isFinite)) throw new Error('Invalid performance renderer values');
    const [re, im, x, y, zoom, viewRotation, colorHue, colorSat, colorBright, accent] = v;
    return { juliaSeed: {real: re, imag: im}, viewCenter: {real: x, imag: y},
      zoom, viewRotation, colorHue, colorSat, colorBright, accent, speed: 0 };
  }

  free(): void {
    this.handle?.free();
    this.handle = null;
  }
}
