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
    return rendererParams(v);
  }

  free(): void {
    this.handle?.free();
    this.handle = null;
  }
}


function rendererParams(v: Float64Array): VisualParameters {
  if (v.length !== 10 || !v.every(Number.isFinite)) throw new Error('Invalid performance renderer values');
  const [re, im, x, y, zoom, viewRotation, colorHue, colorSat, colorBright, accent] = v;
  return { juliaSeed: {real: re, imag: im}, viewCenter: {real: x, imag: y},
    zoom, viewRotation, colorHue, colorSat, colorBright, accent, speed: 0 };
}

interface LiveHandle {
  advance(time: number): Float64Array;
  retarget(time: number, target: Float64Array, duration: number): Float64Array;
  renderValues(): Float64Array;
  free(): void;
}

/** New manual execution context. The Rust executor owns all interpolation. */
export class LivePerformancePath {
  private constructor(private handle: LiveHandle | null) {}

  static async start(time: number, position: Float64Array): Promise<LivePerformancePath> {
    await initOrbitSynth();
    const Constructor = getWasmModule().C3PerformanceExecutor;
    if (!Constructor) throw new Error('Rebuild WASM for live performance/1');
    return new LivePerformancePath(new Constructor(time, position));
  }
  retarget(time: number, target: Float64Array, duration: number): void {
    if (!this.handle) throw new Error('Live path released');
    this.handle.retarget(time,target,duration);
  }
  render(time: number): VisualParameters {
    if (!this.handle) throw new Error('Live path released');
    this.handle.advance(time);
    return rendererParams(this.handle.renderValues());
  }
  free(): void {
    this.handle?.free();
    this.handle=null;
  }
}
