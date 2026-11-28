import * as ort from 'onnxruntime-web';
import { createJuliaViewControls, createJuliaViewState, getWasmModule } from './orbitSynthesizer';
import { JuliaRenderer, type VisualParameters } from './juliaRenderer';
import type { PatchbayFrame } from './patchbayPlayer';

type View = [number, number, number];
type ViewControl = ReturnType<typeof createJuliaViewControls> & { free?: () => void };

function controls([zoom, rotation, hue]: View): ViewControl {
  return createJuliaViewControls({
    zoom_delta: zoom, rotation_delta: rotation, hue_delta: hue,
    chroma_delta: 0, lightness_delta: 0, accent_delta: 0, harmony_shift: 0,
  });
}

export type CameraTurnLesson = { restore: true } | { modelUrl: string; requestedChange: number };

class RepriseCamera {
  private readonly canvas = document.createElement('canvas');
  private readonly thumbnail = document.createElement('canvas');
  private readonly measurement = document.createElement('canvas');
  private renderer: JuliaRenderer | undefined;
  private reference: Uint8Array | undefined;

  constructor(private readonly session?: ort.InferenceSession, private readonly target = 0) {}

  private async prepare(): Promise<JuliaRenderer> {
    if (!this.renderer) {
      const renderer = new JuliaRenderer(this.canvas, 400);
      try { await renderer.init(); } catch (error) {
        renderer.dispose();
        throw error;
      }
      this.renderer = renderer;
      this.thumbnail.width = this.thumbnail.height = 64;
      this.measurement.width = this.measurement.height = 320;
    }
    return this.renderer;
  }

  private preview(canvas: HTMLCanvasElement): Uint8Array {
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Could not read the camera turn preview');
    context.imageSmoothingQuality = 'high';
    const { width, height } = canvas;
    context.drawImage(this.canvas, 40, 40, 320, 320, 0, 0, width, height);
    return new Uint8Array(context.getImageData(0, 0, width, height).data.buffer);
  }

  async remember(params: VisualParameters): Promise<void> {
    if (this.session) return;
    (await this.prepare()).renderFrozen(params);
    this.reference = this.preview(this.thumbnail);
  }

  private async align(params: VisualParameters): Promise<number> {
    if (!this.reference) return 0;
    const runtime = getWasmModule() as ReturnType<typeof getWasmModule> & {
      patchbayCameraRgbChange: (reference: Uint8Array, candidate: Uint8Array) => number | undefined;
      patchbayCameraTurnAngles: () => Float32Array;
      patchbayCameraAlignmentTurn: (errors: Float32Array) => number | undefined;
    };
    const reference = this.reference;
    const renderer = await this.prepare();
    const angles = Array.from(runtime.patchbayCameraTurnAngles());
    const errors = [0, ...angles, ...angles.map(angle => -angle)].map(angle => {
      renderer.renderFrozen({ ...params, viewRotation: (params.viewRotation ?? 0) + angle });
      return runtime.patchbayCameraRgbChange(reference, this.preview(this.thumbnail)) ?? NaN;
    });
    const turn = runtime.patchbayCameraAlignmentTurn(Float32Array.from(errors));
    if (turn === undefined) throw new Error('Invalid remembered camera alignment');
    return turn;
  }

  async turn(params: VisualParameters, rememberedParams: VisualParameters): Promise<number> {
    if (!this.session) return this.align(rememberedParams);
    const runtime = getWasmModule() as ReturnType<typeof getWasmModule> & {
      patchbayCameraTurnSensitivity?: (rgba: Uint8Array, side: number) => number | undefined;
      patchbayCameraTurnVerificationAngle?: (angle: number) => number;
      patchbayCameraRgbChange?: (reference: Uint8Array, candidate: Uint8Array) => number | undefined;
      patchbayCameraTurnAngles?: () => Float32Array;
      patchbayCameraTurnAngle?: (changes: Float32Array, target: number) => number | undefined;
    };
    if (!runtime.patchbayCameraTurnSensitivity || !runtime.patchbayCameraTurnAngles || !runtime.patchbayCameraTurnAngle || !runtime.patchbayCameraRgbChange ||
        !runtime.patchbayCameraTurnVerificationAngle) {
      throw new Error('Missing camera turn observation in WebAssembly');
    }
    const renderer = await this.prepare();
    renderer.renderFrozen(params);
    const pixels = this.preview(this.thumbnail);
    const reference = this.preview(this.measurement);
    const score = runtime.patchbayCameraTurnSensitivity(pixels, 64);
    if (score === undefined) throw new Error('Invalid camera turn preview');
    const angles = runtime.patchbayCameraTurnAngles();
    const observations = Float32Array.from(Array.from(angles).flatMap(angle => [score, angle]));
    const result = await this.session.run({
      camera_turn_observations: new ort.Tensor('float32', observations, [angles.length, 2]),
    });
    const change = result.rgb_change?.data;
    const rotation = change instanceof Float32Array
      ? runtime.patchbayCameraTurnAngle(change, this.target) : undefined;
    if (rotation === undefined) throw new Error('Invalid camera turn prediction');
    if (rotation === 0) return 0;
    const sign = Math.sign(rotation);
    for (const angle of angles) {
      if (angle < Math.abs(rotation)) continue;
      const verifyAngle = runtime.patchbayCameraTurnVerificationAngle(sign * angle);
      renderer.renderFrozen({ ...params, viewRotation: (params.viewRotation ?? 0) + verifyAngle });
      const measured = runtime.patchbayCameraRgbChange(reference, this.preview(this.measurement));
      if (measured === undefined) throw new Error('Invalid camera turn measurement');
      if (measured >= Math.abs(this.target)) return sign * angle;
    }
    return 0;
  }

  async release(): Promise<void> {
    this.renderer?.dispose();
    await this.session?.release();
  }
}

export class PatchbayPresentation {
  private readonly state = createJuliaViewState();
  private readonly motion: ViewControl | undefined;
  private queue: Promise<void> = Promise.resolve();
  private developedView: View | undefined;
  private rememberedView: View | undefined;

  private constructor(private readonly view: View, private readonly model?: ort.InferenceSession,
    private readonly repriseView?: View, private readonly repriseModel?: ort.InferenceSession,
    private readonly camera?: RepriseCamera) {
    this.motion = model ? undefined : controls(view);
  }

  static async load(view: View, modelUrl?: string, repriseView?: View, repriseModelUrl?: string,
    cameraLesson?: CameraTurnLesson): Promise<PatchbayPresentation> {
    const model = modelUrl
      ? await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] }) : undefined;
    let repriseModel: ort.InferenceSession | undefined;
    try {
      repriseModel = repriseModelUrl
        ? await ort.InferenceSession.create(repriseModelUrl, { executionProviders: ['wasm'] }) : undefined;
      const camera = !cameraLesson ? undefined : 'restore' in cameraLesson ? new RepriseCamera() :
        new RepriseCamera(await ort.InferenceSession.create(cameraLesson.modelUrl, { executionProviders: ['wasm'] }),
          cameraLesson.requestedChange);
      return new PatchbayPresentation(view, model, repriseView, repriseModel, camera);
    } catch (error) {
      await model?.release();
      await repriseModel?.release();
      throw error;
    }
  }

  apply(params: VisualParameters, phrase: PatchbayFrame): Promise<VisualParameters> {
    const result = this.queue.then(() => this.step(params, phrase));
    this.queue = result.then(() => undefined, () => undefined);
    return result;
  }

  private hue(): number {
    const color = this.state.color as typeof this.state.color & { free?: () => void };
    const hue = color.anchor_hue;
    color.free?.();
    return hue;
  }

  private async step(params: VisualParameters, phrase: PatchbayFrame): Promise<VisualParameters> {
    const { recalled, referenceCaptured, repriseAccepted, repriseLogLevel, repriseLogCentroid } = phrase;
    if (this.model) {
      const runtime = getWasmModule() as ReturnType<typeof getWasmModule> & {
        patchbayPresentationError?: (current: Float64Array, target: Float64Array, fineTurn?: boolean) => Float32Array;
        patchbayRepriseZoom?: (zoom: number, delta: number) => number;
        patchbayRepriseHue?: (hue: number, delta: number) => number;
      };
      if (!runtime.patchbayPresentationError) throw new Error('Missing presentation observation in WebAssembly');
      if (referenceCaptured) {
        this.rememberedView = [this.state.zoom, this.state.rotation, this.hue()];
        const [zoom, viewRotation, colorHue] = this.rememberedView;
        await this.camera?.remember({ ...params, zoom, viewRotation, colorHue });
      }
      if (!recalled || repriseAccepted) {
        this.developedView = undefined;
      }
      if (recalled && this.repriseModel && !this.developedView && repriseLogLevel !== undefined) {
        if (!runtime.patchbayRepriseZoom) throw new Error('Missing reprise zoom in WebAssembly');
        const drivesHue = this.repriseModel.inputNames.includes('log_centroid_ratio');
        const inputs: Record<string, ort.Tensor> = {
          log_level_ratio: new ort.Tensor('float32', Float32Array.of(repriseLogLevel), [1, 1]),
        };
        if (drivesHue) {
          inputs.log_centroid_ratio = new ort.Tensor('float32', Float32Array.of(repriseLogCentroid ?? 0), [1, 1]);
        }
        const result = await this.repriseModel.run(inputs);
        const delta = result.log_zoom_delta?.data;
        if (!(delta instanceof Float32Array) || delta.length !== 1 || !Number.isFinite(delta[0]) ||
            Math.abs(delta[0]) > 0.160001) throw new Error('Invalid reprise zoom change');
        const [zoom, rotation, hue] = this.rememberedView ?? this.view;
        let developedHue = hue;
        if (drivesHue) {
          const shift = result.hue_delta?.data;
          if (!runtime.patchbayRepriseHue || !(shift instanceof Float32Array) || shift.length !== 1 ||
              !Number.isFinite(shift[0]) || Math.abs(shift[0]) > 0.080001) {
            throw new Error('Invalid reprise hue change');
          }
          developedHue = runtime.patchbayRepriseHue(hue, shift[0]);
        }
        const developedZoom = runtime.patchbayRepriseZoom(zoom, delta[0]);
        const turn = await this.camera?.turn({
          ...params, zoom: developedZoom, viewRotation: rotation, colorHue: developedHue,
        }, { ...params, zoom, viewRotation: rotation, colorHue: hue }) ?? 0;
        this.developedView = [developedZoom, rotation + turn, developedHue];
      }
      const error = runtime.patchbayPresentationError(
        Float64Array.of(this.state.zoom, this.state.rotation, this.hue()),
        Float64Array.from(recalled ? this.developedView ?? this.repriseView ?? this.view : this.view),
        recalled && this.camera !== undefined,
      );
      if (error.some(value => value !== 0)) {
        const result = await this.model.run({
          presentation_error: new ort.Tensor('float32', error, [1, 3]),
        });
        const deltas = result.view_deltas?.data;
        if (!(deltas instanceof Float32Array) || deltas.length !== 3 ||
            !deltas.every(value => Number.isFinite(value) && Math.abs(value) <= 1)) {
          throw new Error('The presentation model returned invalid deltas');
        }
        const action = controls([deltas[0], deltas[1], deltas[2]]);
        try {
          this.state.applyControls(action);
        } finally {
          action.free?.();
        }
      }
    } else if (this.motion) {
      this.state.applyControls(this.motion);
    }
    return {
      ...params, zoom: this.state.zoom, viewRotation: this.state.rotation, colorHue: this.hue(),
    };
  }

  async release(): Promise<void> {
    await this.queue;
    this.motion?.free?.();
    (this.state as typeof this.state & { free?: () => void }).free?.();
    await this.model?.release();
    await this.repriseModel?.release();
    await this.camera?.release();
  }
}
