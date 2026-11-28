import * as ort from 'onnxruntime-web';

/** Runs the exported fixed-binding gain lesson on prepared causal input windows. */
export class PatchbayGainModel {
  private constructor(private readonly session: ort.InferenceSession) {}

  static async load(modelUrl: string): Promise<PatchbayGainModel> {
    const session = await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] });
    return new PatchbayGainModel(session);
  }

  async infer(sourceWindows: Float32Array): Promise<[number, number]> {
    if (sourceWindows.length !== 64) {
      throw new Error('Patch-bay gain inference requires two 32-sample source windows');
    }
    const out = await this.session.run({
      source_windows: new ort.Tensor('float32', sourceWindows, [1, 64]),
    });
    const gains = out.gains?.data;
    if (!(gains instanceof Float32Array) || gains.length !== 2 ||
        !gains.every(value => value >= 0 && value <= 1)) {
      throw new Error('Patch-bay gain model returned invalid gains');
    }
    return [gains[0], gains[1]];
  }

  async release(): Promise<void> {
    await this.session.release();
  }
}
