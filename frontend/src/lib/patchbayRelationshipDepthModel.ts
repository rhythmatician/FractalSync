import * as ort from 'onnxruntime-web';

export class PatchbayRelationshipDepthModel {
  private constructor(private readonly session: ort.InferenceSession) {}

  static async load(url: string): Promise<PatchbayRelationshipDepthModel> {
    return new PatchbayRelationshipDepthModel(await ort.InferenceSession.create(url, {
      executionProviders: ['wasm'],
    }));
  }

  async select(probes: Float32Array): Promise<number | undefined> {
    if (probes.length !== 32 || !probes.every(value => Number.isFinite(value) && value >= 0 && value <= 1)) {
      throw new Error('Expected sixteen relationship deviation and flattening pairs');
    }
    const result = await this.session.run({
      relationship_probes: new ort.Tensor('float32', probes, [1, 16, 2]),
    });
    const scores = result.scores?.data;
    if (!(scores instanceof Float32Array) || scores.length !== 6 || !scores.every(Number.isFinite)) {
      throw new Error('Invalid relationship depth scores');
    }
    const selected = scores.indexOf(Math.max(...scores));
    return selected === 5 ? undefined : selected / 4;
  }

  release(): Promise<void> {
    return this.session.release();
  }
}

/** Select a depth from pairs of normalized deviation and requested flattening. */
export async function selectPatchbayRelationshipDepth(
  modelUrl: string, probes: number[],
): Promise<number | undefined> {
  const model = await PatchbayRelationshipDepthModel.load(modelUrl);
  try {
    return await model.select(Float32Array.from(probes));
  } finally {
    await model.release();
  }
}
