import * as ort from 'onnxruntime-web';

/** Evaluate the lesson's two isolated effect probes, each sampled in quadrature. */
export async function selectPatchbayRouting(modelUrl: string, probes: number[]): Promise<boolean> {
  if (probes.length !== 8 || !probes.every(value => Number.isFinite(value) && Math.abs(value) <= 1)) {
    throw new Error('Expected eight normalized patch-bay effect probe values');
  }
  const session = await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] });
  try {
    const output = await session.run({
      requested_effect_probes: new ort.Tensor('float32', Float32Array.from(probes), [1, 8]),
    });
    const score = output.rotate?.data;
    if (!(score instanceof Float32Array) || score.length !== 1 || !(score[0] >= 0 && score[0] <= 1)) {
      throw new Error('The patch-bay routing model returned an invalid score');
    }
    return score[0] >= 0.5;
  } finally {
    await session.release();
  }
}

export class PatchbayTransitionModel {
  private constructor(private readonly session: ort.InferenceSession) {}

  static async load(url: string): Promise<PatchbayTransitionModel> {
    return new PatchbayTransitionModel(await ort.InferenceSession.create(url, { executionProviders: ['wasm'] }));
  }

  async select(pairSupport: number, rotating: boolean): Promise<boolean> {
    const result = await this.session.run({
      routing_context: new ort.Tensor('float32', Float32Array.of(pairSupport, Number(rotating)), [1, 2]),
    });
    const scores = result.rotate?.data;
    if (!(scores instanceof Float32Array) || scores.length !== 1 || !Number.isFinite(scores[0])) {
      throw new Error('The patch-bay transition model returned an invalid score');
    }
    return scores[0] >= 0.5;
  }

  async release(): Promise<void> {
    await this.session.release();
  }
}
