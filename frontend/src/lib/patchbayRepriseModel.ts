import * as ort from 'onnxruntime-web';

export class PatchbayRepriseModel {
  private constructor(private readonly session: ort.InferenceSession) {}

  static async load(url: string): Promise<PatchbayRepriseModel> {
    return new PatchbayRepriseModel(await ort.InferenceSession.create(url, { executionProviders: ['wasm'] }));
  }

  get usesSpectralEvidence(): boolean {
    return this.session.inputNames.includes('spectral_similarity');
  }

  async matches(similarity: Float32Array): Promise<boolean> {
    const input = this.usesSpectralEvidence ? 'spectral_similarity' : 'similarity';
    const result = await this.session.run({ [input]: new ort.Tensor('float32', similarity, [1, similarity.length]) });
    const scores = result.reprise?.data;
    if (!(scores instanceof Float32Array) || scores.length !== 1 || !Number.isFinite(scores[0])) {
      throw new Error('The reprise model returned an invalid score');
    }
    return scores[0] >= 0.5;
  }

  async release(): Promise<void> {
    await this.session.release();
  }
}
