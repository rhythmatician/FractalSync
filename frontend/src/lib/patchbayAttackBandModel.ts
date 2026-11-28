import * as ort from 'onnxruntime-web';

export class PatchbayAttackBandModel {
  private constructor(private readonly session: ort.InferenceSession,
    private readonly ranker?: ort.InferenceSession) {}

  static async load(url: string, rankerUrl?: string): Promise<PatchbayAttackBandModel> {
    const session = await ort.InferenceSession.create(url, {
      executionProviders: ['wasm'],
    });
    try {
      const ranker = rankerUrl ? await ort.InferenceSession.create(rankerUrl, {
        executionProviders: ['wasm'],
      }) : undefined;
      return new PatchbayAttackBandModel(session, ranker);
    } catch (error) {
      await session.release();
      throw error;
    }
  }

  async scores(evidence: Float32Array, count: number): Promise<Float32Array> {
    const result = await this.session.run({
      band_evidence: new ort.Tensor('float32', evidence, [count, 6, 3]),
    });
    const scores = result.binding_scores.data;
    if (!(scores instanceof Float32Array) || scores.length !== count * 37 ||
        !scores.every(Number.isFinite)) throw new Error('Invalid attack-band scores');
    return scores;
  }

  async select(evidence: Float32Array): Promise<[number, number] | undefined> {
    const scores = await this.scores(evidence, 1);
    let best = 36;
    for (let i = 0; i < 36; i++) if (scores[i] > scores[best]) best = i;
    if (best === 36) return undefined;
    const pair: [number, number] = [Math.floor(best / 6), best % 6];
    return pair[0] === pair[1] ? undefined : pair;
  }

  async selectRelationship(observations: Float32Array, count: number): Promise<number | undefined> {
    if (!this.ranker) throw new Error('Missing relationship ranker');
    const result = await this.ranker.run({
      candidates: new ort.Tensor('float32', observations, [count, 10]),
    });
    const scores = result.logits.data;
    if (!(scores instanceof Float32Array) || scores.length !== count ||
        !scores.every(Number.isFinite)) throw new Error('Invalid relationship scores');
    let best = -1;
    let bestScore = 0;
    for (const [index, score] of scores.entries()) {
      if (score <= bestScore) continue;
      best = index;
      bestScore = score;
    }
    return best >= 0 ? best : undefined;
  }

  async release(): Promise<void> {
    await Promise.all([this.session.release(), this.ranker?.release()]);
  }
}
