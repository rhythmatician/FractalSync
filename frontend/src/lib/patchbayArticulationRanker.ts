import * as ort from 'onnxruntime-web';

const CANDIDATES = 5;
const FEATURES = 13;

export class PatchbayArticulationRanker {
  private constructor(private readonly session: ort.InferenceSession, private readonly threshold: number | null) {}

  static async load(url: string, threshold: number | null): Promise<PatchbayArticulationRanker> {
    if (threshold !== null && (!Number.isFinite(threshold) || threshold < 0)) {
      throw new Error('Invalid articulation threshold');
    }
    const session = await ort.InferenceSession.create(url, { executionProviders: ['wasm'] });
    return new PatchbayArticulationRanker(session, threshold);
  }

  async rank(observations: Float32Array): Promise<{ scores: Float32Array; selected: number }> {
    if (observations.length !== CANDIDATES * FEATURES || !observations.every(Number.isFinite)) {
      throw new Error('Expected five finite articulation observations');
    }
    const result = await this.session.run({
      observations: new ort.Tensor('float32', observations, [1, CANDIDATES, FEATURES]),
    });
    const scores = result.gain?.data;
    if (!(scores instanceof Float32Array) || scores.length !== CANDIDATES || !scores.every(Number.isFinite)) {
      throw new Error('Invalid articulation scores');
    }
    let selected = 0;
    for (let index = 1; index < CANDIDATES; index++) {
      if (scores[index] > scores[selected]) selected = index;
    }
    if (this.threshold === null || scores[selected] <= this.threshold) selected = 0;
    return { scores, selected };
  }

  async release(): Promise<void> {
    await this.session.release();
  }
}
