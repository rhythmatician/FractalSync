import * as ort from 'onnxruntime-web';

interface RoleCandidate {
  id: number;
  hz: number;
  features: number[];
}

/** Rank the Rust CycleBank candidates by predicted two-second survival. */
export class PatchbayRoleModel {
  private constructor(private readonly session: ort.InferenceSession) {}

  static async load(modelUrl: string): Promise<PatchbayRoleModel> {
    return new PatchbayRoleModel(await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] }));
  }

  async supported(candidates: RoleCandidate[]): Promise<RoleCandidate[]> {
    if (candidates.length === 0) return [];
    const values = Float32Array.from(candidates.flatMap(candidate => candidate.features));
    const result = await this.session.run({
      candidates: new ort.Tensor('float32', values, [candidates.length, 5]),
    });
    const scores = result.survival?.data;
    if (!(scores instanceof Float32Array) || scores.length !== candidates.length ||
        !scores.every(score => score >= 0 && score <= 1)) {
      throw new Error('Patch-bay role model returned invalid scores');
    }
    return candidates.map((candidate, index) => ({ candidate, score: scores[index] }))
      .filter(({ score }) => score >= 0.75)
      .sort((a, b) => b.score - a.score)
      .map(({ candidate }) => candidate);
  }

  async release(): Promise<void> {
    await this.session.release();
  }
}

export interface ContinuityProposal {
  id: number;
  features: number[][];
}

export class PatchbayContinuityModel {
  private constructor(private readonly session: ort.InferenceSession) {}

  static async load(modelUrl: string): Promise<PatchbayContinuityModel> {
    return new PatchbayContinuityModel(await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] }));
  }

  async accepts(proposal: ContinuityProposal): Promise<boolean> {
    const result = await this.session.run({
      candidates: new ort.Tensor('float32', Float32Array.from(proposal.features.flat()), [1, 3, 4]),
    });
    const scores = result.decisions?.data;
    if (!(scores instanceof Float32Array) || scores.length !== 4 || !scores.every(Number.isFinite)) {
      throw new Error('Patch-bay continuity model returned invalid scores');
    }
    return scores[0] > Math.max(scores[1], scores[2], scores[3]);
  }

  async release(): Promise<void> {
    await this.session.release();
  }
}
