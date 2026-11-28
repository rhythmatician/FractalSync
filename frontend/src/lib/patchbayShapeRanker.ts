import * as ort from 'onnxruntime-web';

export async function loadPatchbayShapeRanker(url: string) {
  const session = await ort.InferenceSession.create(url, { executionProviders: ['wasm'] });
  return async (features: Float32Array) => {
    const count = features.length / 5;
    const output = await session.run({
      trajectory_features: new ort.Tensor('float32', features, [count, 5]),
    });
    const scores = output.visibility_scores?.data;
    if (!(scores instanceof Float32Array) || scores.length !== count || !scores.every(Number.isFinite)) {
      throw new Error('Invalid patch-bay shape scores');
    }
    return scores;
  };
}
