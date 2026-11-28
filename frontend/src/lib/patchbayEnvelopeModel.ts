import * as ort from 'onnxruntime-web';

/** Choose an envelope depth from the lesson's RMS and requested-excursion probes. */
export async function selectPatchbayEnvelopeDepth(modelUrl: string, probes: number[]): Promise<number> {
  if (probes.length !== 32 || !probes.every(value => Number.isFinite(value) && value >= 0 && value <= 1)) {
    throw new Error('Expected sixteen pairs of normalized RMS and excursion values');
  }
  const session = await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] });
  try {
    const result = await session.run({
      envelope_probes: new ort.Tensor('float32', Float32Array.from(probes), [1, 16, 2]),
    });
    const scores = result.depth_scores?.data;
    if (!(scores instanceof Float32Array) || scores.length !== 5 || !scores.every(Number.isFinite)) {
      throw new Error('The patch-bay envelope model returned invalid scores');
    }
    const best = scores.indexOf(Math.max(...scores));
    return best / (scores.length - 1);
  } finally {
    await session.release();
  }
}
