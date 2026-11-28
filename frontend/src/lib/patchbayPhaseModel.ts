import * as ort from 'onnxruntime-web';

/** Estimate two independent display offsets from one isolated probe per source. */
export async function selectPatchbayPhaseOffsets(modelUrl: string, probes: number[]): Promise<[number, number]> {
  if (probes.length !== 96 || !probes.every(value => Number.isFinite(value) && Math.abs(value) <= 1)) {
    throw new Error('Expected two sources with sixteen normalized cosine, sine, and requested samples each');
  }
  const session = await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] });
  try {
    const result = await session.run({
      phase_probes: new ort.Tensor('float32', Float32Array.from(probes), [2, 16, 3]),
    });
    const vectors = result.offset_vectors?.data;
    if (!(vectors instanceof Float32Array) || vectors.length !== 4 || !vectors.every(Number.isFinite) ||
        Math.hypot(vectors[0], vectors[1]) < 0.5 || Math.hypot(vectors[2], vectors[3]) < 0.5) {
      throw new Error('The patch-bay phase model returned an unresolved angle');
    }
    return [Math.atan2(vectors[1], vectors[0]), Math.atan2(vectors[3], vectors[2])];
  } finally {
    await session.release();
  }
}
