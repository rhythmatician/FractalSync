import * as ort from 'onnxruntime-web';

/** Infer an eccentricity for each source from sixteen signed timing probes. */
export async function selectPatchbayEccentricities(url: string, probes: number[]): Promise<[number, number]> {
  if (probes.length !== 64 || !probes.every(value => Number.isFinite(value) && Math.abs(value) <= 1)) {
    throw new Error('Expected sixteen normalized timing pairs for each patch-bay source');
  }
  const session = await ort.InferenceSession.create(url, { executionProviders: ['wasm'] });
  try {
    const result = await session.run({
      timing_probes: new ort.Tensor('float32', Float32Array.from(probes), [2, 16, 2]),
    });
    const values = result.eccentricity?.data;
    if (!(values instanceof Float32Array) || values.length !== 2 ||
        !values.every(value => value >= 0 && value < 1)) {
      throw new Error('The Kepler model returned invalid eccentricities');
    }
    return [values[0], values[1]];
  } finally {
    await session.release();
  }
}
