import * as ort from 'onnxruntime-web';

/** Infer one oriented aspect ratio per source from isolated quadrature probes. */
export async function selectPatchbayShape(modelUrl: string, probes: number[]): Promise<Float64Array> {
  if (probes.length !== 8 || !probes.every(value => Number.isFinite(value) && Math.abs(value) <= 1)) {
    throw new Error('Expected two scale-and-turn quadrature probes per source');
  }
  const session = await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] });
  try {
    const result = await session.run({
      shape_probes: new ort.Tensor('float32', Float32Array.from(probes), [2, 4]),
    });
    const shape = result.shape?.data;
    if (!(shape instanceof Float32Array) || shape.length !== 6 || !shape.every(Number.isFinite) ||
        Math.hypot(shape[1], shape[2]) < 0.5 || Math.hypot(shape[4], shape[5]) < 0.5) {
      throw new Error('The patch-bay shape model returned an unresolved orientation');
    }
    const aspect = (value: number) => Math.max(0, Math.min(1, value));
    return Float64Array.of(aspect(shape[0]), Math.atan2(shape[2], shape[1]),
      aspect(shape[3]), Math.atan2(shape[5], shape[4]));
  } finally {
    await session.release();
  }
}
