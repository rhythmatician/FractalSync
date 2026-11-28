import * as ort from 'onnxruntime-web';
import { getWasmModule, initOrbitSynth } from './orbitSynthesizer';

function isPoint(point: unknown): point is [number, number] {
  return Array.isArray(point) && point.length === 2 &&
    point.every(value => typeof value === 'number' && Number.isFinite(value)) &&
    Math.hypot(...point) < 2;
}

/** Choose a waypoint from the lesson's prechecked local destinations. */
export async function selectPatchbayAnchor(
  modelUrl: string, destinationsUrl: string | null, effect: 'scale' | 'turn' | 'both' | 'rotating',
  position: Float64Array, velocity: Float64Array, spacing?: number,
): Promise<[number, number] | undefined> {
  await initOrbitSynth();
  const runtime = getWasmModule() as ReturnType<typeof getWasmModule> & {
    patchbayAnchorObservation?: (x: number, y: number) => Float32Array;
    patchbayWaypointReachable?: (position: Float64Array, velocity: Float64Array, waypoint: Float64Array) => boolean;
    patchbayJointAnchorScore?: (scale: number, turn: number) => number;
    patchbayLocalAnchorCandidates?: (re: number, im: number, spacing?: number) => Float64Array;
    patchbayMeasureAnchorHeadroom?: (re: number, im: number, effect: number) => number;
  };
  const observe = runtime.patchbayAnchorObservation;
  const reachable = runtime.patchbayWaypointReachable;
  const jointScore = runtime.patchbayJointAnchorScore;
  const measure = runtime.patchbayMeasureAnchorHeadroom;
  if (!observe || !reachable) throw new Error('The loaded WebAssembly build has no patch-bay anchor planning');
  let locations: [number, number][];
  if (destinationsUrl) {
    const response = await fetch(destinationsUrl);
    if (!response.ok) throw new Error('Could not load the patch-bay waypoint candidates');
    const supplied: unknown = await response.json();
    if (!Array.isArray(supplied) || !supplied.length || !supplied.every(isPoint)) {
      throw new Error('The waypoint candidates must be a nonempty list of Map Surface coordinates');
    }
    locations = supplied;
  } else {
    const generate = runtime.patchbayLocalAnchorCandidates;
    if (!generate) throw new Error('Missing local anchor candidates in WebAssembly');
    const coordinates = generate(position[0], position[1], spacing);
    locations = Array.from({ length: coordinates.length / 2 }, (_, i) =>
      [coordinates[2 * i], coordinates[2 * i + 1]] as [number, number]).filter(isPoint);
  }
  const valid = locations.map(location => ({ location, observation: observe(...location) }))
    .filter(row => row.observation.length === 9 && row.observation[8] === 1);
  if (!valid.length) return undefined;

  const session = await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] });
  try {
    const results = await session.run({
      player_location: new ort.Tensor('float32', Float32Array.from(
        valid.flatMap(row => Array.from(row.observation)),
      ), [valid.length, 9]),
    });
    const scores = results.headroom?.data;
    if (!(scores instanceof Float32Array) ||
        ![2, 3, 4].includes(scores.length / valid.length) ||
        !scores.every(score => score >= 0 && score <= 1)) {
      throw new Error('The anchor model returned invalid headroom scores');
    }
    const stride = scores.length / valid.length;
    if (effect === 'rotating' && stride < 4) {
      throw new Error('The anchor model has no rotating-gesture prediction');
    }
    if (effect === 'both' && stride === 2 && !jointScore) {
      throw new Error('Missing joint anchor scoring in WebAssembly');
    }
    const ranked = valid
      .map(({ location }, i) => {
        const scale = scores[stride * i];
        const turn = scores[stride * i + 1];
        const both = stride >= 3 ? scores[stride * i + 2] : jointScore?.(scale, turn) ?? 0;
        const effectScores = { scale, turn, both, rotating: scores[stride * i + 3] };
        return { location, score: effectScores[effect] };
      })
      .sort((a, b) => b.score - a.score);
    const effectIndex = { scale: 0, turn: 1, both: 2, rotating: 3 }[effect];
    if (!measure) throw new Error('Missing anchor headroom probe in WebAssembly');
    let best: [number, number] | undefined;
    // A generated search should earn the move. Explicit candidate lists are
    // also used for lessons that deliberately require a different region.
    let bestHeadroom = destinationsUrl ? 0 : measure(position[0], position[1], effectIndex);
    let measured = 0;
    for (const { location } of ranked) {
      if (!reachable(position, velocity, Float64Array.from(location))) continue;
      const headroom = measure(...location, effectIndex);
      if (headroom > bestHeadroom) {
        bestHeadroom = headroom;
        best = location;
      }
      if (++measured === 8) break;
    }
    return best;
  } finally {
    await session.release();
  }
}
