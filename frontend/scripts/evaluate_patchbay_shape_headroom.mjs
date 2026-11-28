import { readFile, writeFile } from 'node:fs/promises';
import * as runtime from '../public/wasm/orbit_synth_wasm.js';

const [capturePath, recentWide, recentClose, futureWide, futureClose, outputPath] = process.argv.slice(2);
if (!futureClose) {
  throw new Error('Usage: evaluate_patchbay_shape_headroom CAPTURE RECENT_WIDE RECENT_CLOSE FUTURE_WIDE FUTURE_CLOSE [OUTPUT]');
}
await runtime.initSync({
  module: await readFile(new URL('../public/wasm/orbit_synth_wasm_bg.wasm', import.meta.url)),
});
const [capture, ...renders] = await Promise.all(
  [capturePath, recentWide, recentClose, futureWide, futureClose]
    .map(async path => JSON.parse(await readFile(path, 'utf8'))),
);
const byTime = new Map(capture.map(row => [row.time, row]));
const key = row => JSON.stringify([row.start, row.shape]);
const indices = renders.map(rows => new Map(rows.map(row => [key(row), row])));
const score = row => Math.min(row.partialA, row.partialB) - 0.03 * row.limits[3];
const windows = new Map();
for (const recent of renders[0]) {
  const matched = indices.map(index => index.get(key(recent)));
  if (!matched.every(row => Number.isFinite(row?.partialA) && Number.isFinite(row?.partialB))) continue;
  const row = byTime.get(recent.start);
  const rates = row?.shapeForecasts?.[recent.shape]?.slice(0, 30);
  if (rates?.length !== 30 || !row.gesture) continue;
  const [position, velocity] = row.gesture.inputs;
  const [completed, limited] = JSON.parse(runtime.patchbayTutorialGestureHeadroomJson(
    Float64Array.from(position), Float64Array.from(velocity),
    Float64Array.from(rates.flat()), 0.25, row.gesture.inputs.at(-1),
  ));
  const [first, second] = row.shapeSoloForecasts?.[recent.shape] ?? [];
  const trajectoryFeatures = outputPath && first?.length >= rates.length && second?.length >= rates.length
    ? Array.from(runtime.patchbayShapeTrajectoryFeatures(
      Float64Array.from(position), Float64Array.from(velocity),
      Float64Array.from(rates.flatMap((pair, tick) => [...first[tick], ...second[tick], ...pair])),
      0.25, row.gesture.inputs.at(-1),
    ))
    : undefined;
  const candidates = windows.get(recent.start) ?? [];
  candidates.push({
    shape: recent.shape,
    recentScores: matched.slice(0, 2).map(score),
    trajectoryFeatures,
    recentScore: Math.min(...matched.slice(0, 2).map(score)),
    futureScore: Math.min(...matched.slice(2).map(score)),
    predictedLimits: limited + rates.length - completed,
    actualLimits: matched[2].limits[3],
  });
  windows.set(recent.start, candidates);
}

const complete = [...windows].flatMap(([time, candidates]) =>
  candidates.length === 5 && new Set(candidates.map(candidate => candidate.shape)).size === 5
    ? [{ time, candidates }] : []);
if (!complete.length) throw new Error('No complete matched shape windows');
if (outputPath) {
  await writeFile(outputPath, JSON.stringify({
    recording: capturePath,
    windows: complete,
  }));
}
const confusion = { trueNegative: 0, falsePositive: 0, falseNegative: 0, truePositive: 0 };
for (const { actualLimits, predictedLimits } of complete.flatMap(window => window.candidates)) {
  confusion[actualLimits > 0
    ? (predictedLimits > 0 ? 'truePositive' : 'falseNegative')
    : (predictedLimits > 0 ? 'falsePositive' : 'trueNegative')]++;
}
function evaluate(usePreview) {
  const choices = complete.map(({ candidates }) => [...candidates].sort((a, b) =>
    (usePreview ? a.predictedLimits - b.predictedLimits : 0) || b.recentScore - a.recentScore)[0]);
  return {
    score: choices.reduce((total, choice) => total + choice.futureScore, 0) / choices.length,
    limitedTicks: choices.reduce((total, choice) => total + choice.actualLimits, 0),
  };
}
console.log(JSON.stringify({
  windows: complete.length, confusion, recent: evaluate(false), preview: evaluate(true),
}, null, 2));
