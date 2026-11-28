import { readFile } from 'node:fs/promises';
import * as runtime from '../public/wasm/orbit_synth_wasm.js';

const [tracePath, widePath, closePath] = process.argv.slice(2);
if (!closePath) throw new Error('Usage: evaluate_patchbay_gain_balance TRACE WIDE_LABELS CLOSE_LABELS');
runtime.initSync({
  module: await readFile(new URL('../public/wasm/orbit_synth_wasm_bg.wasm', import.meta.url)),
});
const [trace, ...labels] = await Promise.all([tracePath, widePath, closePath].map(async path =>
  JSON.parse(await readFile(path, 'utf8'))));
const key = (time, action) => JSON.stringify([time, String(action)]);
const renders = labels.map(rows => new Map(rows.map(row => [key(row.start, row.shape), row])));
const windows = [];
for (const [index, row] of trace.entries()) {
  if (!row.shapeRankerDecision || !renders[0].has(key(row.time, 0))) continue;
  const next = trace[index + 1];
  const dt = row.gesture.inputs.at(-1);
  if (!next?.gesture || Math.abs(next.time - row.time - dt) > 1e-8) {
    throw new Error(`Missing post-decision state at ${row.time}`);
  }
  const [position, velocity] = next.gesture.inputs.slice(0, 2).map(pair => Float64Array.from(pair));
  const [first, second] = row.shapeSoloForecasts[row.shapeHeadroomDecision.name];
  const [forecastAction] = JSON.parse(runtime.patchbayGainBalanceChoiceJson(
    position, velocity, Float64Array.from(first.flatMap((pair, tick) => [...pair, ...second[tick]])),
    row.excursion, dt,
  ));
  const actions = [[1, 1], [0.875, 1], [1, 0.875]].map(([gainA, gainB], action) => {
    const outcomes = renders.map(render => render.get(key(row.time, action)));
    const scores = outcomes.flatMap(outcome => [outcome?.partialA, outcome?.partialB]);
    if (!scores.every(Number.isFinite)) throw new Error(`Missing resolved image scores at ${row.time}`);
    const rates = first.map(([x, y], tick) => {
      const [u, v] = second[tick];
      return [gainA * x, gainA * y, gainB * u, gainB * v,
        gainA * x + gainB * u, gainA * y + gainB * v];
    });
    const features = Array.from(runtime.patchbayShapeTrajectoryFeatures(
      position, velocity, Float64Array.from(rates.flat()), row.excursion, dt,
    ));
    const [done, limited] = JSON.parse(runtime.patchbayTutorialGestureHeadroomJson(
      position, velocity, Float64Array.from(rates.flatMap(rate => rate.slice(4))), row.excursion, dt,
    ));
    return { action, features, predictedLimits: rates.length - done + limited,
      visibility: Math.min(...scores), actualLimits: outcomes[0].limits[3] };
  });
  windows.push({ time: row.time, actions, forecastAction });
}
if (!windows.length) throw new Error('No matched gain decisions');
const forecast = action => action.features[4] ? -Infinity : Math.min(...action.features.slice(0, 2));
function summarize(select) {
  const selected = windows.map(({ actions, forecastAction }) => select(actions, forecastAction));
  return {
    actions: selected.map(action => action.action),
    visibility: selected.reduce((sum, action) => sum + action.visibility, 0) / windows.length,
    limits: selected.reduce((sum, action) => sum + action.actualLimits, 0),
  };
}
console.log(JSON.stringify({
  windows,
  hold: summarize(actions => actions[0]),
  forecast: summarize((actions, forecastAction) => actions[forecastAction]),
  screened: summarize(actions => actions.reduce((best, action) =>
    action.predictedLimits <= actions[0].predictedLimits && forecast(action) > forecast(best) ? action : best)),
}, null, 2));
