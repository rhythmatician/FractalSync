import { readFile, writeFile } from 'node:fs/promises';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import * as runtime from '../public/wasm/orbit_synth_wasm.js';

const [tracePath, outputPrefix, startArg, durationArg = '12', delayArg = '3', preludeArg = '60'] =
  process.argv.slice(2);
const start = Number(startArg);
const duration = Number(durationArg);
const delay = Number(delayArg);
const prelude = Number(preludeArg);
const reducedExcursion = Number(process.env.PATCHBAY_RECOVERY_EXCURSION_FRACTION ?? 0.5);
const reductionDelay = Number(process.env.PATCHBAY_RECOVERY_REDUCTION_DELAY ?? 0);
if (!(reducedExcursion > 0 && reducedExcursion < 1)) {
  throw new Error('PATCHBAY_RECOVERY_EXCURSION_FRACTION must be between zero and one');
}
if (!Number.isInteger(reductionDelay) || reductionDelay < 0) {
  throw new Error('PATCHBAY_RECOVERY_REDUCTION_DELAY must be a nonnegative integer');
}
if (!tracePath || !outputPrefix || !Number.isFinite(start) ||
    !Number.isInteger(duration) || duration < 1 || !Number.isInteger(delay) || delay < 0 ||
    !Number.isInteger(prelude) || prelude < 0) {
  throw new Error('Usage: replay_patchbay_recovery TRACE OUTPUT_PREFIX START_SECONDS [DURATION_TICKS [DELAY_TICKS [PRELUDE_TICKS]]]');
}

await runtime.initSync({
  module: await readFile(new URL('../public/wasm/orbit_synth_wasm_bg.wasm', import.meta.url)),
});
const method = 'patchbayTutorialRotatingPhysicsStepJson';
const trace = JSON.parse(await readFile(tracePath, 'utf8'));
const first = trace.findIndex(row => Math.abs(row.time - start) < 1e-8);
if (first < 0 || trace[first].gesture?.method !== method) {
  throw new Error('Start time must match a captured rotating tick');
}
const initial = trace[first];
const dt = initial.gesture.inputs.at(-1);
const rows = [];
for (const row of trace.slice(first)) {
  if (row.gesture?.method !== method || !(row.excursion > 0) ||
      Math.abs(row.time - initial.time - rows.length * dt) > 1e-8) break;
  rows.push(row);
}
const reductionName = reducedExcursion === 0.5 ? 'half' : 'reduced';
const actions = process.env.PATCHBAY_RECOVERY_TRAINING_MENU === '1' ? [
  ['hold', 0, 1],
  ['retain-87.5', 0, 0.875],
  ['retain-62.5', 0, 0.625],
  ['delayed-half', 3, 0.5],
  ['pause', 0, 0],
] : [
  ['hold', 0, 1], [reductionName, reductionDelay, reducedExcursion], ['pause', 0, 0], ['delayed', delay, 0],
];
const reactive = process.env.PATCHBAY_RECOVERY_REACTIVE === '1';
const reactiveFloor = Number(process.env.PATCHBAY_RECOVERY_REACTIVE_FLOOR ?? 0);
const reactiveThrottle = Number(process.env.PATCHBAY_RECOVERY_REACTIVE_THROTTLE ?? 1);
if (!(reactiveFloor >= 0 && reactiveFloor <= 1)) {
  throw new Error('PATCHBAY_RECOVERY_REACTIVE_FLOOR must be between zero and one');
}
if (!(reactiveThrottle > 0 && reactiveThrottle <= 1)) {
  throw new Error('PATCHBAY_RECOVERY_REACTIVE_THROTTLE must be greater than zero and at most one');
}
const reactiveFractions = [...new Set([0.875, 0.625, 0.5, reactiveFloor])]
  .filter(fraction => fraction >= reactiveFloor && fraction < 1);
const lastInterventionTick = prelude + Math.max(...actions.map(([, offset]) => offset)) + duration;
if (rows.length < lastInterventionTick) throw new Error('Capture ended before the intervention completed');

const outcomes = [];
let decisionState = initial.gesture.inputs.slice(0, 2);
function integrate(row, position, velocity, excursion) {
  const [, , signal, gains, ...settings] = row.gesture.inputs;
  return JSON.parse(runtime.patchbayTutorialRotatingPhysicsStepJson(
    Float64Array.from(position), Float64Array.from(velocity),
    Float64Array.from(signal, value => value * excursion / row.excursion),
    Float64Array.from(gains), ...settings,
  ));
}

const limited = step => !step || step.geometry_limited || step.throttle >= 1;
for (const [name, offset, multiplier] of actions) {
  let [position, velocity] = initial.gesture.inputs;
  const replay = rows.map((row, index) => {
    if (name === 'hold' && index === prelude) decisionState = [position, velocity];
    const recoveryTick = index - prelude - offset;
    const excursion = index < prelude ? 0.5 : row.excursion *
      (recoveryTick >= 0 && recoveryTick < duration ? multiplier : 1);
    const step = integrate(row, position, velocity, excursion);
    if (!step) throw new Error(`Physics replay failed at ${row.time}`);
    position = step.end;
    velocity = step.velocity;
    return {
      time: row.time,
      seed: position,
      audioFeatures: row.audioFeatures,
      gesture: { method },
      limited: limited(step),
    };
  });
  await writeFile(`${outputPrefix}-${name}.json`, JSON.stringify(replay));
  const outcome = {
    name,
    offsetTicks: offset,
    retainedFraction: multiplier,
    ticks: replay.length,
    preludeLimits: replay.slice(0, prelude).filter(row => row.limited).length,
    recoveryLimits: replay.slice(prelude).filter(row => row.limited).length,
  };
  outcomes.push(outcome);
  console.log(JSON.stringify(outcome));
}

if (reactive) {
  let [position, velocity] = initial.gesture.inputs;
  let adjustedTicks = 0;
  const needsAdjustment = step => limited(step) || step.throttle >= reactiveThrottle;
  const replay = rows.map((row, index) => {
    const excursion = index < prelude ? 0.5 : row.excursion;
    const probe = fraction => integrate(row, position, velocity, excursion * fraction);
    let step = probe(1);
    if (index >= prelude && needsAdjustment(step)) {
      for (const fraction of reactiveFractions) {
        const candidate = probe(fraction);
        if (needsAdjustment(candidate)) continue;
        step = candidate;
        adjustedTicks++;
        break;
      }
    }
    if (!step) throw new Error(`Physics replay failed at ${row.time}`);
    position = step.end;
    velocity = step.velocity;
    return { time: row.time, seed: position, audioFeatures: row.audioFeatures,
      gesture: { method }, limited: limited(step) };
  });
  await writeFile(`${outputPrefix}-reactive.json`, JSON.stringify(replay));
  console.log(JSON.stringify({
    name: 'reactive', adjustedTicks, minimumRetainedFraction: reactiveFloor,
    throttleThreshold: reactiveThrottle,
    recoveryLimits: replay.slice(prelude).filter(row => row.limited).length,
  }));
}

const origin = process.env.PATCHBAY_RECOVERY_RENDER_ORIGIN;
if (origin) {
  const decision = rows[prelude];
  const [position, velocity] = decisionState;
  // This forecast was captured at the decision tick, before subsequent audio arrived.
  const forecast = decision.forecast;
  const preview = (sequence) => actions.map(([action, offset, fraction]) => {
    const rates = sequence.flatMap((pair, tick) => {
      const multiplier = tick >= offset && tick < offset + duration ? fraction : 1;
      return pair.map(rate => rate * multiplier);
    });
    const [completedTicks, limitedTicks] = JSON.parse(runtime.patchbayTutorialGestureHeadroomJson(
      Float64Array.from(position), Float64Array.from(velocity),
      Float64Array.from(rates), decision.excursion, dt,
    ));
    return { action, completedTicks, limitedTicks };
  });
  const headroom = forecast?.length ? preview(forecast) : null;
  // Repeating the forecast is a stress test, not a prediction of later audio.
  const repeatedForecast = forecast?.length
    ? Array.from({ length: 120 }, (_, tick) => forecast[tick % forecast.length])
    : null;
  const repeatedHeadroom = repeatedForecast ? preview(repeatedForecast) : null;
  const compare = fileURLToPath(new URL('./compare_patchbay_articulation.mjs', import.meta.url));
  const transitionEnd = Math.min(lastInterventionTick, rows.length - 1);
  const comparison = JSON.parse(execFileSync(process.execPath, [
    compare, origin, `${outputPrefix}-hold.json`, `${outputPrefix}-${actions[1][0]}.json`,
    ...actions.slice(2).flatMap(([name]) => ['--variant', `${outputPrefix}-${name}.json`]),
  ], {
    encoding: 'utf8',
    env: { ...process.env, PATCHBAY_RECOVERY_WINDOW: `${prelude}:${transitionEnd}` },
  }));
  outcomes.forEach((outcome, index) => {
    const name = index === 0 ? 'reference' : index === 1 ? 'variant' : `variant${index}`;
    outcome.image = comparison.filter(row => row.name === name)
      .map(row => ({ ...row, name: index === 0 ? 'reference' : 'variant' }));
  });
  await writeFile(`${outputPrefix}-labels.json`, JSON.stringify({
    tracePath,
    time: decision.time,
    preludeTicks: prelude,
    interventionTicks: duration,
    delayTicks: delay,
    reducedExcursionFraction: reducedExcursion,
    reductionDelayTicks: reductionDelay,
    observation: {
      position, velocity,
      audioFeatures: decision.audioFeatures,
      recordedExcursion: decision.excursion,
      forecastTicks: forecast?.length ?? 0,
      headroom,
      repeatedHeadroom,
    },
    outcomes,
  }));
}
