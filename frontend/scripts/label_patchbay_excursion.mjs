import { readFile, writeFile } from 'node:fs/promises';
import { basename } from 'node:path';
import * as runtime from '../public/wasm/orbit_synth_wasm.js';

const [output, ...inputs] = process.argv.slice(2);
if (!output || !inputs.length) {
  throw new Error('Usage: label_patchbay_excursion OUTPUT TRACE [TRACE ...]');
}

await runtime.initSync({
  module: await readFile(new URL('../public/wasm/orbit_synth_wasm_bg.wasm', import.meta.url)),
});

const excursions = [0.0625, 0.125, 0.25, 0.5, 1];
const horizon = Number(process.env.PATCHBAY_LABEL_HORIZON ?? 30);
if (!Number.isInteger(horizon) || horizon < 1 || horizon > 30) {
  throw new Error('PATCHBAY_LABEL_HORIZON must be an integer from 1 to 30');
}
const historySize = 16;
const alignToAudioClock = process.env.PATCHBAY_LABEL_AUDIO_GRID === '1';
const traces = [];
const continuationExcursion = process.env.PATCHBAY_LABEL_CONTINUATION === '1' ? 0.25 : undefined;
const sweepContinuation = process.env.PATCHBAY_LABEL_CONTINUATION_SWEEP === '1';
const directionalPreview = process.env.PATCHBAY_LABEL_DIRECTIONAL_PREVIEW === '1';
const tailTicks = Number(process.env.PATCHBAY_LABEL_TAIL_TICKS ?? 0);
if (!Number.isInteger(tailTicks) || tailTicks < 0 || (tailTicks > 0 && !sweepContinuation)) {
  throw new Error('Tail ticks must be a nonnegative integer and require a continuation sweep');
}
if (sweepContinuation && continuationExcursion === undefined) {
  throw new Error('Continuation sweeps require PATCHBAY_LABEL_CONTINUATION=1');
}
const continuationLength = continuationExcursion === undefined ? 0 : horizon;
const stateExcursions = process.env.PATCHBAY_LABEL_CONNECTED === '1' ? [0.125, 0.25, 0.5] : [];
for (const input of inputs) {
  const trace = JSON.parse(await readFile(input, 'utf8'));
  const connected = stateExcursions.map(excursion => statesAlong(trace, excursion));
  const examples = [];
  for (let i = historySize; i + horizon + continuationLength <= trace.length;
    i += alignToAudioClock ? 1 : historySize) {
    const { gesture, time } = trace[i];
    if (alignToAudioClock && (!gesture || Math.round(time / gesture.inputs.at(-1)) % historySize !== 0)) continue;
    const history = trace.slice(i - historySize, i + 1);
    const future = trace.slice(i, i + horizon);
    const continuation = trace.slice(i + horizon, i + horizon + continuationLength);
    const tail = [];
    if (tailTicks) {
      const dt = gesture?.inputs.at(-1);
      let previous = continuation.at(-1)?.time;
      for (const row of trace.slice(i + horizon + continuationLength, i + horizon + continuationLength + tailTicks)) {
        if (!row.gesture || !(row.excursion > 0) || Math.abs(row.time - previous - dt) > 1e-8) break;
        tail.push(row);
        previous = row.time;
      }
    }
    if (![...history, ...future, ...continuation].every(row => row.gesture && row.excursion > 0)) continue;
    if (alignToAudioClock) {
      const dt = gesture.inputs.at(-1);
      const rows = [...history.slice(0, -1), ...future, ...continuation];
      if (rows.some((row, j) => j > 0 && Math.abs(row.time - rows[j - 1].time - dt) > 1e-8)) continue;
    }
    const currentVectors = unscaledSignals(trace[i]);
    if (!currentVectors.some(signal => signal.some(value => value !== 0))) continue;
    const states = [
      { name: 'recorded', pair: gesture.inputs.slice(0, 2) },
      ...connected.map((states, index) => ({ name: stateExcursions[index], pair: states[i] })),
    ];
    for (const { name, pair } of states) {
      if (!pair) continue;
      const [position, velocity] = pair;
      examples.push(buildExample(name, trace[i], history, future, continuation, tail, position, velocity));
    }
  }
  traces.push({ recording: basename(input), examples });
}
await writeFile(output, JSON.stringify({ horizon, continuationLength, historySize, excursions, traces }));
for (const { recording, examples } of traces) {
  console.log(recording, examples.length);
}

function buildExample(statePolicy, current, history, future, continuation, tail, position, velocity) {
  const { time, gesture } = current;
  const repeated = Array.from({ length: horizon }, (_, offset) => history[offset % history.length]);
  const observedRates = history.flatMap(row => row.forecast?.[0] ? [row.forecast[0]] : []);
  const directionalLimits = directionalPreview && observedRates.length ? excursions.map(excursion =>
    runtime.patchbayDirectionalGestureLimits(
      Float64Array.from(position), Float64Array.from(velocity),
      Math.max(...observedRates.map(pair => Math.hypot(...pair))),
      excursion, 48, gesture.inputs.at(-1),
    )) : undefined;
  const phaseForecast = current.forecast?.slice(0, horizon);
  const predicted = phaseForecast?.length === horizon && phaseForecast.some(pair => pair.some(Boolean))
    ? excursions.map(excursion => {
      const [completedTicks, limitedTicks] = JSON.parse(runtime.patchbayTutorialGestureHeadroomJson(
        Float64Array.from(position), Float64Array.from(velocity),
        Float64Array.from(phaseForecast.flat()), excursion, gesture.inputs.at(-1),
      ));
      return { excursion, completedTicks, limitedTicks };
    })
    : undefined;
  return {
    time,
    statePolicy,
    ...(statePolicy === 'recorded' && {
      recordedOutcome: {
        first: summarizeRecorded(future),
        ...(continuation.length && { continuation: summarizeRecorded(continuation) }),
        ...(tail.length && { tail: summarizeRecorded(tail) }),
      },
    }),
    observation: {
      position,
      velocity,
      directionalLimits,
      phaseForecast: predicted,
      heldCommand: excursions.map(excursion =>
        rollout(Array(horizon).fill(current), position, velocity, excursion)),
      repeatedHistory: excursions.map(excursion => rollout(repeated, position, velocity, excursion)),
      ...(sweepContinuation && {
        repeatedContinuation: excursions.map((excursion, index) => {
          const { end } = runPhysics(repeated, position, velocity, excursion);
          return excursions.map((next, nextIndex) => Math.abs(index - nextIndex) <= 1
            ? rollout(repeated, ...end, next)
            : null);
        }),
      }),
      history: history.map(row => {
        const count = signalCount(row);
        const { method, inputs } = row.gesture;
        return {
          signals: unscaledSignals(row),
          gains: inputs[count + 2],
          mix: count === 2 ? inputs[count + 3] : Number(method === 'patchbayTutorialRotatingPhysicsStepJson'),
        };
      }),
    },
    outcomes: excursions.map(excursion => {
      const { end, ...outcome } = runPhysics(future, position, velocity, excursion);
      if (continuationExcursion === undefined) return outcome;
      return {
        ...outcome,
        continuation: rollout(continuation, ...end, continuationExcursion),
        ...(sweepContinuation && {
          continuationChoices: excursions.map(value => {
            const { end: finalState, ...next } = runPhysics(continuation, ...end, value);
            return tail.length ? { ...next, tail: rollout(tail, ...finalState) } : next;
          }),
        }),
      };
    }),
  };
}

function summarizeRecorded(rows) {
  let excursion = 0;
  let limitedTicks = 0;
  for (const row of rows) {
    excursion += row.excursion;
    if (row.geometryBlocked || row.geometryClipped || row.throttle >= 1) limitedTicks++;
  }
  return { ticks: rows.length, meanExcursion: excursion / rows.length, limitedTicks };
}

function statesAlong(trace, excursion) {
  let state;
  return trace.map(row => {
    if (!row.gesture || !(row.excursion > 0)) {
      state = undefined;
      return undefined;
    }
    state ??= row.gesture.inputs.slice(0, 2);
    const before = state;
    const rotating = row.gesture.method === 'patchbayTutorialRotatingPhysicsStepJson';
    const step = integrate(row, ...before, rotating ? excursion : row.excursion);
    if (step) state = [step.end, step.velocity];
    return before;
  });
}

function signalCount(row) {
  return row.gesture.method === 'patchbayTutorialBlendedPhysicsStepJson' ? 2 : 1;
}

function unscaledSignals(row) {
  return row.gesture.inputs.slice(2, 2 + signalCount(row))
    .map(signal => signal.map(value => value / row.excursion));
}

function rollout(rows, position, velocity, excursion) {
  const { end, ...outcome } = runPhysics(rows, position, velocity, excursion);
  return outcome;
}

function runPhysics(rows, position, velocity, excursion) {
  let geometryLimits = 0;
  let throttleLimits = 0;
  let parameterTravel = 0;
  for (const row of rows) {
    const step = integrate(row, position, velocity, excursion ?? row.excursion);
    if (!step || step.geometry_limited) geometryLimits++;
    if (!step) continue;
    if (step.throttle >= 1) throttleLimits++;
    parameterTravel += Math.hypot(step.end[0] - position[0], step.end[1] - position[1]);
    position = step.end;
    velocity = step.velocity;
  }
  return { ticks: rows.length, excursion, geometryLimits, throttleLimits, parameterTravel, end: [position, velocity] };
}

function integrate(row, position, velocity, excursion) {
  const { method, inputs } = row.gesture;
  const signals = unscaledSignals(row)
    .map(signal => Float64Array.from(signal, value => value * excursion));
  const [gains, ...settings] = inputs.slice(2 + signalCount(row));
  return JSON.parse(runtime[method](
    Float64Array.from(position), Float64Array.from(velocity),
    ...signals, Float64Array.from(gains), ...settings,
  ));
}
